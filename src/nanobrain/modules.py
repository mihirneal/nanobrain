# References:
# capi: https://github.com/facebookresearch/capi/blob/main/model.py
# timm: https://github.com/huggingface/pytorch-image-models/blob/v1.0.20/timm/models/vision_transformer.py

from functools import lru_cache, partial
import math
from typing import Type

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from jaxtyping import Float
from timm.layers import DropPath

Layer = Type[nn.Module]


class _FP8LinearFn(torch.autograd.Function):
    """Rowwise e4m3 FP8 forward via torch._scaled_mm, bf16 backward (dgrad + wgrad)."""

    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor, b: Tensor | None) -> Tensor:
        x_bf = x.to(torch.bfloat16)
        x_f = x_bf.float()
        sx = (x_f.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
        x8 = (x_f / sx).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        w_f = w.detach().float()
        sw = (w_f.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
        w8 = (w_f / sw).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        ctx.save_for_backward(x_bf, w)
        ctx.bias_dtype = None if b is None else b.dtype
        bias = None if b is None else b.to(torch.bfloat16)
        return torch._scaled_mm(
            x8,
            w8.t(),
            scale_a=sx,
            scale_b=sw.t(),
            bias=bias,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )

    @staticmethod
    def backward(ctx, dy: Tensor):
        x_bf, w = ctx.saved_tensors
        dy_bf = dy.to(torch.bfloat16)
        dx = dy_bf @ w.to(torch.bfloat16)
        dw = (dy_bf.t() @ x_bf).to(w.dtype)
        db = dy_bf.sum(dim=0).to(ctx.bias_dtype) if ctx.bias_dtype is not None else None
        return dx, dw, db


def _fp8_linear(x: Tensor, w: Tensor, b: Tensor | None) -> Tensor:
    x2 = x.reshape(-1, x.shape[-1])
    if x2.is_cuda and x2.shape[0] % 16 == 0 and w.shape[0] % 16 == 0 and w.shape[1] % 16 == 0:
        y = _FP8LinearFn.apply(x2, w, b)
    else:
        y = F.linear(x2, w, b)
    return y.view(*x.shape[:-1], -1)


# Transformer modules adapted from capi (but removed the efficient residual)


class Attention(nn.Module):
    fp8: bool = False
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = False,
        proj_bias: bool = False,
        context_dim: int | None = None,
        causal: bool = False,
        qk_norm: bool = False,
        qk_scale_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.causal = causal
        context_dim = context_dim or dim

        # qk norm caps the logits at ~sqrt(head_dim), so a learned per head scale (init
        # qk_scale_init) lets them grow back
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = LayerNorm(self.head_dim)
            self.k_norm = LayerNorm(self.head_dim)
            self.qk_scale = nn.Parameter(torch.full((num_heads, 1, 1), float(qk_scale_init)))

        # using separate q, k, v weights so that xavier init uses the correct dim.
        # although perhaps technically it should be initialized wrt the head dim..
        # but this is what original mae does.
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(context_dim, dim, bias=qkv_bias)
        self.v = nn.Linear(context_dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)

    def extra_repr(self):
        return f"num_heads={self.num_heads}, causal={self.causal}"

    def forward(
        self,
        x: Float[Tensor, "B N D"],
        context: Float[Tensor, "B M D"] | None = None,
        rope: tuple[Tensor, Tensor] | None = None,
    ) -> Float[Tensor, "B N D"]:
        B, N, D = x.shape
        h = self.num_heads
        use_fp8 = self.fp8 and self.training

        if context is None:
            w_qkv = torch.cat((self.q.weight, self.k.weight, self.v.weight), dim=0)
            b_qkv = (
                None
                if self.q.bias is None
                else torch.cat((self.q.bias, self.k.bias, self.v.bias), dim=0)
            )
            qkv = _fp8_linear(x, w_qkv, b_qkv) if use_fp8 else F.linear(x, w_qkv, b_qkv)
            q, k, v = qkv.reshape(B, N, 3, h, D // h).permute(2, 0, 3, 1, 4).unbind(0)
        else:
            M = context.shape[1]
            q = self.q(x).reshape(B, N, h, D // h).transpose(1, 2)
            k = self.k(context).reshape(B, M, h, D // h).transpose(1, 2)
            v = self.v(context).reshape(B, M, h, D // h).transpose(1, 2)
        if self.qk_norm:
            q = self.q_norm(q) * self.qk_scale.to(q.dtype)
            k = self.k_norm(k)
        if rope is not None:
            q, k = apply_rope3d(q, rope[0], rope[1]), apply_rope3d(k, rope[0], rope[1])
        x = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x.transpose(1, 2).reshape(B, N, D)
        x = _fp8_linear(x, self.proj.weight, self.proj.bias) if use_fp8 else self.proj(x)
        return x


class Mlp(nn.Module):
    fp8: bool = False
    def __init__(
        self,
        dim: int,
        mlp_ratio: int | float = 4,
        bias: bool = False,
    ) -> None:
        super().__init__()
        hidden_features = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden_features, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, dim, bias=bias)

    def forward(self, x: Float[Tensor, "... D"]) -> Float[Tensor, "... D"]:
        if self.fp8 and self.training:
            x = _fp8_linear(x, self.fc1.weight, self.fc1.bias)
            x = self.act(x)
            x = _fp8_linear(x, self.fc2.weight, self.fc2.bias)
            return x
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


# timm default eps=1e-6
LayerNorm = partial(nn.LayerNorm, eps=1e-6)


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = False,
        proj_bias: bool = False,
        context_dim: int | None = None,
        mlp_ratio: int | float = 4,
        drop_path: float = 0.0,
        norm_layer: Layer = LayerNorm,
        qk_norm: bool = False,
        qk_scale_init: float = 1.0,
        layer_scale: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            context_dim=context_dim,
            qk_norm=qk_norm,
            qk_scale_init=qk_scale_init,
        )
        self.gamma_1 = nn.Parameter(torch.ones(dim)) if layer_scale else None
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            dim=dim,
            mlp_ratio=mlp_ratio,
            bias=proj_bias,
        )
        self.gamma_2 = nn.Parameter(torch.ones(dim)) if layer_scale else None
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(
        self,
        x: Float[Tensor, "B N D"],
        context: Float[Tensor, "B M D"] | None = None,
        rope: tuple[Tensor, Tensor] | None = None,
    ) -> Float[Tensor, "B N D"]:
        # should the context also be normalized? capi doesn't, so I guess not
        h = self.attn(self.norm1(x), context=context, rope=rope)
        if self.gamma_1 is not None:
            h = h * self.gamma_1.to(h.dtype)
        x = x + self.drop_path1(h)
        h = self.mlp(self.norm2(x))
        if self.gamma_2 is not None:
            h = h * self.gamma_2.to(h.dtype)
        x = x + self.drop_path2(h)
        return x


# Position embedding


def apply_rope3d(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    xf1, xf2 = x1.float(), x2.float()
    return torch.cat((xf1 * cos - xf2 * sin, xf1 * sin + xf2 * cos), dim=-1).to(x.dtype)


class AxialRoPE3D(nn.Module):
    """3D axial rotary position embedding in physical mm coordinates."""

    def __init__(self, head_dim: int, min_wl_mm: float = 20.0, max_wl_mm: float = 512.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0 and head_dim >= 6
        self.head_dim = head_dim
        self.min_wl_mm = float(min_wl_mm)
        self.max_wl_mm = float(max_wl_mm)
        n_pairs = head_dim // 2
        nx = n_pairs // 3
        ny = (n_pairs - nx) // 2
        nz = n_pairs - nx - ny
        self.axis_pairs = (nx, ny, nz)
        for name, n in zip(("inv_freq_x", "inv_freq_y", "inv_freq_z"), self.axis_pairs):
            wl = torch.exp(torch.linspace(math.log(self.min_wl_mm), math.log(self.max_wl_mm), n, dtype=torch.float64))
            self.register_buffer(name, (2.0 * math.pi / wl).float(), persistent=False)

    def forward(self, coords_mm: Float[Tensor, "B N 3"], class_tokens: int = 0) -> tuple[Tensor, Tensor]:
        c = coords_mm.float()
        ang = torch.cat(
            (c[..., 0:1] * self.inv_freq_x, c[..., 1:2] * self.inv_freq_y, c[..., 2:3] * self.inv_freq_z),
            dim=-1,
        )
        if class_tokens:
            ang = F.pad(ang, (0, 0, class_tokens, 0))
        return ang.cos()[:, None], ang.sin()[:, None]

    def extra_repr(self) -> str:
        return f"head_dim={self.head_dim}, pairs={self.axis_pairs}, wl_mm=[{self.min_wl_mm}, {self.max_wl_mm}]"


class SeparablePosEmbed3D(nn.Module):
    def __init__(
        self,
        grid_size: tuple[int, int, int],
        embed_dim: int,
        unit: float = 1.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.grid_size = grid_size
        self.unit = unit

        X, Y, Z = grid_size
        self.weight_x = nn.Parameter(torch.empty(X, embed_dim))
        self.weight_y = nn.Parameter(torch.empty(Y, embed_dim))
        self.weight_z = nn.Parameter(torch.empty(Z, embed_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.trunc_normal_(self.weight_x, std=0.02)
        nn.init.trunc_normal_(self.weight_y, std=0.02)
        nn.init.trunc_normal_(self.weight_z, std=0.02)

    def forward(
        self,
        x: Float[Tensor, "B N D"],
        coord: Float[Tensor, "B N 3"],
    ) -> Float[Tensor, "B N D"]:
        if coord.is_floating_point():
            coord = coord / self.unit
            for axis, weight in enumerate((self.weight_x, self.weight_y, self.weight_z)):
                pos = coord[:, :, axis].clamp(0, weight.shape[0] - 1)
                lo = pos.floor().clamp(max=weight.shape[0] - 2)
                frac = (pos - lo)[..., None]
                lo = lo.to(torch.int64)
                x = x + (weight[lo] * (1.0 - frac) + weight[lo + 1] * frac)
            return x
        pos_ids = torch.floor(coord / self.unit).to(torch.int64)
        x = x + self.weight_x[pos_ids[:, :, 0]]
        x = x + self.weight_y[pos_ids[:, :, 1]]
        x = x + self.weight_z[pos_ids[:, :, 2]]
        return x

    def extra_repr(self):
        return f"{self.embed_dim}, {self.grid_size}, unit={self.unit}"


class NativeEmbed(nn.Linear):
    """Continuous-kernel patch embedding: canonical 1 mm weights + learned fine residual
    integrated over each native voxel's extent. At 1 mm spacing, reduces to plain nn.Linear."""

    def __init__(self, patch_size: int, out_features: int, cells: int = 16):
        super().__init__(patch_size**3, out_features)
        assert cells % patch_size == 0
        self.patch_size = patch_size
        self.cells = cells
        self.residual = nn.Parameter(torch.zeros(out_features, cells, cells, cells))

    def native_weights(
        self, spacings: list[tuple[float, ...]], patches: list[tuple[int, ...]]
    ) -> list[Tensor]:
        p = self.patch_size
        with torch.autocast(self.weight.device.type, enabled=False):
            density = fine_kernel(self.weight.view(-1, p, p, p), self.residual)
            axes = [
                separable_overlaps(q, sp, self.cells, p / 2, density.device, False)
                for q, sp in zip(patches, spacings)
            ]
            return [w.t() for w in separable_weights(density, axes)]

    def native(
        self,
        x: Float[Tensor, "... P"],
        spacing: tuple[float, ...],
        patch: tuple[int, ...],
        weight: Tensor | None = None,
    ) -> Float[Tensor, "... D"]:
        if spacing == (1.0, 1.0, 1.0) and patch == (self.patch_size,) * 3:
            return self(x)
        if weight is None:
            weight = self.native_weights([spacing], [patch])[0]
        return F.linear(x, weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


class NativeHead(nn.Linear):
    """Continuous-kernel decoder head: predicts each native voxel as the mean over its extent."""

    def __init__(self, in_features: int, patch_size: int, cells: int = 16):
        super().__init__(in_features, patch_size**3)
        assert cells % patch_size == 0
        self.patch_size = patch_size
        self.cells = cells
        self.residual = nn.Parameter(torch.zeros(in_features, cells, cells, cells))
        self.bias_residual = nn.Parameter(torch.zeros(cells, cells, cells))

    def native_weights(
        self, spacings: list[tuple[float, ...]], patches: list[tuple[int, ...]]
    ) -> list[tuple[Tensor, Tensor]]:
        p = self.patch_size
        with torch.autocast(self.weight.device.type, enabled=False):
            field = fine_kernel(self.weight.t().reshape(-1, p, p, p), self.residual)
            bias = fine_kernel(self.bias.view(p, p, p), self.bias_residual)
            field = torch.cat([field, bias[None]])
            axes = [
                separable_overlaps(q, sp, self.cells, p / 2, field.device, True)
                for q, sp in zip(patches, spacings)
            ]
            parts = [w.split([w.shape[1] - 1, 1], dim=1) for w in separable_weights(field, axes)]
            return [(w, b.view(-1)) for w, b in parts]

    def native(
        self,
        x: Float[Tensor, "... D"],
        spacing: tuple[float, ...],
        patch: tuple[int, ...],
        weight: tuple[Tensor, Tensor] | None = None,
    ) -> Float[Tensor, "... P"]:
        if spacing == (1.0, 1.0, 1.0) and patch == (self.patch_size,) * 3:
            return self(x)
        w, b = self.native_weights([spacing], [patch])[0] if weight is None else weight
        return F.linear(x, w.to(x.dtype), b.to(x.dtype))


def separable_weights(
    density: Float[Tensor, "C n n n"], axes: list[tuple[Tensor, Tensor]]
) -> list[Float[Tensor, "P C"]]:
    C, n = density.shape[0], density.shape[-1]
    dens = density.permute(1, 2, 3, 0).reshape(n * n, n, C)
    oz = torch.cat([oz for _, oz in axes])
    t = torch.bmm(oz.expand(n * n, -1, -1), dens)
    parts = torch.split(t, [oz.shape[0] for _, oz in axes], dim=1)
    return [(oxy @ part.reshape(n * n, -1)).view(-1, C) for (oxy, _), part in zip(axes, parts)]


@lru_cache(maxsize=4096)
def separable_overlaps(
    patch: tuple[int, ...],
    spacing: tuple[float, ...],
    cells: int,
    half_mm: float,
    device: torch.device,
    per_mm: bool,
) -> tuple[Tensor, Tensor]:
    overlaps = [voxel_overlaps(q, sp, cells, half_mm, device) for q, sp in zip(patch, spacing)]
    if per_mm:
        overlaps = [ov / sp for ov, sp in zip(overlaps, spacing)]
    ox, oy, oz = overlaps
    oxy = (ox[:, None, :, None] * oy[None, :, None, :]).reshape(len(ox) * len(oy), -1)
    return oxy, oz


def fine_kernel(coarse: Tensor, residual: Tensor) -> Tensor:
    p, n = coarse.shape[-1], residual.shape[-1]
    sub = n // p
    up = coarse
    for axis in (-3, -2, -1):
        up = up.repeat_interleave(sub, dim=axis)
    cells = residual.reshape(*residual.shape[:-3], p, sub, p, sub, p, sub)
    cells = cells - cells.mean(dim=(-5, -3, -1), keepdim=True)
    return up + cells.reshape(residual.shape)


@lru_cache(maxsize=4096)
def voxel_overlaps(
    patch: int, spacing: float, cells: int, half_mm: float, device: torch.device
) -> Tensor:
    voxel = torch.arange(patch, dtype=torch.float64, device=device)
    lo, hi = (voxel - patch / 2) * spacing, (voxel + 1 - patch / 2) * spacing
    edges = torch.linspace(-half_mm, half_mm, cells + 1, dtype=torch.float64, device=device)
    cell_lo, cell_hi = edges[:-1].clone(), edges[1:].clone()
    cell_lo[:1].fill_(-math.inf)
    cell_hi[-1:].fill_(math.inf)
    overlap = torch.minimum(hi[:, None], cell_hi) - torch.maximum(lo[:, None], cell_lo)
    return overlap.clamp_min(0).float()
