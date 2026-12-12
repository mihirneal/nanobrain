import math
import random
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from brainmarks_smri.models import EmbeddingOutput, ImageInput, register_model
from einops import rearrange
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from jaxtyping import Float, Int

from .modules import AxialRoPE3D, Block, LayerNorm, NativeEmbed, NativeHead, SeparablePosEmbed3D
from .data import (
    crop_to_mask,
    fit_slices_3d,
    fit_to_shape,
    normalize_values,
    reorient_to_ras,
    resample_to_spacing,
)
from .objectives import (
    XMOD_DM,
    apply_unified_corruptions,
    paste_synthetic_lesions,
    per_scan_soft_dice,
    per_scan_soft_dice_fp,
    weighted_bce,
    xmod_diff_loss,
    xmod_reg_loss,
)


class ViTMAE3D(nn.Module):
    name = "vit_mae_3d"

    def __init__(
        self,
        grid_size: tuple[int, int, int] = (192, 240, 192),
        target_spacing: float = 1.0,
        patch_size: int = 8,
        depth: int = 12,
        embed_dim: int = 768,
        num_heads: int = 12,
        decoder_depth: int = 4,
        decoder_embed_dim: int = 512,
        decoder_num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        mlp_ratio: int | float = 4,
        class_tokens: int = 1,
        drop_path_rate: float = 0.0,
        clip_quantiles: tuple[float, float] = (0.005, 0.995),
        qk_norm: bool = False,
        decoder_qk_norm: bool = False,
        qk_scale_init: float = 1.0,
        layer_scale: bool = False,
        fuse_layers: tuple[int, ...] = (),
        mask_cube: int = 0,
        min_mask_frac: float = 0.25,
        # dense voxel supervision on visible last-layer tokens (all 0 / empty = off)
        level_weight: float = 0.0,
        level_thresholds: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5),
        level_mirror: tuple[float, ...] = (),
        level_mirror_dark: tuple[float, ...] = (),
        level_mirror_margin: float = 0.5,
        mirror_dice_weight: float = 0.0,
        # multi-focal typed synthetic lesions + per-scan soft-Dice/FP (all 0 = off)
        tumor_prob: float = 0.0,
        tumor_count: tuple[int, int] = (1, 5),
        tumor_radius: tuple[float, float] = (2.0, 30.0),
        tumor_edge: tuple[float, float] = (1.0, 8.0),
        tumor_ring: float = 0.5,
        tumor_nodule: float = 0.25,
        tumor_small_mm: float = 8.0,
        tumor_neg_prob: float = 0.0,
        tumor_tissue_adhere_prob: float = 0.0,
        bilateral_distractor_prob: float = 0.0,
        lesion_mask_weight: float = 0.0,
        lesion_dice_weight: float = 0.0,
        lesion_fp_weight: float = 0.0,
        # 7-way visible-token corruption/anomaly head (0 = clean, 1 = swap, 2..6 = zero/blur/noise/gamma/down2)
        unified_weight: float = 0.0,
        unified_ratio: float = 0.25,
        # cross-modality same-session clinical MRI physics heads (all 0 = off)
        xmod_reg_weight: float = 0.0,
        xmod_diff_weight: float = 0.0,
        xmod_diff_dice_weight: float = 0.0,
        xmod_min_iou: float = 0.85,
        native: bool = False,
        rope_3d: bool = False,
        rope_min_wl_mm: float = 20.0,
        rope_max_wl_mm: float = 512.0,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.target_spacing = target_spacing
        # tuple for the brainmarks-smri model contract
        self.patch_size = (patch_size, patch_size, patch_size)
        self.embed_dim = embed_dim
        self.class_tokens = class_tokens
        patch_grid_size = tuple(size // patch_size for size in grid_size)
        self.patch_grid_size = patch_grid_size
        self.clip_quantiles = clip_quantiles
        self.mask_cube = mask_cube
        self.min_mask_frac = float(min_mask_frac)
        self.level_weight = float(level_weight)
        self.level_mirror = tuple(float(v) for v in level_mirror)
        self.level_mirror_dark = tuple(float(v) for v in level_mirror_dark)
        self.level_mirror_margin = float(level_mirror_margin)
        self.mirror_dice_weight = float(mirror_dice_weight)
        self.tumor_prob = float(tumor_prob)
        self.tumor_count = tuple(int(v) for v in tumor_count)
        self.tumor_radius = tuple(float(v) for v in tumor_radius)
        self.tumor_edge = tuple(float(v) for v in tumor_edge)
        self.tumor_ring = float(tumor_ring)
        self.tumor_nodule = float(tumor_nodule)
        self.tumor_small_mm = float(tumor_small_mm)
        self.tumor_neg_prob = float(tumor_neg_prob)
        self.tumor_tissue_adhere_prob = float(tumor_tissue_adhere_prob)
        self.bilateral_distractor_prob = float(bilateral_distractor_prob)
        self.lesion_mask_weight = float(lesion_mask_weight)
        self.lesion_dice_weight = float(lesion_dice_weight)
        self.lesion_fp_weight = float(lesion_fp_weight)
        self.unified_weight = float(unified_weight)
        self.unified_ratio = float(unified_ratio)
        self.xmod_reg_weight = float(xmod_reg_weight)
        self.xmod_diff_weight = float(xmod_diff_weight)
        self.xmod_diff_dice_weight = float(xmod_diff_dice_weight)
        self.xmod_min_iou = float(xmod_min_iou)
        self.native = bool(native)
        self.layer_scale = bool(layer_scale)
        self.fuse_layers = tuple(int(l) for l in fuse_layers)
        self.decoder_prune_last = False

        patch_dim = patch_size**3
        self.register_buffer("coord_grid", make_coord_grid(grid_size, patch_size), persistent=False)

        # encoder
        self.patch_embed = NativeEmbed(patch_size, embed_dim) if self.native else nn.Linear(patch_dim, embed_dim)
        self.pos_embed = SeparablePosEmbed3D(patch_grid_size, embed_dim)
        self.rope = (
            AxialRoPE3D(embed_dim // num_heads, min_wl_mm=rope_min_wl_mm, max_wl_mm=rope_max_wl_mm)
            if rope_3d
            else None
        )
        if class_tokens:
            self.cls_token = nn.Parameter(torch.empty(1, class_tokens, embed_dim))
        else:
            self.cls_token = None

        # stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    mlp_ratio=mlp_ratio,
                    drop_path=dpr[ii],
                    qk_norm=qk_norm,
                    qk_scale_init=qk_scale_init,
                    layer_scale=self.layer_scale,
                )
                for ii in range(depth)
            ]
        )
        self.norm = LayerNorm(embed_dim)

        # decoder
        self.decoder_proj = nn.Linear(embed_dim, decoder_embed_dim)
        self.fuse_norms = (
            nn.ModuleList([LayerNorm(embed_dim) for _ in self.fuse_layers]) if self.fuse_layers else None
        )
        self.fuse_projs = (
            nn.ModuleList([nn.Linear(embed_dim, decoder_embed_dim) for _ in self.fuse_layers])
            if self.fuse_layers
            else None
        )
        self.decoder_pos_embed = SeparablePosEmbed3D(patch_grid_size, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.empty(1, 1, decoder_embed_dim))

        self.decoder_blocks = nn.ModuleList(
            [
                Block(
                    dim=decoder_embed_dim,
                    num_heads=decoder_num_heads,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    mlp_ratio=mlp_ratio,
                    qk_norm=decoder_qk_norm,
                    qk_scale_init=qk_scale_init,
                )
                for ii in range(decoder_depth)
            ]
        )

        self.decoder_norm = LayerNorm(decoder_embed_dim)
        self.decoder_head = (
            NativeHead(decoder_embed_dim, patch_size) if self.native else nn.Linear(decoder_embed_dim, patch_dim)
        )

        # optional dense heads on visible encoder tokens (4x4x4 = 64 cells/token: 2 mm at p8, 1 mm at p4)
        self.sub_cells = 4
        nb = self.sub_cells**3
        self.level_head = None
        if self.level_weight > 0.0 and level_thresholds:
            self.register_buffer("level_thresholds", torch.tensor(level_thresholds, dtype=torch.float32), persistent=False)
            self.level_head = nn.Linear(embed_dim, len(level_thresholds) * nb)
        self.level_mirror_head = None
        n_mir = len(self.level_mirror) + len(self.level_mirror_dark)
        if self.level_weight > 0.0 and n_mir > 0:
            if self.level_mirror:
                self.register_buffer("level_mirror_thresholds", torch.tensor(self.level_mirror, dtype=torch.float32), persistent=False)
            if self.level_mirror_dark:
                self.register_buffer("level_mirror_dark_thresholds", torch.tensor(self.level_mirror_dark, dtype=torch.float32), persistent=False)
            self.level_mirror_head = nn.Linear(embed_dim, n_mir * nb)
        self.lesion_head = None
        if self.lesion_mask_weight > 0.0 or self.lesion_dice_weight > 0.0 or self.lesion_fp_weight > 0.0:
            self.lesion_head = nn.Linear(embed_dim, 3 * nb)
        self.unified_head = None
        if self.unified_weight > 0.0:
            self.unified_head = nn.Linear(embed_dim, 7)
        self.xmod_reg_head = nn.Linear(embed_dim, 5 * nb) if self.xmod_reg_weight > 0.0 else None
        self.xmod_diff_head = (
            nn.Linear(embed_dim, 17 * nb)
            if (self.xmod_diff_weight > 0.0 or self.xmod_diff_dice_weight > 0.0)
            else None
        )
        if self.xmod_reg_head is not None or self.xmod_diff_head is not None:
            self.register_buffer("_xmod_rc", torch.arange(5, dtype=torch.int64), persistent=False)
            self.register_buffer("_xmod_neg1", torch.tensor(-1, dtype=torch.int64), persistent=False)
        if self.xmod_diff_head is not None:
            self.register_buffer("_thr_xm4", torch.tensor([0.5, 1.0, 1.5, 2.0]).view(1, 4, 1), persistent=False)
            self.register_buffer("_thr_xm3", torch.tensor([0.5, 1.0, 1.6]).view(1, 3, 1), persistent=False)
            self.register_buffer("_thr_xmf", torch.tensor([0.8, 1.5, 2.2]).view(1, 3, 1), persistent=False)
            self.register_buffer("_thr_adc", torch.tensor([1.0, 1.6, 2.3]).view(1, 3, 1), persistent=False)
            self.register_buffer(
                "_xmod_ch",
                torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 0], [11, 12, 13, 0], [14, 15, 16, 0]], dtype=torch.int64),
                persistent=False,
            )

        self.init_weights()
        for head in (
            self.level_head,
            self.level_mirror_head,
            self.lesion_head,
            self.unified_head,
            self.xmod_reg_head,
            self.xmod_diff_head,
        ):
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        if self.fuse_projs is not None:
            for proj in self.fuse_projs:
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)

    @classmethod
    def from_config(cls, args: dict) -> "ViTMAE3D":
        return cls(
            grid_size=tuple(args["grid_size"]),
            target_spacing=args["target_spacing"],
            clip_quantiles=tuple(args["clip_quantiles"]),
            patch_size=args["patch_size"],
            native=bool(args.get("native", False)),
            **args["model_kwargs"],
        )

    def extra_repr(self):
        return f"{self.grid_size}, {self.patch_size}, class_tokens={self.class_tokens}"

    def init_weights(self):
        self.apply(_init_weights)
        if self.class_tokens:
            nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        # initialize the decoder head to zero to prevent hockey stick
        self.decoder_head.weight.data.mul_(0.0)

    def _prepare_enc(
        self,
        x: Float[Tensor, "B N D"],
        coord: Float[Tensor, "B N 3"],
    ) -> tuple[Float[Tensor, "B R+N D"], tuple[Tensor, Tensor] | None]:
        x = self.pos_embed(x, coord)
        if self.class_tokens:
            x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
        if self.training and x.is_cuda:
            x = x.to(torch.bfloat16)
        rope = None
        if self.rope is not None:
            coords_mm = (coord.float() + 0.5) * (self.patch_size[0] * self.target_spacing)
            rope = self.rope(coords_mm, class_tokens=self.class_tokens)
        return x, rope

    def encode_tokens(
        self,
        x: Float[Tensor, "B N D"],
        coord: Float[Tensor, "B N 3"],
    ) -> Float[Tensor, "B R+N D"]:
        x, rope = self._prepare_enc(x, coord)
        for block in self.blocks:
            x = block(x, rope=rope)
        return self.norm(x)

    def encode_tokens_fuse(
        self,
        x: Float[Tensor, "B N D"],
        coord: Float[Tensor, "B N 3"],
    ) -> tuple[Float[Tensor, "B R+N D"], Float[Tensor, "B R+N Dd"]]:
        x, rope = self._prepare_enc(x, coord)
        index = {layer: jj for jj, layer in enumerate(self.fuse_layers)}
        skip = self.fuse_projs[index[0]](self.fuse_norms[index[0]](x)) if 0 in index else None
        for ii, block in enumerate(self.blocks):
            x = block(x, rope=rope)
            jj = index.get(ii + 1)
            if jj is not None:
                term = self.fuse_projs[jj](self.fuse_norms[jj](x))
                skip = term if skip is None else skip + term
        return self.norm(x), skip

    def forward_encoder(
        self,
        patches: Float[Tensor, "B N P"],
        coord: Float[Tensor, "B N 3"],
    ) -> Float[Tensor, "B R+N D"]:
        B, N, P = patches.shape
        assert coord.shape == (B, N, 3)
        return self.encode_tokens(self.patch_embed(patches), coord)

    def decode_features(
        self,
        embeds: Float[Tensor, "B R+N D"],
        target_coord: Float[Tensor, "B M 3"],
        skip: Float[Tensor, "B R+N Dd"] | None = None,
    ) -> Float[Tensor, "B M Dd"]:
        B = embeds.shape[0]
        M = target_coord.shape[1]
        assert target_coord.shape == (B, M, 3)

        embeds = self.decoder_proj(embeds)
        if skip is not None:
            embeds = embeds + skip
        mask_tokens = self.mask_token.expand(B, M, -1)
        mask_tokens = self.decoder_pos_embed(mask_tokens, target_coord)
        x = torch.cat([embeds, mask_tokens], dim=1)
        if self.training and x.is_cuda:
            x = x.to(torch.bfloat16)

        if self.decoder_prune_last and len(self.decoder_blocks):
            for block in self.decoder_blocks[:-1]:
                x = block(x)
            last = self.decoder_blocks[-1]
            x = last(x[:, -M:], context=last.norm1(x))
        else:
            for block in self.decoder_blocks:
                x = block(x)
            x = x[:, -M:]
        return self.decoder_norm(x)

    def forward_decoder(
        self,
        embeds: Float[Tensor, "B R+N D"],
        target_coord: Float[Tensor, "B M 3"],
    ) -> Float[Tensor, "B M P"]:
        return self.decoder_head(self.decode_features(embeds, target_coord))

    def _mirror_refs(
        self, images: Tensor, mask: Tensor, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> tuple[Tensor | None, Tensor | None, Tensor]:
        # run sequential fp16 pooling (no 2x stacked fp32 copy) and bool mask to keep peak VRAM small
        flipped = images.flip(1).to(torch.float16 if images.is_cuda else images.dtype)
        ks = tuple(max(1, 2 * round(2.0 / s) + 1) for s in spacing)
        pad = tuple(k // 2 for k in ks)
        mref, mref_lo = None, None
        if self.level_mirror:
            mref = F.max_pool3d(flipped.unsqueeze(1), kernel_size=ks, stride=1, padding=pad).squeeze(1)
        if self.level_mirror_dark:
            flipped.neg_()
            mref_lo = F.max_pool3d(flipped.unsqueeze(1), kernel_size=ks, stride=1, padding=pad).squeeze(1).neg_()
        del flipped
        mmsk = (mask > 0.5) & (mask.flip(1) > 0.5)
        return mref, mref_lo, mmsk

    def _level_targets(self, vx3: Tensor, vm3: Tensor, w_sub: Tensor) -> Tensor:
        thr = self.level_thresholds.view(1, -1, 1, 1, 1)
        return F.adaptive_avg_pool3d((vx3 > thr).float() * vm3, self.sub_cells).flatten(2) / w_sub.unsqueeze(1).clamp_min(1e-6)

    def _mirror_targets(
        self, vx3: Tensor, mm: Tensor, mref: Tensor | None, mref_lo: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        sub = self.sub_cells
        mw_sub = F.adaptive_avg_pool3d(mm, sub).flatten(1)
        inv = mw_sub.unsqueeze(1).clamp_min(1e-6)
        parts = []
        if self.level_mirror:
            mthr = torch.maximum(mref + self.level_mirror_margin, self.level_mirror_thresholds.view(1, -1, 1, 1, 1))
            parts.append(F.adaptive_avg_pool3d((vx3 > mthr).float() * mm, sub).flatten(2) / inv)
        if self.level_mirror_dark:
            mthr_d = torch.minimum(mref_lo - self.level_mirror_margin, -self.level_mirror_dark_thresholds.view(1, -1, 1, 1, 1))
            parts.append(F.adaptive_avg_pool3d((vx3 < mthr_d).float() * mm, sub).flatten(2) / inv)
        return torch.cat(parts, dim=1), mw_sub.unsqueeze(1)

    def _xmod_pair_info(
        self, i: int, B: int, box: tuple[int, int, int], ras_sh: tuple[int, ...],
        ras_affs: list[np.ndarray], sess_ids: list[int], mod_tags: list[int],
    ):
        b = i ^ 1
        if b >= B or sess_ids[i] != sess_ids[b] or mod_tags[i] == mod_tags[b]:
            return None
        ta, tb = int(mod_tags[i]), int(mod_tags[b])
        rc = tb if (self.xmod_reg_head is not None and 0 <= tb <= 4) else -1
        dm = XMOD_DM.get((ta, tb), 0) if self.xmod_diff_head is not None else 0
        if rc < 0 and dm == 0:
            return None
        sh_a = np.eye(4, dtype=np.float64)
        sh_a[:3, 3] = [-((bo - r) // 2) for bo, r in zip(box, ras_sh)]
        try:
            m_ab = np.linalg.solve(
                np.asarray(ras_affs[b], dtype=np.float64),
                np.asarray(ras_affs[i], dtype=np.float64) @ sh_a,
            )[:3, :]
            if np.isfinite(m_ab).all():
                return b, rc, dm, m_ab.astype(np.float32)
        except np.linalg.LinAlgError:
            pass
        return None

    def _xmod_targets(
        self, i: int, xmod_pair, images: list[Tensor], masks: list[Tensor],
        vix: Tensor, viy: Tensor, viz: Tensor, grid: tuple[int, int, int], patch: tuple[int, int, int],
        sub_off: Tensor, vx3: Tensor, vm3: Tensor, w_sub: Tensor, img_clean: Tensor | None,
        norm_stats: Tensor | None, num_samples: int, num_visible: int, tdt: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        dev = vx3.device
        sub = self.sub_cells
        nb = sub**3
        if xmod_pair is None:
            return (
                torch.zeros((num_samples, num_visible, nb), device=dev, dtype=tdt),
                torch.zeros((num_samples, num_visible, nb), device=dev, dtype=tdt),
                self._xmod_neg1.expand(num_samples),
                torch.zeros((num_samples, num_visible, 6, nb), device=dev, dtype=torch.uint8),
                torch.zeros((num_samples, 6), device=dev, dtype=torch.int64),
                torch.zeros((num_samples, 6), device=dev, dtype=torch.float32),
            )
        b, rc, dm, m_ab = xmod_pair
        px, py, pz = patch
        sv = num_samples * num_visible
        base_p3 = torch.stack([vix * px, viy * py, viz * pz], dim=-1).reshape(-1, 1, 3).float()
        p_pts = (base_p3 + sub_off[None]).reshape(-1, 3)
        m_t = torch.from_numpy(m_ab).to(dev)
        q_pts = p_pts @ m_t[:, :3].t() + m_t[:, 3]
        Rxb, Ryb, Rzb = images[b].shape
        grid_b = torch.stack(
            [
                2.0 * q_pts[:, 2] / max(Rzb - 1, 1) - 1.0,
                2.0 * q_pts[:, 1] / max(Ryb - 1, 1) - 1.0,
                2.0 * q_pts[:, 0] / max(Rxb - 1, 1) - 1.0,
            ],
            dim=-1,
        ).view(1, 1, 1, -1, 3)
        vol_b = torch.stack([images[b].float(), masks[b].float()], dim=0).unsqueeze(0)
        v_acc, m_acc = F.grid_sample(vol_b, grid_b, mode="bilinear", padding_mode="zeros", align_corners=True)[0, :, 0, 0]
        mb_ok = m_acc >= 0.5
        zb = (v_acc / m_acc.clamp_min(1e-6)).reshape(sv, nb)

        ma = w_sub.reshape(-1) >= 0.5
        iou_ok = (ma & mb_ok).sum().float() / (ma | mb_ok).sum().float().clamp_min(1.0) >= self.xmod_min_iou
        if img_clean is not None:
            vp_c = _gather_patches(img_clean, grid, patch, vix, viy, viz).reshape(-1, 1, px, py, pz).float()
            dirty = ((vx3 - vp_c).abs() > 1e-3) & (vm3 > 0.5)
            synth_ok = F.adaptive_max_pool3d(dirty.float(), sub).flatten() == 0.0
        else:
            synth_ok = torch.ones_like(mb_ok)

        xw = torch.where(mb_ok & synth_ok & iou_ok, w_sub.reshape(-1), 0.0).reshape(sv, nb)
        za = F.adaptive_avg_pool3d(vx3 * vm3, sub).flatten(1) / w_sub.clamp_min(1e-6)
        rch_i = (
            torch.where(iou_ok, self._xmod_rc[rc], self._xmod_neg1).expand(num_samples)
            if rc >= 0
            else self._xmod_neg1.expand(num_samples)
        )
        dt_i = torch.zeros((sv, 6, nb), device=dev, dtype=torch.uint8)
        dch_i = torch.zeros((6,), device=dev, dtype=torch.int64)
        dmask_i = torch.zeros((6,), device=dev, dtype=torch.float32)
        iou_f = iou_ok.float()
        if dm == 1 or dm == 2:
            dt_i[:, :4] = ((za - zb)[:, None, :] > self._thr_xm4).to(torch.uint8)
            dch_i[:4] = self._xmod_ch[dm - 1]
            dmask_i[:4] = iou_f
        elif dm == 4:
            dt_i[:, :3] = (zb[:, None, :] > self._thr_xmf).to(torch.uint8)
            dch_i[:3] = self._xmod_ch[4, :3]
            dmask_i[:3] = iou_f
        elif dm == 3:
            dt_i[:, :3] = ((za - zb)[:, None, :] > self._thr_xm3).to(torch.uint8)
            dch_i[:3] = self._xmod_ch[2, :3]
            dmask_i[:3] = iou_f
            if norm_stats is not None:
                ra = za * norm_stats[i, 1] + norm_stats[i, 0]
                rb = zb * norm_stats[b, 1] + norm_stats[b, 0]
                vm_x = xw > 0.0
                vcnt = vm_x.sum()
                adc_ok = (vcnt >= 64) & (
                    ((ra > 0) & (rb > 0) & vm_x).sum().float() / vcnt.clamp_min(1).float() >= 0.90
                )
                lr = torch.log(ra.clamp_min(1e-3) / rb.clamp_min(1e-3))
                lrf, vmf = lr.reshape(-1)[::4], vm_x.reshape(-1)[::4]
                mid = (vmf.sum() // 2).clamp(max=lrf.numel() - 1)
                med = torch.where(vmf, lrf, float("inf")).sort().values[mid]
                med = torch.where(torch.isfinite(med), med, med.new_zeros(()))
                mad = torch.where(vmf, (lrf - med).abs(), float("inf")).sort().values[mid]
                mad = torch.where(torch.isfinite(mad), mad, mad.new_ones(()))
                lrz = (lr - med) / (1.4826 * mad).clamp_min(0.1)
                dt_i[:, 3:6] = (lrz[:, None, :] > self._thr_adc).to(torch.uint8)
                dch_i[3:6] = self._xmod_ch[3, :3]
                dmask_i[3:6] = (adc_ok & iou_ok).float()
        return (
            xw.reshape(num_samples, num_visible, nb).to(tdt),
            zb.reshape(num_samples, num_visible, nb).to(tdt),
            rch_i,
            dt_i.reshape(num_samples, num_visible, 6, nb),
            dch_i[None].expand(num_samples, 6),
            dmask_i[None].expand(num_samples, 6),
        )

    @torch.no_grad()
    def prepare_tokens(
        self,
        images: Float[Tensor, "B X Y Z"],
        mask: Float[Tensor, "B X Y Z"],
        num_visible: int,
        num_predict: int | None = None,
        num_samples: int = 1,
        token_mm: int | None = None,
    ) -> dict[str, Tensor | int]:
        """Fixed-grid 1 mm MAE tokenization (for non-native baseline configs)."""
        B = images.shape[0]
        assert tuple(images.shape[1:]) == tuple(self.grid_size)
        base_p = self.patch_size[0]
        tok_p = int(token_mm) if token_mm is not None else base_p
        assert tok_p % base_p == 0, f"token_mm ({tok_p}) must be a multiple of patch_size ({base_p})"
        stride = tok_p // base_p
        tok_grid = tuple(s // tok_p for s in self.grid_size)

        patches = patchify3d(images, tok_p)
        mask_patches = patchify3d(mask, tok_p)
        coord = (
            self.coord_grid.expand(B, -1, -1)
            if stride == 1
            else (make_coord_grid(self.grid_size, tok_p, device=images.device) * stride).expand(B, -1, -1)
        )

        seq_length = None if num_predict is None else num_visible + num_predict
        cube = (tok_grid, self.mask_cube) if self.mask_cube else None
        order = sample_sequences(
            mask_patches, num_samples, seq_length, min_mask_frac=self.min_mask_frac, cube=cube
        )
        num_predict = order.shape[2] - num_visible
        batch_ids = torch.arange(B, device=images.device)[:, None, None]
        patches = patches[batch_ids, order].flatten(0, 1)
        mask_patches = mask_patches[batch_ids, order].flatten(0, 1)
        coord = coord[batch_ids, order].flatten(0, 1)

        vis_patches, target_patches = torch.split(patches, [num_visible, num_predict], dim=1)
        _, target_mask_patches = torch.split(mask_patches, [num_visible, num_predict], dim=1)
        vis_coord, target_coord = torch.split(coord, [num_visible, num_predict], dim=1)

        if stride > 1:
            vis_patches = _pool_patches(vis_patches, tok_p, base_p)
            target_patches = _pool_patches(target_patches, tok_p, base_p)
            target_mask_patches = _pool_patches(target_mask_patches, tok_p, base_p)

        dt = torch.bfloat16 if images.is_cuda else vis_patches.dtype
        return {
            "B": B,
            "vis_patches": vis_patches.to(dt),
            "target_patches": target_patches.to(dt),
            "target_mask_patches": target_mask_patches.to(dt),
            "vis_coord": vis_coord,
            "target_coord": target_coord,
        }

    @torch.no_grad()
    def prepare_tokens_native(
        self,
        images: list[Tensor],
        masks: list[Tensor],
        spacings: list[tuple[float, float, float]],
        num_visible: int,
        num_predict: int,
        num_samples: int = 1,
        token_mm: int | None = None,
        is_patho: Tensor | list[bool] | None = None,
        lims: list[tuple[Tensor, Tensor] | None] | Tensor | None = None,
        centers_ras: list[list[tuple[int, int, int]]] | None = None,
        ras_affs: list[np.ndarray] | None = None,
        sess_ids: list[int] | None = None,
        mod_tags: list[int] | None = None,
        norm_stats: Tensor | None = None,
    ) -> dict[str, Tensor | int | list]:
        """Zero-sync native-spacing tokenization (no 1 mm resampling, zero-copy patch gather):
        groups scans by spacing for NativeEmbed/NativeHead, pastes physical-mm lesions using
        CPU-presampled in-mask centers (zero CUDA syncs), and computes aux + xmod targets natively."""
        B = len(images)
        dev = images[0].device
        base_p = self.patch_size[0]
        tok_mm = float(token_mm if token_mm is not None else base_p)
        sp_scale = base_p / tok_mm
        sub = self.sub_cells
        seq_len = num_visible + num_predict
        tdt = torch.float16 if dev.type == "cuda" else torch.float32
        pdt = torch.bfloat16 if dev.type == "cuda" else torch.float32
        want_xmod = (
            self.training
            and (self.xmod_reg_head is not None or self.xmod_diff_head is not None)
            and ras_affs is not None
            and sess_ids is not None
            and mod_tags is not None
        )
        want_aux = self.training and (
            want_xmod
            or any(h is not None for h in (self.level_head, self.level_mirror_head, self.lesion_head, self.unified_head))
        )
        stream_id = torch.cuda.current_stream(dev).stream_id if dev.type == "cuda" else 0
        is_patho_cpu = None if is_patho is None else (is_patho if isinstance(is_patho, list) else is_patho.cpu().tolist())

        # group scans by spacing so scans sharing a spacing share one NativeEmbed/NativeHead weight
        by_sp: dict[tuple[float, float, float], list[int]] = {}
        for i, sp in enumerate(spacings):
            by_sp.setdefault(sp, []).append(i)

        native_groups = []
        vis_c_list, tgt_c_list, u_lbl_list = [], [], []
        w_sub_list, t_lvl_list, t_mir_list, mir_w_list, t_les_list, les_w_list = [], [], [], [], [], []
        xw_list, rt_list, rch_list, dt_list, dch_list, dmask_list = [], [], [], [], [], []

        for sp, ids in by_sp.items():
            patch, box, grid, coord_1 = native_geometry(sp, tuple(self.grid_size), tok_mm, base_p, dev, stream_id)
            px, py, pz = patch
            gx, gy, gz = grid
            padded = (gx * px, gy * py, gz * pz)
            eff_sp = tuple(round(s * sp_scale, 6) for s in sp)
            sub_off = None
            if want_xmod:
                sc = (torch.arange(sub, device=dev, dtype=torch.float32) + 0.5) / sub
                ox, oy, oz = torch.meshgrid(sc * px - 0.5, sc * py - 0.5, sc * pz - 0.5, indexing="ij")
                sub_off = torch.stack([ox.reshape(-1), oy.reshape(-1), oz.reshape(-1)], dim=-1)

            g_vp, g_vm, g_tp, g_tm = [], [], [], []
            for i in ids:
                img = images[i].new_zeros(padded, dtype=torch.float32)
                msk = images[i].new_zeros(padded, dtype=torch.float32)
                ras_sh = images[i].shape
                dst, src = fit_slices_3d(ras_sh, box)
                img[dst] = images[i][src]
                msk[dst] = masks[i][src].float()

                xmod_pair = (
                    self._xmod_pair_info(i, B, box, ras_sh, ras_affs, sess_ids, mod_tags) if want_xmod else None
                )

                img_b, msk_b = img.unsqueeze(0), msk.unsqueeze(0)
                img_clean, les_b = None, None
                patho_i = False if is_patho_cpu is None else bool(is_patho_cpu[i])
                if self.training and (self.tumor_prob > 0.0 or self.bilateral_distractor_prob > 0.0) and (not patho_i):
                    u_t = random.random()
                    do_tumor = u_t < self.tumor_prob
                    do_bil = (not do_tumor) and (u_t < self.tumor_prob + self.bilateral_distractor_prob)
                    if do_tumor or do_bil:
                        if xmod_pair is not None:
                            img_clean = img.clone()
                        lim_i = None if lims is None else ([(lims[i, 0], lims[i, 1])] if isinstance(lims, Tensor) else [lims[i]])
                        cen_i = None
                        if centers_ras is not None and centers_ras[i]:
                            off = tuple((b_ - r) // 2 for b_, r in zip(box, ras_sh))
                            cen_i = [[tuple(max(0, min(p_ - 1, c + o)) for c, o, p_ in zip(pt, off, padded)) for pt in centers_ras[i]]]
                        les_b = paste_synthetic_lesions(
                            img_b,
                            msk_b,
                            is_patho=None,
                            prob=1.0,
                            count_range=(1, 1) if do_bil else self.tumor_count,
                            radius_range=self.tumor_radius,
                            edge_range=self.tumor_edge,
                            ring_prob=self.tumor_ring,
                            nodule_prob=self.tumor_nodule,
                            small_mm=self.tumor_small_mm,
                            neg_prob=self.tumor_neg_prob,
                            tissue_adhere_prob=0.0 if do_bil else self.tumor_tissue_adhere_prob,
                            bilateral=do_bil,
                            with_mask=(not do_bil) and (self.lesion_head is not None),
                            spacing=sp,
                            lims=lim_i,
                            presampled_centers=cen_i,
                        )

                mref_b, mref_lo_b, mmsk_b = (
                    self._mirror_refs(img_b, msk_b, spacing=sp)
                    if (self.training and self.level_mirror_head is not None)
                    else (None, None, None)
                )

                # zero-copy mask fraction per token (no full-volume rearrange copy!)
                mask_frac = msk.view(gx, px, gy, py, gz, pz).mean(dim=(1, 3, 5)).reshape(1, -1)
                num_tok = mask_frac.shape[1]
                take = min(seq_len, num_tok)
                scores = torch.rand(1, num_samples, num_tok, device=dev)
                scores = torch.where(mask_frac[:, None, :] >= self.min_mask_frac, scores, 2.0)
                order = scores.argsort(dim=2)[:, :, :take]
                if take < seq_len:
                    order = torch.cat([order, order[:, :, :1].expand(-1, -1, seq_len - take)], dim=2)
                sel = order[0]  # [S, seq_len]

                # zero-copy gather of only the selected tokens
                gy_gz = gy * gz
                ix, rem = sel // gy_gz, sel % gy_gz
                iy, iz = rem // gz, rem % gz
                sel_p = _gather_patches(img, grid, patch, ix, iy, iz).reshape(num_samples, seq_len, -1)
                sel_m = _gather_patches(msk, grid, patch, ix, iy, iz).reshape(num_samples, seq_len, -1)
                sel_c = coord_1[0, sel]
                if take < seq_len:
                    sel_m[:, take:] = 0.0
                    sel_p[:, take:] = 0.0

                vp_full, tp_full = torch.split(sel_p, [num_visible, num_predict], dim=1)
                vm_full, tm_full = torch.split(sel_m, [num_visible, num_predict], dim=1)
                vc, tc = torch.split(sel_c, [num_visible, num_predict], dim=1)

                g_vp.append(vp_full)
                g_vm.append(vm_full)
                g_tp.append(tp_full)
                g_tm.append(tm_full)
                vis_c_list.append(vc)
                tgt_c_list.append(tc)

                if want_aux:
                    vix, viy, viz = ix[:, :num_visible], iy[:, :num_visible], iz[:, :num_visible]
                    vm3 = vm_full.float().reshape(-1, 1, px, py, pz)
                    vx3 = vp_full.float().reshape(-1, 1, px, py, pz)
                    w_sub = F.adaptive_avg_pool3d(vm3, sub).flatten(1)
                    w_sub_list.append(w_sub.to(tdt))

                    if self.level_head is not None:
                        t_lvl_list.append(self._level_targets(vx3, vm3, w_sub).to(tdt))

                    if self.level_mirror_head is not None:
                        mm = _gather_patches(mmsk_b[0], grid, patch, vix, viy, viz).reshape(-1, 1, px, py, pz).float()
                        mr = _gather_patches(mref_b[0], grid, patch, vix, viy, viz).reshape(-1, 1, px, py, pz).float() if self.level_mirror else None
                        ml = _gather_patches(mref_lo_b[0], grid, patch, vix, viy, viz).reshape(-1, 1, px, py, pz).float() if self.level_mirror_dark else None
                        t_mir, mw = self._mirror_targets(vx3, mm, mr, ml)
                        t_mir_list.append(t_mir.to(tdt))
                        mir_w_list.append(mw.to(tdt))
                    del mref_b, mref_lo_b, mmsk_b

                    if self.lesion_head is not None:
                        if les_b is not None:
                            les_vis = les_b[0].view(3, gx, px, gy, py, gz, pz).permute(1, 3, 5, 0, 2, 4, 6)[vix, viy, viz].reshape(-1, 3, px, py, pz).float() * vm3
                            t_les = F.adaptive_avg_pool3d(les_vis, sub).flatten(2) / w_sub.unsqueeze(1).clamp_min(1e-6)
                        else:
                            t_les = w_sub.new_zeros((w_sub.shape[0], 3, sub**3))
                        les_w = torch.zeros_like(w_sub.unsqueeze(1)) if patho_i else w_sub.unsqueeze(1)
                        t_les_list.append(t_les.to(tdt))
                        les_w_list.append(les_w.to(tdt))
                    del les_b

                    if want_xmod:
                        xw_i, rt_i, rch_i, dt_i, dch_i, dmask_i = self._xmod_targets(
                            i, xmod_pair, images, masks, vix, viy, viz, grid, patch, sub_off,
                            vx3, vm3, w_sub, img_clean, norm_stats, num_samples, num_visible, tdt,
                        )
                        xw_list.append(xw_i)
                        rt_list.append(rt_i)
                        rch_list.append(rch_i)
                        dt_list.append(dt_i)
                        dch_list.append(dch_i)
                        dmask_list.append(dmask_i)
                else:
                    del mref_b, mref_lo_b, mmsk_b, les_b
                del img, msk, img_b, msk_b, img_clean

            vp_g, vm_g = torch.cat(g_vp, dim=0), torch.cat(g_vm, dim=0)
            tp_g, tm_g = torch.cat(g_tp, dim=0), torch.cat(g_tm, dim=0)
            if self.training and self.unified_head is not None:
                vp_g, vm_g, u_g = apply_unified_corruptions(
                    vp_g, vm_g, patch, len(ids), num_samples, self.unified_ratio
                )
                u_lbl_list.append(u_g)
            native_groups.append(
                {
                    "spacing": eff_sp,
                    "patch": patch,
                    "n_rows": vp_g.shape[0],
                    "vis_tok": vp_g.to(pdt),
                    "tgt_tok": tp_g.to(pdt),
                    "tgt_msk": tm_g.to(pdt),
                }
            )

        out: dict[str, Tensor | int | list] = {
            "B": B,
            "native_groups": native_groups,
            "vis_coord": torch.cat(vis_c_list, dim=0),
            "target_coord": torch.cat(tgt_c_list, dim=0),
        }
        if want_aux:
            u_all = torch.cat(u_lbl_list, dim=0) if u_lbl_list else None
            clean_tok = None if u_all is None else (u_all == 0).reshape(-1, 1, 1).to(tdt)
            w_sub_all = torch.cat(w_sub_list, dim=0)
            if clean_tok is not None:
                w_sub_all = w_sub_all * clean_tok.squeeze(-1)
            out["w_sub"] = w_sub_all
            if u_all is not None:
                out["unified_labels"] = u_all
            if t_lvl_list:
                out["t_lvl"] = torch.cat(t_lvl_list, dim=0)
            if t_mir_list:
                mw = torch.cat(mir_w_list, dim=0)
                out["t_mir"] = torch.cat(t_mir_list, dim=0)
                out["mir_w"] = mw * clean_tok if clean_tok is not None else mw
            if t_les_list:
                lw = torch.cat(les_w_list, dim=0)
                out["t_les"] = torch.cat(t_les_list, dim=0)
                out["les_w"] = lw * clean_tok if clean_tok is not None else lw
            if xw_list:
                xw_all = torch.cat(xw_list, dim=0)
                if u_all is not None:
                    xw_all = xw_all * (u_all == 0).unsqueeze(-1).to(tdt)
                out["xmod_w"] = xw_all
                out["xmod_rt"] = torch.cat(rt_list, dim=0)
                out["xmod_rch"] = torch.cat(rch_list, dim=0)
                out["xmod_dt"] = torch.cat(dt_list, dim=0)
                out["xmod_dch"] = torch.cat(dch_list, dim=0)
                out["xmod_dmask"] = torch.cat(dmask_list, dim=0)
        return out

    def forward(self, tokens: dict[str, Tensor | int | list]) -> Tensor:
        """Forward + loss on precomputed compact tokens (supports both fixed and NativeEmbed/NativeHead)."""
        B = int(tokens["B"])
        vis_coord = tokens["vis_coord"]
        target_coord = tokens["target_coord"]

        if "native_groups" in tokens:
            groups = tokens["native_groups"]
            canon = ((1.0, 1.0, 1.0), (self.patch_size[0],) * 3)
            non_canon = [(g["spacing"], g["patch"]) for g in groups if (g["spacing"], g["patch"]) != canon]
            embed_ws, head_ws = {}, {}
            if non_canon:
                sps, ps = zip(*non_canon)
                embed_ws = dict(zip(non_canon, self.patch_embed.native_weights(list(sps), list(ps))))
                head_ws = dict(zip(non_canon, self.decoder_head.native_weights(list(sps), list(ps))))
            vis_embeds = torch.cat(
                [
                    self.patch_embed.native(
                        g["vis_tok"], g["spacing"], g["patch"], embed_ws.get((g["spacing"], g["patch"]))
                    )
                    for g in groups
                ],
                dim=0,
            ).contiguous()
            if self.fuse_layers:
                embeds, skip = self.encode_tokens_fuse(vis_embeds, vis_coord.contiguous())
                dec_feats = self.decode_features(embeds, target_coord.contiguous(), skip=skip)
            else:
                embeds = self.encode_tokens(vis_embeds, vis_coord.contiguous())
                dec_feats = self.decode_features(embeds, target_coord.contiguous())
            dec_parts = dec_feats.split([g["n_rows"] for g in groups], dim=0)
            loss_num = dec_feats.new_zeros((), dtype=torch.float32)
            loss_den = dec_feats.new_zeros((), dtype=torch.float32)
            for g, df in zip(groups, dec_parts):
                pred = self.decoder_head.native(
                    df, g["spacing"], g["patch"], head_ws.get((g["spacing"], g["patch"]))
                )
                tm = g["tgt_msk"].float()
                mse = F.mse_loss(pred.float(), g["tgt_tok"].float(), reduction="none")
                # weight each predicted token by its in-mask fraction so all spacings count equally
                loss_num = loss_num + (tm * mse).mean(dim=-1).sum()
                loss_den = loss_den + tm.mean(dim=-1).sum()
            loss = loss_num / loss_den.clamp_min(1e-6)
        else:
            vis_patches = tokens["vis_patches"]
            target_patches = tokens["target_patches"]
            target_mask_patches = tokens["target_mask_patches"]
            if self.fuse_layers:
                embeds, skip = self.encode_tokens_fuse(self.patch_embed(vis_patches), vis_coord)
                pred_patches = self.decoder_head(self.decode_features(embeds, target_coord, skip=skip))
            else:
                embeds = self.forward_encoder(vis_patches, vis_coord)
                pred_patches = self.forward_decoder(embeds, target_coord)
            loss = F.mse_loss(pred_patches, target_patches, reduction="none")
            loss = (target_mask_patches * loss).sum() / target_mask_patches.sum().clamp_min(1e-6)

        if self.training and any(k in tokens for k in ("unified_labels", "t_lvl", "t_mir", "t_les", "xmod_w")):
            vis_tokens = embeds[:, self.class_tokens :]
            active_heads = [
                (name, head)
                for name, head, key in (
                    ("unified", self.unified_head, "unified_labels"),
                    ("level", self.level_head, "t_lvl"),
                    ("mirror", self.level_mirror_head, "t_mir"),
                    ("lesion", self.lesion_head, "t_les"),
                    ("xmod_reg", self.xmod_reg_head, "xmod_rt"),
                    ("xmod_diff", self.xmod_diff_head, "xmod_dt"),
                )
                if head is not None and key in tokens
            ]
            w_cat = torch.cat([h.weight for _, h in active_heads], dim=0)
            b_cat = torch.cat([h.bias for _, h in active_heads], dim=0)
            fused_out = F.linear(vis_tokens, w_cat, b_cat).float()
            head_logits = dict(
                zip(
                    [name for name, _ in active_heads],
                    fused_out.split([h.out_features for _, h in active_heads], dim=-1),
                )
            )

            if "unified" in head_logits:
                u_logits = head_logits["unified"].reshape(-1, 7)
                loss = loss + self.unified_weight * F.cross_entropy(u_logits, tokens["unified_labels"].reshape(-1))

            if "level" in head_logits:
                t_lvl = tokens["t_lvl"].float()
                loss = loss + self.level_weight * weighted_bce(
                    head_logits["level"].reshape(t_lvl.shape), t_lvl, tokens["w_sub"].float().unsqueeze(1)
                )

            if "mirror" in head_logits:
                t_mir = tokens["t_mir"].float()
                mir_w = tokens["mir_w"].float()
                logits_mir = head_logits["mirror"].reshape(t_mir.shape)
                loss = loss + self.level_weight * weighted_bce(logits_mir, t_mir, mir_w)
                if self.mirror_dice_weight > 0.0:
                    loss = loss + self.mirror_dice_weight * per_scan_soft_dice(logits_mir, t_mir, mir_w, B)

            if "lesion" in head_logits:
                t_les = tokens["t_les"].float()
                les_w = tokens["les_w"].float()
                logits_les = head_logits["lesion"].reshape(t_les.shape)
                if self.lesion_mask_weight > 0.0:
                    loss = loss + self.lesion_mask_weight * weighted_bce(logits_les, t_les, les_w)
                if self.lesion_dice_weight > 0.0 or self.lesion_fp_weight > 0.0:
                    dice_loss, fp_loss = per_scan_soft_dice_fp(logits_les, t_les, les_w, B)
                    if self.lesion_dice_weight > 0.0:
                        loss = loss + self.lesion_dice_weight * dice_loss
                    if self.lesion_fp_weight > 0.0:
                        loss = loss + self.lesion_fp_weight * fp_loss

            if "xmod_reg" in head_logits:
                rn, rw = xmod_reg_loss(
                    head_logits["xmod_reg"],
                    tokens["xmod_rt"].float(),
                    tokens["xmod_w"].float(),
                    tokens["xmod_rch"],
                )
                loss = loss + self.xmod_reg_weight * (rn / rw.clamp_min(1e-6))

            if "xmod_diff" in head_logits:
                dn, dws, dd = xmod_diff_loss(
                    head_logits["xmod_diff"],
                    tokens["xmod_dt"],
                    tokens["xmod_w"].float(),
                    tokens["xmod_dch"],
                    tokens["xmod_dmask"],
                    B,
                )
                if self.xmod_diff_weight > 0.0:
                    loss = loss + self.xmod_diff_weight * (dn / dws.clamp_min(1e-6))
                if self.xmod_diff_dice_weight > 0.0:
                    loss = loss + self.xmod_diff_dice_weight * dd

        return loss

    # the methods below implement the brainmarks model contract.
    #   - forward_embeddings: computes a global and dense embedding per input sample
    #   - transform: cpu data transform, runs in loader workers (optional)
    #   - transform_cuda: cuda data transform. you call it inside forward_embeddings (optional)

    def transform(self, sample: ImageInput) -> dict[str, Tensor]:
        image = torch.from_numpy(sample["image"].get_fdata(dtype=np.float32))
        mask = torch.from_numpy(np.asarray(sample["brain_mask"].dataobj) > 0)
        affine = sample["image"].affine
        image, mask, affine = crop_to_mask(image, mask, affine)
        return {"values": image[mask], "mask": mask, "affine": affine}

    def transform_cuda(self, sample: dict[str, Tensor]) -> dict:
        values = sample["values"]
        mask = sample["mask"]
        affine = sample["affine"]
        values = normalize_values(values, self.clip_quantiles)
        image = values.new_zeros(mask.shape).masked_scatter_(mask, values)
        image, mask, affine = reorient_to_ras(image, mask, affine)
        image, mask, affine = resample_to_spacing(image, mask, affine, self.target_spacing)
        image, mask, affine = fit_to_shape(image, mask, affine, self.grid_size)
        return {"image": image, "mask": mask, "affine": affine}

    @torch.inference_mode()
    def forward_embeddings(
        self, samples: list[dict], return_dense: bool = False
    ) -> list[EmbeddingOutput]:
        device = self.coord_grid.device
        patch_grid_size = [size // self.patch_size[0] for size in self.grid_size]

        # one forward per image since the number of patches in the mask varies
        outputs = []
        for sample in samples:
            sample = {
                "values": sample["values"].to(device),
                "mask": sample["mask"].to(device),
                "affine": sample["affine"],
            }
            sample = self.transform_cuda(sample)
            patches = patchify3d(sample["image"][None], self.patch_size[0])
            in_mask = (patchify3d(sample["mask"][None], self.patch_size[0]) > 0).any(dim=2)[0]
            # cudnn attention builds a new graph (~45 ms) for each new sequence length
            with (
                sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]),
                torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
            ):
                tokens = self.forward_encoder(patches[:, in_mask], self.coord_grid[:, in_mask])
            tokens = tokens[0, self.class_tokens :].float()

            output = EmbeddingOutput(
                global_embedding=tokens.mean(dim=0),
                dense_embedding=None,
                dense_affine=None,
                dense_mask=None,
            )
            if return_dense:
                dense = tokens.new_zeros(len(in_mask), self.embed_dim)
                dense[in_mask] = tokens
                output["dense_embedding"] = dense.reshape(*patch_grid_size, self.embed_dim)
                output["dense_affine"] = sample["affine"]
                output["dense_mask"] = in_mask.reshape(patch_grid_size)
            outputs.append(output)
        return outputs


@register_model
def vit_mae_3d(checkpoint: str, random_weights: bool = False) -> ViTMAE3D:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ViTMAE3D.from_config(ckpt["args"])
    if not random_weights:
        model.load_state_dict(ckpt["model"])
    return model


def patchify3d(x: Tensor, patch_size: int = 8) -> Tensor:
    p = patch_size
    x = rearrange(x, "b (gx px) (gy py) (gz pz) -> b (gx gy gz) (px py pz)", px=p, py=p, pz=p)
    return x


def _gather_patches(
    vol: Tensor, grid: tuple[int, int, int], patch: tuple[int, int, int], ix: Tensor, iy: Tensor, iz: Tensor
) -> Tensor:
    gx, gy, gz = grid
    px, py, pz = patch
    return vol.view(gx, px, gy, py, gz, pz).permute(0, 2, 4, 1, 3, 5)[ix, iy, iz]


def native_box(spacing: tuple[float, float, float], box_mm: tuple[int, int, int]) -> tuple[int, int, int]:
    shape = []
    for mm, sp in zip(box_mm, spacing):
        size = mm / sp
        shape.append(round(size) if abs(size - round(size)) < 1e-2 else math.ceil(size))
    return tuple(shape)


@lru_cache(maxsize=4096)
def native_geometry(
    spacing: tuple[float, float, float],
    box_mm: tuple[int, int, int],
    token_mm: float,
    base_p: int,
    device: torch.device,
    stream_id: int = 0,
) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], Tensor]:
    """Per-axis native patch voxels (~token_mm), box in voxels, token grid, and continuous
    token centers in base_p (4 mm) pos_embed table units."""
    patch = tuple(max(1, round(token_mm / sp)) for sp in spacing)
    box = native_box(spacing, box_mm)
    grid = tuple(math.ceil(size / p) for size, p in zip(box, patch))
    centres = []
    for sp, p, size, num, mm in zip(spacing, patch, box, grid, box_mm):
        voxel = (torch.arange(num, dtype=torch.float64, device=device) + 0.5) * p
        centres.append((((voxel - size / 2) * sp + mm / 2) / base_p - 0.5).float())
    coord = torch.stack(torch.meshgrid(*centres, indexing="ij"), dim=-1).reshape(1, -1, 3)
    return patch, box, grid, coord


def unpatchify3d(x: Tensor, grid_size: tuple[int, int, int], patch_size: int = 8) -> Tensor:
    p = patch_size
    gx, gy, gz = [size // patch_size for size in grid_size]
    x = rearrange(
        x,
        "b (gx gy gz) (px py pz) -> b (gx px) (gy py) (gz pz)",
        gx=gx,
        gy=gy,
        gz=gz,
        px=p,
        py=p,
        pz=p,
    )
    return x


def patches_to_volume(
    patches: Float[Tensor, "B L P"],
    patch_ids: Int[Tensor, "B L"],
    grid_size: tuple[int, int, int],
    patch_size: int = 8,
) -> Float[Tensor, "B X Y Z"]:
    B, L, P = patches.shape
    gx, gy, gz = [size // patch_size for size in grid_size]
    grid = patches.new_zeros(B, gx * gy * gz, P)
    batch_ids = torch.arange(B, device=patches.device)[:, None]
    grid[batch_ids, patch_ids] = patches
    images = unpatchify3d(grid, grid_size=grid_size, patch_size=patch_size)
    return images


def make_coord_grid(
    grid_size: tuple[int, int, int],
    patch_size: int = 8,
    device: torch.device | None = None,
) -> Tensor:
    patch_grid_size = tuple(size // patch_size for size in grid_size)
    grid_ids = [torch.arange(size, device=device) for size in patch_grid_size]
    coords = torch.stack(torch.meshgrid(*grid_ids, indexing="ij"), dim=-1)
    coords = coords.reshape(1, -1, 3)
    return coords


def sample_sequences(
    mask_patches: torch.Tensor,
    num_samples: int,
    seq_length: int | None = None,
    min_mask_frac: float = 0.25,
    cube: tuple[tuple[int, int, int], int] | None = None,
) -> torch.Tensor:
    batch_size, num_patches, _ = mask_patches.shape
    mask_frac = mask_patches.mean(dim=2)
    # one independent shuffle per sequence, with patches outside the mask sorted last so
    # they are only used when a volume has too few mask patches
    scores = torch.rand(batch_size, num_samples, num_patches, device=mask_patches.device)
    if cube is not None:
        # cube: (patch grid, edge in patches). one uniform score per cube, shared by its patches,
        # so they are ordered (visible / predicted) together; the white noise only breaks ties
        # inside a cube. The cube grid is shifted by a random offset per sequence, so no two
        # patches are always in the same cube
        grid, edge = cube
        num_seq = batch_size * num_samples
        axes = [torch.arange(size, device=scores.device) for size in grid]
        coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(1, num_patches, 3)
        offset = torch.randint(0, edge, (num_seq, 1, 3), device=scores.device)
        cells = (coords + offset) // edge
        cx, cy, cz = [size // edge + 2 for size in grid]
        cell_ids = (cells[..., 0] * cy + cells[..., 1]) * cz + cells[..., 2]
        cell_scores = torch.rand(num_seq, cx * cy * cz, device=scores.device)
        cell_scores = torch.gather(cell_scores, 1, cell_ids).reshape(batch_size, num_samples, num_patches)
        scores = cell_scores + 1e-6 * scores
    scores = torch.where(mask_frac[:, None, :] >= min_mask_frac, scores, 2.0)
    if seq_length is None:
        # one host sync to get the longest mask sequence in the batch
        seq_length = (mask_frac >= min_mask_frac).sum(dim=1).max().item()
    order = scores.argsort(dim=2)[:, :, :seq_length]
    return order


# JAX ViT xavier uniform init
# https://github.com/facebookresearch/capi/blob/main/model.py
def _init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm) and m.elementwise_affine:
        nn.init.constant_(m.weight, 1.0)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def _pool_patches(patches: Tensor, src_p: int, dst_p: int) -> Tensor:
    # downsample [B, N, src_p^3] -> [B, N, dst_p^3] for late 8 mm -> 4 mm training on one patch_embed
    B, N, _ = patches.shape
    x = patches.reshape(B * N, 1, src_p, src_p, src_p)
    return F.avg_pool3d(x, kernel_size=src_p // dst_p).reshape(B, N, dst_p**3)
