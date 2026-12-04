import math
import random

import torch
import torch.nn.functional as F
from torch import Tensor

# Directed (anchor_tag, partner_tag) -> xmod_diff mode:
# 1: T1c-T1w (enhancement), 2: FLAIR-T1w (edema), 3: DWI-b0 (+pseudo-ADC), 4: T1c<->FLAIR
XMOD_DM = {(1, 0): 1, (2, 0): 2, (3, 4): 3, (1, 2): 4, (2, 1): 4}


def weighted_bce(logits: Tensor, target: Tensor, weight: Tensor) -> Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (weight * bce).sum() / (weight.sum() * target.shape[1]).clamp_min(1e-6)


def soft_dice(p: Tensor, y: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    wy = w * y
    has = wy.sum(dim=(1, 3)) > 0.25
    inter = (p * wy).sum(dim=(1, 3))
    denom = (w * (p.square() + y.square())).sum(dim=(1, 3))
    dice = torch.where(has, 1.0 - (2.0 * inter) / (denom + 1e-2), 0.0).sum() / has.sum().clamp_min(1)
    return dice, has


def xmod_reg_loss(logits: Tensor, target: Tensor, weight: Tensor, ch: Tensor) -> tuple[Tensor, Tensor]:
    R, V, NB = target.shape
    pred = logits.float().reshape(R, V, 5, NB).gather(2, ch.clamp(0, 4)[:, None, None, None].expand(R, V, 1, NB)).squeeze(2)
    w = weight * (ch >= 0).float()[:, None, None]
    return (w * F.smooth_l1_loss(pred, target, reduction="none", beta=0.5)).sum(), w.sum()


def xmod_diff_loss(
    logits: Tensor, target_u8: Tensor, weight: Tensor, dch: Tensor, dmask: Tensor, B: int
) -> tuple[Tensor, Tensor, Tensor]:
    R, V, K, NB = target_u8.shape
    dlog = logits.float().reshape(R, V, 17, NB).gather(2, dch[:, None, :, None].expand(R, V, K, NB))
    dw = weight[:, :, None, :] * dmask[:, None, :, None]
    dt = target_u8.float()
    bce = F.binary_cross_entropy_with_logits(dlog, dt, reduction="none")
    dice, _ = soft_dice(torch.sigmoid(dlog).reshape(B, -1, K, NB), dt.reshape(B, -1, K, NB), dw.reshape(B, -1, K, NB))
    return (dw * bce).sum(), dw.sum(), dice


def per_scan_soft_dice_fp(logits: Tensor, target: Tensor, weight: Tensor, B: int) -> tuple[Tensor, Tensor]:
    """Per-scan squared soft-Dice on positive scans + mean-squared false-positive penalty on clean scans."""
    C, NB = target.shape[-2], target.shape[-1]
    p = torch.sigmoid(logits.float()).reshape(B, -1, C, NB)
    y = target.float().reshape(B, -1, C, NB)
    w = weight.float().reshape(B, -1, 1, NB)
    dice_loss, has = soft_dice(p, y, w)
    wsum = w.sum(dim=(1, 3))
    clean = (~has) & (wsum > 0.0)
    fp = (w * p.square()).sum(dim=(1, 3)) / wsum.clamp_min(1e-6)
    fp_loss = torch.where(clean, fp, 0.0).sum() / clean.sum().clamp_min(1)
    return dice_loss, fp_loss


def per_scan_soft_dice(logits: Tensor, target: Tensor, weight: Tensor, B: int) -> Tensor:
    return per_scan_soft_dice_fp(logits, target, weight, B)[0]


@torch.compiler.disable
@torch.no_grad()
def paste_synthetic_lesions(
    images: Tensor,
    mask: Tensor,
    *,
    is_patho: Tensor | None = None,
    prob: float = 0.65,
    count_range: tuple[int, int] = (1, 5),
    radius_range: tuple[float, float] = (2.0, 30.0),
    edge_range: tuple[float, float] = (1.0, 8.0),
    ring_prob: float = 0.5,
    nodule_prob: float = 0.25,
    small_mm: float = 8.0,
    neg_prob: float = 0.0,
    tissue_adhere_prob: float = 0.0,
    bilateral: bool = False,
    with_mask: bool = True,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    lims: list[tuple[Tensor, Tensor] | None] | None = None,
    presampled_centers: list[list[tuple[int, int, int]]] | None = None,
) -> Tensor | None:
    """Paste 1..K lobulated 3D synthetic lesions (or symmetric bilateral distractors when bilateral=True)
    in place on RAS volumes [B, X, Y, Z] with voxel spacing (mm). Zero CUDA stream synchronizations when
    presampled_centers and lims are provided."""
    B, X, Y, Z = images.shape
    dev = images.device
    if prob >= 1.0 and is_patho is None:
        chosen_ids = list(range(B))
    else:
        eligible = torch.ones(B, dtype=torch.bool, device=dev) if is_patho is None else ~is_patho
        chosen = (torch.rand(B, device=dev) < prob) & eligible
        if not chosen.any():
            return None
        chosen_ids = chosen.nonzero(as_tuple=False).flatten().tolist()
    les_dt = torch.float16 if dev.type == "cuda" else images.dtype
    lesion = images.new_zeros((B, 3, X, Y, Z), dtype=les_dt) if (with_mask and not bilateral) else None

    sx, sy, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    c_lo, c_hi = count_range
    r_lo, r_hi = radius_range
    e_lo, e_hi = edge_range
    for i in chosen_ids:
        im = images[i]
        mk = mask[i] > 0.5
        if lims is not None and lims[i] is not None:
            v_min, v_max = lims[i]
        else:
            v_min = torch.where(mk, im, im.new_tensor(float("inf"))).amin()
            v_max = torch.where(mk, im, im.new_tensor(float("-inf"))).amax()
            if not (bool(torch.isfinite(v_min).item()) and bool(torch.isfinite(v_max).item())):
                continue
        n_mass = 1 if bilateral else random.randint(c_lo, c_hi)
        if presampled_centers is not None and len(presampled_centers[i]) >= n_mass:
            if bilateral:
                mid_x = (X - 1) * 0.5
                c_best = max(presampled_centers[i], key=lambda c: abs(c[0] - mid_x) * sx)
                centres_cpu = [c_best]
            else:
                centres_cpu = presampled_centers[i][:n_mass]
            has_hit_cpu = [True] * n_mass
        else:
            cand = torch.stack(
                [
                    torch.randint(0, X, (n_mass, 64), device=dev),
                    torch.randint(0, Y, (n_mass, 64), device=dev),
                    torch.randint(0, Z, (n_mass, 64), device=dev),
                ],
                dim=-1,
            )
            hits = mk[cand[..., 0], cand[..., 1], cand[..., 2]]
            best_c = hits.int().argmax(dim=1)
            centres_cpu = cand[torch.arange(n_mass, device=dev), best_c].cpu().tolist()
            has_hit_cpu = hits.any(dim=1).cpu().tolist()
        u_all = [[random.random() for _ in range(13)] for _ in range(n_mass)]
        for mi in range(n_mass):
            if not has_hit_cpu[mi]:
                continue
            u = u_all[mi]
            is_nodule = u[9] < nodule_prob
            is_ring = (not is_nodule) and (u[4] < ring_prob)
            is_neg = (not is_ring) and (u[10] < neg_prob)
            use_adh = (not bilateral) and (not is_ring) and (u[11] < tissue_adhere_prob)
            adh_inv2s = 1.0 / (2.0 * (0.45 + 0.90 * u[12]) ** 2) if use_adh else 0.0
            r = 2.0 * (9.0 / 2.0) ** u[0] if is_nodule else r_lo * (r_hi / r_lo) ** u[0]
            ax0, ax1, ax2 = r * math.exp(u[1] * 0.4 - 0.2), r * math.exp(u[2] * 0.4 - 0.2), r * math.exp(u[3] * 0.4 - 0.2)
            width = 2.0 if (is_nodule or is_ring) else min(e_lo + u[5] * (e_hi - e_lo), r)
            rim_t = min(3.0 + 5.0 * u[6], 0.6 * r)
            amp = (2.0 + 3.0 * u[7]) if (is_nodule or is_ring) else (0.3 + 2.2 * u[7])
            if is_neg:
                amp = -amp
            core_dark = 0.2 + 0.6 * u[8]

            cx, cy, cz = centres_cpu[mi]
            knots = (0.15 * torch.randn(1, 2, 5, 5, 5, device=dev)).clamp(-0.25, 0.25)
            sides = [((cx, cy, cz), knots), ((X - 1 - cx, cy, cz), knots.flip(2))] if bilateral else [((cx, cy, cz), knots)]
            rx = math.ceil((ax0 / 0.75 + width) / sx)
            ry = math.ceil((ax1 / 0.75 + width) / sy)
            rz = math.ceil((ax2 / 0.75 + width) / sz)
            for (pcx, pcy, pcz), pknots in sides:
                lo0, hi0 = max(pcx - rx, 0), min(pcx + rx + 1, X)
                lo1, hi1 = max(pcy - ry, 0), min(pcy + ry + 1, Y)
                lo2, hi2 = max(pcz - rz, 0), min(pcz + rz + 1, Z)
                xs = (torch.arange(lo0, hi0, device=dev, dtype=torch.float32) - pcx) * sx
                ys = (torch.arange(lo1, hi1, device=dev, dtype=torch.float32) - pcy) * sy
                zs = (torch.arange(lo2, hi2, device=dev, dtype=torch.float32) - pcz) * sz
                d = (
                    (xs / ax0).square()[:, None, None]
                    + (ys / ax1).square()[None, :, None]
                    + (zs / ax2).square()[None, None, :]
                ).sqrt()

                # separable 1D trilinear interpolation on 5x5x5 knots (exact match to grid_sample, zero 3D grid alloc)
                inv_span = 1.0 / (1.6 * r)
                px_u = ((xs * inv_span).clamp(-1.0, 1.0) + 1.0) * 2.0
                py_u = ((ys * inv_span).clamp(-1.0, 1.0) + 1.0) * 2.0
                pz_u = ((zs * inv_span).clamp(-1.0, 1.0) + 1.0) * 2.0
                ix0, iy0, iz0 = px_u.long().clamp(0, 3), py_u.long().clamp(0, 3), pz_u.long().clamp(0, 3)
                wx1, wy1, wz1 = px_u - ix0.float(), py_u - iy0.float(), pz_u - iz0.float()
                kn = pknots[0]
                kn = kn[:, ix0] * (1.0 - wx1)[:, None, None] + kn[:, ix0 + 1] * wx1[:, None, None]
                kn = kn[:, :, iy0] * (1.0 - wy1)[None, :, None] + kn[:, :, iy0 + 1] * wy1[None, :, None]
                noise = kn[:, :, :, iz0] * (1.0 - wz1)[None, None, :] + kn[:, :, :, iz0 + 1] * wz1[None, None, :]
                depth = (1.0 - d * (1.0 + noise[0])) * r
                outer = torch.sigmoid(depth * (4.4 / max(width, 0.5)))
                core = torch.sigmoid((depth - rim_t * (1.0 + 2.0 * noise[1])) * 1.1) if is_ring else torch.zeros_like(outer)
                delta = amp * (outer - core) - core_dark * core

                sl = (slice(lo0, hi0), slice(lo1, hi1), slice(lo2, hi2))
                sub_mk = mk[sl]
                sub_im = im[sl]
                if use_adh:
                    v_seed = im[pcx, pcy, pcz]
                    aff = torch.where(
                        mk[pcx, pcy, pcz],
                        torch.exp(-(sub_im.float() - v_seed.float()).square() * adh_inv2s),
                        1.0,
                    )
                    delta = delta * aff
                    outer = outer * aff
                    core = core * aff
                im[sl] = torch.where(sub_mk, (sub_im + delta).clamp(v_min, v_max), sub_im)
                if lesion is not None:
                    m_f = sub_mk.to(lesion.dtype)
                    rim_m = (outer - core).clamp_min(0.0) * m_f
                    whole_m = outer * m_f
                    lesion[i, 0][sl] = torch.maximum(lesion[i, 0][sl], whole_m)
                    lesion[i, 1][sl] = torch.maximum(lesion[i, 1][sl], rim_m)
                    if r <= small_mm:
                        lesion[i, 2][sl] = torch.maximum(lesion[i, 2][sl], whole_m)
    return lesion


@torch.no_grad()
def apply_unified_corruptions(
    vis_patches: Tensor,
    vis_mask: Tensor,
    patch: int | tuple[int, int, int],
    B: int,
    num_samples: int,
    ratio: float = 0.25,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sync-free 6-way token corruption (0=clean, 1=swap, 2=zero, 3=blur, 4=noise, 5=gamma, 6=down2)
    for isotropic or native anisotropic patch shapes (px, py, pz)."""
    R, V, P = vis_patches.shape
    px, py, pz = (patch, patch, patch) if isinstance(patch, int) else patch
    dev = vis_patches.device
    ok = vis_mask.mean(dim=-1) >= 0.5
    hit = ok & (torch.rand(R, V, device=dev) < ratio)
    labels = torch.where(hit, torch.randint(1, 7, (R, V), device=dev), 0)
    if B < 2:
        labels = torch.where(labels == 1, 0, labels)

    # 1: foreign-scan patch swap (next scan in batch, mean-matched to host scan)
    donor_idx = (torch.arange(B, device=dev) + 1) % B
    donor_rows = (donor_idx[:, None] * num_samples + torch.arange(num_samples, device=dev)[None, :]).reshape(-1)
    d_p, d_m = vis_patches[donor_rows], vis_mask[donor_rows]
    h_mean = (vis_patches * vis_mask).sum(dim=(1, 2), keepdim=True) / vis_mask.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    d_mean = (d_p * d_m).sum(dim=(1, 2), keepdim=True) / d_m.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    d_p = (d_p - d_mean + h_mean) * d_m

    m1 = (labels == 1).unsqueeze(-1)
    out = torch.where(m1, d_p, vis_patches)
    out_m = torch.where(m1, d_m, vis_mask)
    out = torch.where((labels == 2).unsqueeze(-1), torch.zeros_like(out), out)

    x3 = out.float().reshape(-1, 1, px, py, pz)
    m3 = out_m.float().reshape(-1, 1, px, py, pz)
    lbl = labels.reshape(-1, 1, 1, 1, 1)

    kb = (3 if px >= 3 else 1, 3 if py >= 3 else 1, 3 if pz >= 3 else 1)
    pb = tuple(k // 2 for k in kb)
    blur = (F.avg_pool3d(x3 * m3, kernel_size=kb, stride=1, padding=pb) / F.avg_pool3d(m3, kernel_size=kb, stride=1, padding=pb).clamp_min(1e-3)) * m3
    sigma = torch.empty((x3.shape[0], 1, 1, 1, 1), device=dev).uniform_(0.25, 0.75)
    noisy = (x3 + torch.randn_like(x3) * sigma) * m3

    lo = torch.where(m3 > 0.5, x3, x3.new_tensor(float("inf"))).amin(dim=(2, 3, 4), keepdim=True)
    hi = torch.where(m3 > 0.5, x3, x3.new_tensor(float("-inf"))).amax(dim=(2, 3, 4), keepdim=True)
    span = (hi - lo).clamp_min(1e-4)
    u = ((x3 - lo) / span).clamp(0.0, 1.0)
    gamma = torch.exp(torch.empty((x3.shape[0], 1, 1, 1, 1), device=dev).uniform_(-0.7, 0.7))
    gam = (lo + span * u.pow(gamma)) * m3

    res = torch.where(lbl == 3, blur, torch.where(lbl == 4, noisy, torch.where(lbl == 5, gam, x3)))
    kd = (2 if px >= 2 else 1, 2 if py >= 2 else 1, 2 if pz >= 2 else 1)
    if any(k > 1 for k in kd):
        num = F.avg_pool3d(x3 * m3, kernel_size=kd, stride=kd)
        den = F.avg_pool3d(m3, kernel_size=kd, stride=kd).clamp_min(1e-3)
        down = F.interpolate(num / den, size=(px, py, pz), mode="nearest") * m3
        res = torch.where(lbl == 6, down, res)

    return res.reshape(R, V, P).to(vis_patches.dtype), out_m, labels
