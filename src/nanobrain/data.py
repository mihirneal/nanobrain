import functools
import io
import math
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Bool, Float
from omegaconf import DictConfig
from torch import Tensor
from torch.utils.data import Dataset, Sampler

_MOD_DIRS = frozenset(("anat", "dwi", "func", "fmap", "perf"))
_TAG_TO_MOD = ("T1w", "T1c", "FLAIR", "DWI", "other", "other", "other")
_SUF_TAG = {"T1w": 0, "T1c": 1, "FLAIR": 2, "dwi_bval0": 4, "T2w": 5}
_NAME_TO_TAG = {"T1w": 0, "T1c": 1, "FLAIR": 2, "DWI": 3, "b0": 4, "T2w": 5, "other": 6}
_DWI_TAG, _OTHER_TAG = 3, 6
_DWI_BVAL_RE = re.compile(r"^dwi_bval(\d+)$")

_DEFAULT_PAIR_PREFS: dict[str, dict[str, float]] = {
    "T1c": {"T1w": 0.50, "FLAIR": 0.50},
    "FLAIR": {"T1w": 0.55, "T1c": 0.45},
    "DWI": {"b0": 0.75, "FLAIR": 0.125, "T2w": 0.125},
    "T1w": {"FLAIR": 0.40, "T1c": 0.25, "T2w": 0.20, "DWI": 0.15},
    "b0": {"DWI": 1.0},
}


class Fomo300kDataset(Dataset):
    def __init__(self, root: str | Path, filelist: str | Path):
        self.root = Path(root)
        self.paths = Path(filelist).read_text().split()
        members = pd.read_parquet(
            self.root / "tables" / "shards.parquet", columns=["path", "shard", "offset", "size"]
        )
        members = members.set_index("path").loc[self.paths]
        self.shards = members["shard"].tolist()
        self.offsets = members["offset"].to_numpy()
        self.sizes = members["size"].to_numpy()
        self.patho_flags: np.ndarray | None = None
        self.sess_ids: np.ndarray | None = None
        self.mod_tags: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        # npz members are stored uncompressed, so read them straight from their offset
        with open(self.root / self.shards[index], "rb") as shard:
            shard.seek(self.offsets[index])
            data = shard.read(self.sizes[index])
        with np.load(io.BytesIO(data)) as npz:
            sample = {
                "path": self.paths[index],
                "values": torch.from_numpy(npz["values"]),
                "scale": float(npz["scale"]),
                "mask_rle": torch.from_numpy(npz["mask_rle"]),
                "shape": tuple(npz["shape"].tolist()),
                "affine": npz["affine"],
            }
        if self.patho_flags is not None:
            sample["is_patho"] = bool(self.patho_flags[index])
        if self.sess_ids is not None:
            sample["sess_id"] = int(self.sess_ids[index])
        if self.mod_tags is not None:
            sample["mod_tag"] = int(self.mod_tags[index])
        return sample


class InfiniteSampler(Sampler[int]):
    """Endless shuffled passes over the dataset, starting from sample index `start`. With ddp
    each rank takes every world_size-th sample of the same stream."""

    def __init__(
        self,
        num_samples: int,
        seed: int = 0,
        start: int = 0,
        rank: int = 0,
        world_size: int = 1,
        weights: Tensor | None = None,
    ):
        self.num_samples = num_samples
        self.seed = seed
        self.start = start
        self.rank = rank
        self.world_size = world_size
        self.weights = weights

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed)
        index = 0
        while True:
            if self.weights is not None:
                order = torch.multinomial(
                    self.weights, self.num_samples, replacement=True, generator=generator
                ).tolist()
            else:
                order = torch.randperm(self.num_samples, generator=generator).tolist()
            for sample_index in order:
                if index >= self.start and index % self.world_size == self.rank:
                    yield sample_index
                index += 1


def _norm_relpath(p: str) -> str:
    p = p.removeprefix("derivatives/").removeprefix("source/")
    return p.removesuffix(".npz").removesuffix(".nii.gz")


def session_ids(paths: list[str]) -> np.ndarray:
    """Assign an integer session ID to each scan (strips filename and trailing BIDS modality dir)."""
    lut: dict[str, int] = {}
    out = np.empty(len(paths), dtype=np.int64)
    for ii, p in enumerate(paths):
        parts = p.split("/")[:-1]
        if parts and parts[-1] in _MOD_DIRS:
            parts = parts[:-1]
        out[ii] = lut.setdefault("/".join(parts), len(lut))
    return out


def classify_mod_tags(meta: pd.DataFrame) -> np.ndarray:
    """Fine-grained modality tags: 0=T1w, 1=T1c, 2=FLAIR, 3=DWI(b700..1600,mean), 4=b0, 5=T2w, 6=other."""
    out = np.full(len(meta), _OTHER_TAG, dtype=np.int8)
    sufs = meta["suffix"].fillna("").astype(str).tolist()
    dtyps = meta["dwi_type"].fillna("").astype(str).tolist() if "dwi_type" in meta.columns else [""] * len(meta)
    for ii, (s, d) in enumerate(zip(sufs, dtyps)):
        if s in _SUF_TAG:
            out[ii] = _SUF_TAG[s]
        elif (m := _DWI_BVAL_RE.match(s)) and 700 <= int(m.group(1)) <= 1600 and d == "mean":
            out[ii] = _DWI_TAG
    return out


class CrossModSessionPairSampler(Sampler[int]):
    """Yields adjacent same-session cross-modality pairs (2k, 2k+1) for xmod physics supervision."""

    def __init__(
        self,
        base: Sampler[int],
        sess_ids: np.ndarray,
        mod_tags: np.ndarray,
        seed: int = 0,
        pair_prefs: dict[str, dict[str, float]] | None = None,
    ):
        self.base = base
        self.sess_ids = sess_ids
        self.mod_tags = mod_tags
        self.seed = int(seed)
        raw_prefs = _DEFAULT_PAIR_PREFS if pair_prefs is None else pair_prefs
        self.pair_prefs: dict[int, list[tuple[float, int]]] = {
            _NAME_TO_TAG[k]: [(float(p), _NAME_TO_TAG[t]) for t, p in v.items() if float(p) > 0.0]
            for k, v in raw_prefs.items()
        }
        sb: dict[int, dict[int, list[int]]] = {}
        sm: dict[int, list[int]] = {}
        for ii, (s, t) in enumerate(zip(sess_ids.tolist(), mod_tags.tolist())):
            sb.setdefault(s, {}).setdefault(t, []).append(ii)
            sm.setdefault(s, []).append(ii)
        self.sess_by_tag = {s: {t: np.asarray(v, dtype=np.int64) for t, v in d.items()} for s, d in sb.items()}
        self.sess_all = {s: np.asarray(v, dtype=np.int64) for s, v in sm.items()}
        bw = getattr(base, "weights", None)
        self.base_w = bw.detach().cpu().double().numpy() if bw is not None else None

    def _pick_partner(self, ii: int, rng: np.random.Generator) -> int:
        sid = int(self.sess_ids[ii])
        prefs = self.pair_prefs.get(int(self.mod_tags[ii]))
        if prefs:
            stag = self.sess_by_tag[sid]
            avail, probs = [], []
            for p, tag in prefs:
                if tag in stag:
                    avail.append(stag[tag])
                    probs.append(p)
            if avail:
                arr = avail[0]
                if len(avail) > 1:
                    u, acc = rng.random() * sum(probs), 0.0
                    for p, a in zip(probs, avail):
                        acc += p
                        if u < acc:
                            arr = a
                            break
                if len(arr) == 1:
                    return int(arr[0])
                if self.base_w is not None and (tot := float(self.base_w[arr].sum())) > 0.0:
                    k = min(int(np.searchsorted(np.cumsum(self.base_w[arr]), rng.random() * tot, side="right")), len(arr) - 1)
                    return int(arr[k])
                return int(arr[rng.integers(len(arr))])
        m = self.sess_all[sid]
        if len(m) > 1:
            jj = int(m[rng.integers(len(m) - 1)])
            return int(m[-1]) if jj == ii else jj
        return -1

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 7919 * int(getattr(self.base, "start", 0)))
        single = None
        for ii in self.base:
            jj = self._pick_partner(ii, rng)
            if jj < 0:
                if single is None:
                    single = ii
                    continue
                ii, jj, single = single, ii, None
            yield ii
            yield jj


def load_image_metadata(root: str | Path, paths: list[str]) -> pd.DataFrame:
    """Load per-image metadata aligned to `paths` from fomo300k/tables/images.parquet."""
    cols = ["path", "collection", "subject", "modality", "suffix", "dwi_type", "group"]
    df = pd.read_parquet(Path(root) / "tables" / "images.parquet", columns=cols)
    df["_key"] = df["path"].map(_norm_relpath)
    df = df.drop_duplicates("_key").set_index("_key")
    keys = [_norm_relpath(p) for p in paths]
    out = df.reindex(keys)
    assert out["collection"].notna().mean() > 0.99, "load_image_metadata: path mismatch with images.parquet"
    return out


def modality_cap_weights(
    meta: pd.DataFrame,
    modality_weights: dict[str, float],
    cap: float = 4.0,
    patho_flags: np.ndarray | None = None,
    patho_upsample: float | dict[str, float] = 1.0,
) -> tuple[Tensor, list[str]]:
    """Per-image sampling weights combining a per-(subject, modality) soft cap with target modality shares."""
    tags = classify_mod_tags(meta)
    mods = [_TAG_TO_MOD[int(t)] for t in tags]

    subj_keys = [
        f"{c}/{s}" for c, s in zip(meta["collection"].fillna(""), meta["subject"].fillna(""))
    ]
    sm_counts: dict[tuple[str, str], int] = {}
    for k, m in zip(subj_keys, mods):
        sm_counts[(k, m)] = sm_counts.get((k, m), 0) + 1
    n_sm = torch.tensor([sm_counts[(k, m)] for k, m in zip(subj_keys, mods)], dtype=torch.float64)
    u = (cap * torch.tanh(n_sm / cap) / n_sm) if cap > 0 else torch.ones_like(n_sm)

    if patho_flags is not None:
        pf = torch.as_tensor(patho_flags, dtype=torch.bool)
        if isinstance(patho_upsample, dict):
            fac = torch.tensor([float(patho_upsample.get(m, 1.0)) for m in mods], dtype=torch.float64)
            u = torch.where(pf, u * fac, u)
        elif float(patho_upsample) != 1.0:
            u = torch.where(pf, u * float(patho_upsample), u)

    present = set(mods)
    target = {m: float(v) for m, v in modality_weights.items() if m in present and float(v) > 0}
    tot = sum(target.values())
    assert tot > 0, f"modality_weights has no positive mass on {present}"
    mod_arr = np.asarray(mods)
    w = torch.zeros_like(u)
    for m, share in target.items():
        idx = torch.from_numpy(mod_arr == m)
        s = u[idx].sum()
        if s > 0:
            w[idx] = (share / tot) * (u[idx] / s)
    return w, mods


def pathology_flags(meta: pd.DataFrame, patho_collections: list[str] | None = None) -> np.ndarray:
    """Boolean mask of scans belonging to known pathology cohorts (tumors/strokes/clinical)."""
    col_set = set(patho_collections or ())
    in_col = meta["collection"].fillna("").isin(col_set).to_numpy()
    grp = meta["group"].fillna("").astype(str).str.lower()
    in_grp = grp.str.contains("tumor|stroke|lesion|glioma|met|infarct", regex=True).to_numpy()
    return in_col | in_grp


def brle_to_dense(mask_rle: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    # mask_rle is a binary run length encoding, alternating false and true runs starting
    # with false
    X, Y, Z = shape
    run_lengths = mask_rle.long()
    run_flags = torch.arange(len(run_lengths), device=mask_rle.device) % 2 == 1
    mask = torch.repeat_interleave(run_flags, run_lengths, output_size=X * Y * Z)
    return mask.reshape(shape)


def crop_to_mask(
    image: Float[Tensor, "X Y Z"], mask: Bool[Tensor, "X Y Z"], affine: np.ndarray
) -> tuple[Tensor, Tensor, np.ndarray]:
    starts = []
    stops = []
    for axis in range(3):
        other_axes = tuple(other for other in range(3) if other != axis)
        ids = mask.any(dim=other_axes).nonzero()[:, 0]
        starts.append(ids.min().item())
        stops.append(ids.max().item() + 1)
    crop = tuple(slice(start, stop) for start, stop in zip(starts, stops))

    shift = np.eye(4)
    shift[:3, 3] = starts
    return image[crop], mask[crop], affine @ shift


def reorient_to_ras(
    image: Float[Tensor, "X Y Z"], mask: Bool[Tensor, "X Y Z"], affine: np.ndarray
) -> tuple[Tensor, Tensor, np.ndarray]:
    # same as nibabel apply_orientation: flip input axes, then permute
    ornt = nib.orientations.io_orientation(affine)
    flip_axes = [axis for axis in range(3) if ornt[axis, 1] == -1]
    order = np.argsort(ornt[:, 0]).tolist()
    new_affine = affine @ nib.orientations.inv_ornt_aff(ornt, image.shape)
    image = image.flip(flip_axes).permute(order)
    mask = mask.flip(flip_axes).permute(order)
    return image, mask, new_affine


def resample_to_spacing(
    image: Float[Tensor, "X Y Z"],
    mask: Bool[Tensor, "X Y Z"],
    affine: np.ndarray,
    target_spacing: float = 1.0,
) -> tuple[Tensor, Float[Tensor, "X Y Z"], np.ndarray]:
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    shape = np.array(image.shape)
    new_shape = np.maximum(np.round(shape * spacing / target_spacing), 1).astype(int)

    # anti-aliasing for downsampled axes, sigma rule from skimage.transform.resize
    sigmas = np.maximum(0, (target_spacing / spacing - 1) / 2)
    image = gaussian_smooth(image, sigmas.tolist())

    new_size = new_shape.tolist()
    image = F.interpolate(image[None, None], size=new_size, mode="trilinear")[0, 0]
    mask = F.interpolate(mask[None, None].float(), size=new_size, mode="nearest-exact")[0, 0]
    image = image * mask

    # interpolate maps output voxel i to input voxel (i + 0.5) * scale - 0.5
    scale = shape / new_shape
    resample = np.eye(4)
    resample[:3, :3] = np.diag(scale)
    resample[:3, 3] = 0.5 * scale - 0.5
    return image, mask, affine @ resample


def gaussian_smooth(image: Float[Tensor, "X Y Z"], sigmas: list[float]) -> Float[Tensor, "X Y Z"]:
    # separable gaussian, sigmas in voxels per axis, zero padded
    for axis, sigma in enumerate(sigmas):
        if sigma <= 0:
            continue
        radius = math.ceil(3 * sigma)
        offsets = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
        kernel = torch.exp(-(offsets**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        lines = image.movedim(axis, -1)
        lines_shape = lines.shape
        lines = F.conv1d(lines.reshape(-1, 1, lines_shape[-1]), kernel[None, None], padding=radius)
        image = lines.reshape(lines_shape).movedim(-1, axis)
    return image


def fit_to_shape(
    image: Float[Tensor, "X Y Z"],
    mask: Float[Tensor, "X Y Z"],
    affine: np.ndarray,
    target_shape: tuple[int, int, int],
) -> tuple[Tensor, Tensor, np.ndarray]:
    # center pad or crop. F.pad takes pads last dim first, negative pads crop
    befores = []
    pad = []
    for axis in reversed(range(3)):
        diff = target_shape[axis] - image.shape[axis]
        before = diff // 2
        befores.insert(0, before)
        pad += [before, diff - before]

    shift = np.eye(4)
    shift[:3, 3] = -np.array(befores)
    return F.pad(image, pad), F.pad(mask, pad), affine @ shift


def normalize_values(
    values: Float[Tensor, " N"], clip_quantiles: tuple[float, float] = (0.005, 0.995)
) -> Float[Tensor, " N"]:
    # nearest rank clip thresholds. torch.quantile needs a q tensor, and copying it to the gpu syncs
    # cf https://docs.pytorch.org/devlogs/eager/2026-08-11-hidden-h2d-sync/
    # nb, another option would a torch module with fixed q tensor buffer. but can't be bothered.
    sorted_values = values.sort().values
    last = len(values) - 1
    low = sorted_values[round(clip_quantiles[0] * last)]
    high = sorted_values[round(clip_quantiles[1] * last)]
    values = values.clamp(low, high)
    values = (values - values.mean()) / values.std(correction=0).clamp_min(1e-6)
    return values


def native_spacing(affine: np.ndarray, target_spacing: float = 1.0) -> tuple[float, float, float]:
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    return tuple(
        target_spacing if abs(sp - target_spacing) < 1e-3 else round(float(sp), 4) for sp in spacing
    )


def fit_slices_3d(shape: tuple[int, ...], target_shape: tuple[int, ...]):
    dst, src = [], []
    for size, target in zip(shape, target_shape):
        before = (target - size) // 2
        start = max(before, 0)
        stop = max(min(target, size + before), start)
        dst.append(slice(start, stop))
        src.append(slice(start - before, stop - before))
    return tuple(dst), tuple(src)


def _int16_clip(values: np.ndarray, scale: float, clip_quantiles: tuple[float, float]):
    if values.dtype != np.int16 or not scale > 0:
        return None
    cum = np.cumsum(np.bincount(values.view(np.uint16) ^ np.uint16(0x8000), minlength=65536))
    last = len(values) - 1
    ranks = [round(clip_quantiles[0] * last), round(clip_quantiles[1] * last)]
    ints = np.searchsorted(cum, ranks, side="right") - 32768
    low, high = ints.astype(np.float32) * np.float32(scale)
    return float(low), float(high)


def _sample_rle_centers_ras(
    mask_rle: np.ndarray, shape: tuple[int, int, int], flip_axes: list[int], order: list[int], k: int = 5
) -> list[tuple[int, int, int]]:
    """Sample k uniform random in-mask RAS voxel centers from RLE runs on CPU (zero GPU sync)."""
    runs = mask_rle.astype(np.int64, copy=False)
    tlen = runs[1::2]
    if len(tlen) == 0:
        return []
    tcum = np.cumsum(tlen)
    total = int(tcum[-1])
    if total <= 0:
        return []
    starts = (np.cumsum(runs) - runs)[1::2]
    pick = np.random.randint(0, total, size=k)
    ri = np.searchsorted(tcum, pick, side="right")
    prev = np.where(ri > 0, tcum[np.maximum(ri - 1, 0)], 0)
    flat = starts[ri] + (pick - prev)
    X0, Y0, Z0 = int(shape[0]), int(shape[1]), int(shape[2])
    cx = flat // (Y0 * Z0)
    cy = (flat // Z0) % Y0
    cz = flat % Z0
    coords = [cx, cy, cz]
    for a in flip_axes:
        coords[a] = int(shape[a]) - 1 - coords[a]
    o0, o1, o2 = order
    return [(int(coords[o0][j]), int(coords[o1][j]), int(coords[o2][j])) for j in range(k)]


def plan_batch(
    batch: list[dict],
    target_spacing: float = 1.0,
    clip_quantiles: tuple[float, float] = (0.005, 0.995),
    concat: bool = False,
) -> list[dict] | dict:
    """Worker-side collate_fn: precompute int16 histogram clip, RAS orientation, spacing,
    in-mask RAS lesion centers, and (when concat=True) pack values/mask_rle into 2 flat tensors."""
    for s in batch:
        s["clip"] = _int16_clip(s["values"].numpy(), float(s["scale"]), clip_quantiles)
        ornt = nib.orientations.io_orientation(s["affine"])
        flip_axes = [a for a in range(3) if ornt[a, 1] == -1]
        order = np.argsort(ornt[:, 0]).tolist()
        ras_aff = s["affine"] @ nib.orientations.inv_ornt_aff(ornt, s["shape"])
        rot_shape = [s["shape"][a] for a in order]
        spacing = np.linalg.norm(ras_aff[:3, :3], axis=0)
        new_shape = np.maximum(np.round(np.array(rot_shape) * spacing / target_spacing), 1).astype(int).tolist()
        sigmas = np.maximum(0.0, (target_spacing / spacing - 1.0) / 2.0).tolist()
        s["orientation"] = (flip_axes, order)
        s["spacing"] = native_spacing(ras_aff, target_spacing)
        s["ras_aff"] = ras_aff.astype(np.float32)
        s["size"] = (new_shape, sigmas)
        s["centers_ras"] = _sample_rle_centers_ras(s["mask_rle"].numpy(), tuple(s["shape"]), flip_axes, order, k=5)
    if concat and all(s["clip"] is not None for s in batch) and len({(s["values"].dtype, s["mask_rle"].dtype) for s in batch}) == 1:
        for s in batch:
            s["n_values"] = len(s["values"])
            s["n_runs"] = len(s["mask_rle"])
        return {
            "values": torch.cat([s.pop("values") for s in batch]),
            "mask_rle": torch.cat([s.pop("mask_rle") for s in batch]),
            "num_values": torch.tensor([s["n_values"] for s in batch], dtype=torch.int64),
            "num_runs": torch.tensor([s["n_runs"] for s in batch], dtype=torch.int64),
            "scale": torch.tensor([float(s["scale"]) for s in batch], dtype=torch.float32),
            "clip": torch.tensor([s["clip"] for s in batch], dtype=torch.float32),
            "samples": batch,
        }
    return batch


@functools.lru_cache(maxsize=1024)
def _gaussian_kernel(sigma: float, device: torch.device, dtype: torch.dtype, stream_id: int) -> Tensor:
    radius = math.ceil(3 * sigma)
    offsets = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-(offsets**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def _gaussian_smooth_cached(image: Tensor, sigmas: list[float]) -> Tensor:
    stream_id = torch.cuda.current_stream(image.device).stream_id if image.is_cuda else 0
    for axis, sigma in enumerate(sigmas):
        if sigma <= 0:
            continue
        radius = math.ceil(3 * sigma)
        kernel = _gaussian_kernel(sigma, image.device, image.dtype, stream_id)
        lines = image.movedim(axis, -1)
        lines_shape = lines.shape
        lines = F.conv1d(lines.reshape(-1, 1, lines_shape[-1]), kernel[None, None], padding=radius)
        image = lines.reshape(lines_shape).movedim(-1, axis)
    return image


def _cap_native_voxels(
    img: Tensor,
    msk: Tensor,
    sp: tuple[float, float, float],
    ras_aff: np.ndarray | None,
    centers: list[tuple[int, int, int]],
    grid_size: tuple[int, int, int],
    max_vox: int = 72_000_000,
) -> tuple[Tensor, Tensor, tuple[float, float, float], np.ndarray | None, list[tuple[int, int, int]], bool]:
    """Integer-coarsen ultra-high-res (<0.5 mm 3D) scans so no native box exceeds max_vox (~275 MB fp32)."""
    stride = [1, 1, 1]
    eff = list(sp)
    while math.prod(math.ceil(mm / s) for mm, s in zip(grid_size, eff)) > max_vox:
        ax = min(range(3), key=lambda a: eff[a])
        if img.shape[ax] // (stride[ax] * 2) < 4:
            break
        stride[ax] *= 2
        eff[ax] = sp[ax] * stride[ax]
    if stride == [1, 1, 1]:
        return img, msk, sp, ras_aff, centers, False
    st = tuple(stride)
    m_avg = F.avg_pool3d(msk.float()[None, None], st, st)[0, 0]
    v_avg = F.avg_pool3d(img[None, None], st, st)[0, 0]
    new_msk = m_avg >= 0.5
    new_img = torch.where(new_msk, v_avg / m_avg.clamp_min(1e-6), 0.0)
    new_sp = tuple(round(s * k, 4) for s, k in zip(sp, st))
    new_aff = None
    if ras_aff is not None:
        sub = np.diag([float(st[0]), float(st[1]), float(st[2]), 1.0])
        sub[:3, 3] = [(k - 1) * 0.5 for k in st]
        new_aff = ras_aff @ sub
    nx, ny, nz = new_img.shape
    new_centers = [
        (min(nx - 1, cx // st[0]), min(ny - 1, cy // st[1]), min(nz - 1, cz // st[2]))
        for cx, cy, cz in centers
    ]
    return new_img, new_msk, new_sp, new_aff, new_centers, True


def make_batch_transform(
    args: DictConfig,
    model: nn.Module,
    *,
    token_mm: int | None = None,
    num_visible: int | None = None,
    num_predict: int | None = None,
):
    grid_size = tuple(args.grid_size)
    clip_quantiles = tuple(args.clip_quantiles)
    target_spacing = float(args.target_spacing)
    nv = args.num_visible if num_visible is None else int(num_visible)
    np_ = args.num_predict if num_predict is None else int(num_predict)
    ns = int(args.num_samples)

    def fn(batch: list[dict[str, Tensor]] | dict) -> dict[str, Tensor]:
        if isinstance(batch, dict) and "samples" in batch:
            # fast batched GPU unpack from worker-concatenated tensors (2 H2D transfers, 0 syncs)
            samples = batch["samples"]
            dev = batch["values"].device
            B = len(samples)
            nv_list = [s["n_values"] for s in samples]
            nr_list = [s["n_runs"] for s in samples]
            shapes = [tuple(s["shape"]) for s in samples]
            vox = [math.prod(sh) for sh in shapes]
            ids = torch.arange(B, device=dev)
            seg = torch.repeat_interleave(ids, batch["num_values"], output_size=sum(nv_list))
            values = (batch["values"].float() * batch["scale"][seg]).clamp(batch["clip"][seg, 0], batch["clip"][seg, 1])
            parts = values.split(nv_list)
            mean = torch.stack([p.mean() for p in parts])
            std = torch.stack([p.std(correction=0) for p in parts]).clamp_min(1e-6)
            values = (values - mean[seg]) / std[seg]
            lims_t = (batch["clip"] - mean[:, None]) / std[:, None]
            runs = batch["mask_rle"].long()
            rseg = torch.repeat_interleave(ids, batch["num_runs"], output_size=sum(nr_list))
            rstart = batch["num_runs"].cumsum(0) - batch["num_runs"]
            flags = (torch.arange(runs.shape[0], device=dev) - rstart[rseg]) % 2 == 1
            mask_flat = torch.repeat_interleave(flags, runs, output_size=sum(vox))
            img_flat = values.new_zeros(mask_flat.shape).masked_scatter_(mask_flat, values)
            has_aff = "ras_aff" in samples[0]
            imgs, msks, sps, centers_ras = [], [], [], []
            ras_affs = [] if has_aff else None
            capped_flags = []
            for img_v, msk_v, sh, s in zip(img_flat.split(vox), mask_flat.split(vox), shapes, samples):
                img, msk = img_v.view(sh), msk_v.view(sh)
                flip_axes, order = s["orientation"]
                if flip_axes:
                    img, msk = img.flip(flip_axes), msk.flip(flip_axes)
                img, msk = img.permute(order), msk.permute(order)
                img, msk, sp, aff, cen, was_capped = _cap_native_voxels(
                    img, msk, s["spacing"], s["ras_aff"] if has_aff else None, s.get("centers_ras", []), grid_size
                )
                imgs.append(img)
                msks.append(msk)
                sps.append(sp)
                centers_ras.append(cen)
                if has_aff:
                    ras_affs.append(aff)
                capped_flags.append(was_capped)
            if any(capped_flags):
                # release the oversized flat batch buffer by detaching views of the small scans
                for k, was_capped in enumerate(capped_flags):
                    if not was_capped:
                        imgs[k] = imgs[k].clone()
                        msks[k] = msks[k].clone()
            del img_flat, mask_flat, values, parts, seg, runs, rseg
            is_patho_list = [bool(s.get("is_patho", False)) for s in samples] if "is_patho" in samples[0] else None
            sess_list = [int(s["sess_id"]) for s in samples] if "sess_id" in samples[0] else None
            tag_list = [int(s["mod_tag"]) for s in samples] if "mod_tag" in samples[0] else None
            tokens = model.prepare_tokens_native(
                imgs,
                msks,
                sps,
                num_visible=nv,
                num_predict=np_,
                num_samples=ns,
                token_mm=token_mm,
                is_patho=is_patho_list,
                lims=lims_t,
                centers_ras=centers_ras,
                ras_affs=ras_affs,
                sess_ids=sess_list,
                mod_tags=tag_list,
                norm_stats=torch.stack([mean, std], dim=-1),
            )
            return {"tokens": tokens}

        dev = batch[0]["values"].device
        if "size" not in batch[0]:
            batch = plan_batch(batch, target_spacing=target_spacing, clip_quantiles=clip_quantiles)
        if bool(args.get("native", False)):
            has_aff = "ras_aff" in batch[0]
            imgs, msks, sps, lims, centers_ras, nstats = [], [], [], [], [], []
            ras_affs = [] if has_aff else None
            for s in batch:
                values = s["values"].float() * s["scale"]
                clip = s.get("clip")
                if clip is not None:
                    values = values.clamp(clip[0], clip[1])
                    mean = values.mean()
                    std = values.std(correction=0).clamp_min(1e-6)
                    values = (values - mean) / std
                    lims.append(((clip[0] - mean) / std, (clip[1] - mean) / std))
                    nstats.append((mean, std))
                else:
                    sorted_v = values.sort().values
                    last = len(values) - 1
                    lo_v = sorted_v[round(clip_quantiles[0] * last)]
                    hi_v = sorted_v[round(clip_quantiles[1] * last)]
                    values = values.clamp(lo_v, hi_v)
                    mean = values.mean()
                    std = values.std(correction=0).clamp_min(1e-6)
                    values = (values - mean) / std
                    lims.append(None)
                    nstats.append((mean, std))
                mask = brle_to_dense(s["mask_rle"], shape=s["shape"])
                image = values.new_zeros(mask.shape).masked_scatter_(mask, values)
                flip_axes, order = s["orientation"]
                if flip_axes:
                    image, mask = image.flip(flip_axes), mask.flip(flip_axes)
                image, mask = image.permute(order), mask.permute(order)
                image, mask, sp, aff, cen, _ = _cap_native_voxels(
                    image, mask, s["spacing"], s["ras_aff"] if has_aff else None, s.get("centers_ras", []), grid_size
                )
                imgs.append(image)
                msks.append(mask)
                sps.append(sp)
                centers_ras.append(cen)
                if has_aff:
                    ras_affs.append(aff)
            is_patho_list = [bool(s.get("is_patho", False)) for s in batch] if "is_patho" in batch[0] else None
            sess_list = [int(s["sess_id"]) for s in batch] if "sess_id" in batch[0] else None
            tag_list = [int(s["mod_tag"]) for s in batch] if "mod_tag" in batch[0] else None
            norm_stats = torch.stack([torch.stack([m, st]) for m, st in nstats], dim=0)
            tokens = model.prepare_tokens_native(
                imgs,
                msks,
                sps,
                num_visible=nv,
                num_predict=np_,
                num_samples=ns,
                token_mm=token_mm,
                is_patho=is_patho_list,
                lims=lims,
                centers_ras=centers_ras,
                ras_affs=ras_affs,
                sess_ids=sess_list,
                mod_tags=tag_list,
                norm_stats=norm_stats,
            )
            return {"tokens": tokens}

        # fixed-grid fallback: micro-chunks of 4 scans keep dense 1 mm volumes ~1.3 GB instead of ~12.5 GB/thread
        chunk_size = 4 if len(batch) >= 4 else len(batch)
        chunks = []
        for start in range(0, len(batch), chunk_size):
            sub_batch = batch[start : start + chunk_size]
            cb = len(sub_batch)
            images = torch.zeros(cb, *grid_size, device=dev, dtype=torch.float32)
            masks = torch.zeros(cb, *grid_size, device=dev, dtype=torch.float32)
            for img_out, msk_out, s in zip(images, masks, sub_batch):
                values = s["values"].float() * s["scale"]
                clip = s.get("clip")
                if clip is not None:
                    values = values.clamp(clip[0], clip[1])
                    values = (values - values.mean()) / values.std(correction=0).clamp_min(1e-6)
                else:
                    values = normalize_values(values, clip_quantiles)
                mask = brle_to_dense(s["mask_rle"], shape=s["shape"])
                image = values.new_zeros(mask.shape).masked_scatter_(mask, values)
                flip_axes, order = s["orientation"]
                if flip_axes:
                    image, mask = image.flip(flip_axes), mask.flip(flip_axes)
                image, mask = image.permute(order), mask.permute(order)
                new_size, sigmas = s["size"]
                image = _gaussian_smooth_cached(image, sigmas)
                image = F.interpolate(image[None, None], size=new_size, mode="trilinear")[0, 0]
                mask = F.interpolate(mask[None, None].float(), size=new_size, mode="nearest-exact")[0, 0]
                dst, src = fit_slices_3d(image.shape, grid_size)
                torch.mul(image[src], mask[src], out=img_out[dst])
                msk_out[dst] = mask[src]
            chunks.append(
                model.prepare_tokens(
                    images,
                    masks,
                    num_visible=nv,
                    num_predict=np_,
                    num_samples=ns,
                    token_mm=token_mm,
                )
            )
        if len(chunks) == 1:
            return {"tokens": chunks[0]}
        merged: dict[str, Tensor | int] = {"B": len(batch)}
        for k in chunks[0]:
            if k != "B":
                merged[k] = torch.cat([c[k] for c in chunks], dim=0)
        return {"tokens": merged}

    return fn
