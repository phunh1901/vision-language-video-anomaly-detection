"""Discover, verify, and step-align XD-Violence CLIP (512), I3D RGB (1024), and VGGish (128)."""

import hashlib
import io
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

import numpy as np

CLIP_DIM = 512
I3D_DIM = 1024
AUDIO_DIM = 128
MAX_STEP_DIFF = 4
_SAFE_BYTE_RE = re.compile(r"_x([0-9A-Fa-f]{2})_")


_CROP_SUFFIX_RE = re.compile(r"__([0-9])\.npy$", re.IGNORECASE)


def kaggle_safe_name(name):
    """Encode unsafe Kaggle filename bytes identical to V21 upload naming."""
    return "".join(
        chr(b) if (48 <= b <= 57 or 65 <= b <= 90 or 97 <= b <= 122 or chr(b) in "_.-")
        else f"_x{b:02X}_"
        for b in name.encode("utf-8")
    )


def canonical_xd_name(path):
    """Normalize raw or Kaggle-safe (_x23_, _x3D_) XD basenames keeping the crop/modality suffix."""
    name = PurePosixPath(str(path).replace("\\", "/")).name
    return _SAFE_BYTE_RE.sub(lambda m: chr(int(m.group(1), 16)), name).casefold()


def crop_index_from_name(path):
    """Extract crop index 0..9 from __<k>.npy filenames, or 0 for uncropped files."""
    m = _CROP_SUFFIX_RE.search(canonical_xd_name(path))
    return int(m.group(1)) if m else 0


def canonical_xd_stem(path):
    """Normalize raw or Kaggle-safe (_x23_, _x3D_) XD filenames to a crop-agnostic stem."""
    restored = canonical_xd_name(path)
    if restored.endswith("__vggish.npy"):
        return restored[: -len("__vggish.npy")]
    restored = _CROP_SUFFIX_RE.sub("", restored)
    if restored.endswith(".npy"):
        restored = restored[: -len(".npy")]
    return restored


def align_feature_to_clip(array, expected_steps, expected_dim, label, max_diff=MAX_STEP_DIFF):
    """Validate [T, D] feature array and clamp/pad minor tail-step rounding to CLIP steps."""
    arr = np.asarray(array)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] != expected_dim:
        raise ValueError(f"{label}: expected [T, {expected_dim}] array, got {arr.shape}")
    if arr.dtype.kind != "f" or not np.isfinite(arr).all():
        raise ValueError(f"{label}: non-float or non-finite feature values")
    actual = int(arr.shape[0])
    diff = actual - int(expected_steps)
    if abs(diff) > max_diff:
        raise ValueError(
            f"{label}: steps={actual} differs from CLIP steps={expected_steps} "
            f"by more than {max_diff}"
        )
    if diff == 0:
        return arr.astype(np.float16), 0
    if diff > 0:
        return arr[:expected_steps].astype(np.float16), diff
    pad = np.repeat(arr[-1:], -diff, axis=0)
    return np.concatenate([arr, pad], axis=0).astype(np.float16), diff


def _is_npy_with_dim(raw_or_path, expected_dim):
    arr = np.load(
        raw_or_path,
        mmap_mode="r" if isinstance(raw_or_path, Path) else None,
        allow_pickle=False,
    )
    return (
        arr.ndim == 2
        and arr.shape[0] > 0
        and arr.shape[1] == expected_dim
        and arr.dtype.kind == "f"
    )


def _shallow_dirs(root, target_name, max_depth=6):
    hits, queue = [], [(root, 0)]
    while queue:
        current, depth = queue.pop(0)
        if not current.is_dir():
            continue
        if current.name == target_name:
            hits.append(current)
            continue
        if depth >= max_depth:
            continue
        for child in sorted(current.iterdir()):
            if child.is_dir():
                queue.append((child, depth + 1))
    return hits


def _dir_has_dim(directory, expected_dim):
    for path in sorted(directory.glob("*.npy")):
        return _is_npy_with_dim(path, expected_dim)
    return False


class _ModalityStore:
    """Shared discovery, duplicate checking, hashing, and alignment for I3D/VGGish stores."""

    def __init__(
        self, root, dim, train_folder, test_folder, required_suffix, tag, allow_multicrop=False
    ):
        self.root = Path(root)
        self.dim = int(dim)
        self.train_folder = train_folder
        self.test_folder = test_folder
        self.required_suffix = required_suffix
        self.tag = tag
        self.allow_multicrop = bool(allow_multicrop)
        self.train_index = {}
        self.test_index = {}
        self.train_crops = defaultdict(dict)
        self.test_crops = defaultdict(dict)
        self.checked = {}
        self._archives = {}
        self._discover()

    def _discover(self):
        if not self.root.exists():
            raise FileNotFoundError(f"{self.tag} root does not exist: {self.root}")
        test_dirs = [
            d for d in _shallow_dirs(self.root, self.test_folder) if _dir_has_dim(d, self.dim)
        ]
        train_dirs = [
            d for d in _shallow_dirs(self.root, self.train_folder) if _dir_has_dim(d, self.dim)
        ]
        if test_dirs and train_dirs:
            self.test_index, self.test_crops = self._index_dirs(test_dirs, self.test_folder)
            self.train_index, self.train_crops = self._index_dirs(train_dirs, self.train_folder)
            return
        zips = sorted(
            p for p in self.root.rglob("*.zip") if p.is_file() and self._zip_matches(p)
        )
        if len(zips) == 1:
            self._index_zip(zips[0])
            return
        raise FileNotFoundError(
            f"Expected {self.tag} {self.train_folder}/ and {self.test_folder}/ "
            f"({self.dim}-dim) under {self.root}."
        )

    def _matches_suffix(self, filename):
        name = canonical_xd_name(filename)
        if self.allow_multicrop:
            return bool(_CROP_SUFFIX_RE.search(name))
        return name.endswith(self.required_suffix)

    def _zip_matches(self, zip_path):
        tr_tag = f"/{self.train_folder}/"
        te_tag = f"/{self.test_folder}/"
        try:
            with ZipFile(zip_path) as zf:
                names = zf.namelist()
                has_tr = any(tr_tag in "/" + n and self._matches_suffix(n) for n in names)
                has_te = any(te_tag in "/" + n and self._matches_suffix(n) for n in names)
                if not (has_tr and has_te):
                    return False
                sample = next(n for n in names if te_tag in "/" + n and self._matches_suffix(n))
                return _is_npy_with_dim(io.BytesIO(zf.read(sample)), self.dim)
        except (BadZipFile, OSError, ValueError):
            return False

    def _index_dirs(self, dirs, label):
        grouped = defaultdict(list)
        crops_grouped = defaultdict(lambda: defaultdict(list))
        for directory in dirs:
            for path in sorted(directory.glob("*.npy")):
                if self._matches_suffix(path.name):
                    stem = canonical_xd_stem(path.name)
                    cidx = crop_index_from_name(path.name) if self.allow_multicrop else 0
                    crops_grouped[stem][cidx].append((path, None))
                    if cidx == 0:
                        grouped[stem].append((path, None))
        crops_out = defaultdict(dict)
        for stem, cdict in crops_grouped.items():
            for cidx, locs in cdict.items():
                crops_out[stem][cidx] = locs[0]
            if stem not in grouped:
                first_c = min(cdict)
                grouped[stem].append(cdict[first_c][0])
        return self._resolve_duplicates(grouped, label), crops_out

    def _index_zip(self, zip_path):
        zf = ZipFile(zip_path)
        self._archives[zip_path] = zf
        tr_tag = f"/{self.train_folder}/"
        te_tag = f"/{self.test_folder}/"
        train_grouped, test_grouped = defaultdict(list), defaultdict(list)
        tr_crops, te_crops = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
        for name in sorted(zf.namelist()):
            if not self._matches_suffix(name):
                continue
            norm = "/" + name
            stem = canonical_xd_stem(name)
            cidx = crop_index_from_name(name) if self.allow_multicrop else 0
            if te_tag in norm:
                te_crops[stem][cidx].append((zip_path, name))
                if cidx == 0:
                    test_grouped[stem].append((zip_path, name))
            elif tr_tag in norm:
                tr_crops[stem][cidx].append((zip_path, name))
                if cidx == 0:
                    train_grouped[stem].append((zip_path, name))
        for src, dst, grp in ((te_crops, self.test_crops, test_grouped), (tr_crops, self.train_crops, train_grouped)):
            for stem, cdict in src.items():
                for cidx, locs in cdict.items():
                    dst[stem][cidx] = locs[0]
                if stem not in grp:
                    grp[stem].append(cdict[min(cdict)][0])
        self.test_index = self._resolve_duplicates(test_grouped, self.test_folder)
        self.train_index = self._resolve_duplicates(train_grouped, self.train_folder)

    def _read_raw(self, loc):
        path, member = loc
        if member is None:
            return path.read_bytes()
        return self._archives[path].read(member)

    def _resolve_duplicates(self, grouped, label):
        resolved = {}
        for stem, locs in grouped.items():
            if len(locs) == 1:
                resolved[stem] = locs[0]
                continue
            digests = {hashlib.sha256(self._read_raw(loc)).hexdigest() for loc in locs}
            if len(digests) != 1:
                raise ValueError(
                    f"Conflicting duplicate {self.tag} files in {label} for {stem}: {locs}"
                )
            resolved[stem] = locs[0]
        if not resolved:
            raise ValueError(f"No {self.tag} files found for {label}")
        return resolved

    def available_crops(self, split, official_name):
        crops_map = self.train_crops if split == "train" else self.test_crops
        stem = canonical_xd_stem(official_name)
        cdict = crops_map.get(stem)
        return sorted(cdict.keys()) if cdict else [0]

    def max_crops(self, split):
        crops_map = self.train_crops if split == "train" else self.test_crops
        return max((len(v) for v in crops_map.values()), default=1)

    def load_aligned(self, split, official_name, expected_steps, stats=None, crop_idx=0):
        """Load, verify, and step-align one video's [expected_steps, dim] feature array."""
        index = self.train_index if split == "train" else self.test_index
        crops_map = self.train_crops if split == "train" else self.test_crops
        stem = canonical_xd_stem(official_name)
        if stem not in index:
            raise FileNotFoundError(f"Missing {self.tag} {split} feature for {official_name}")
        cdict = crops_map.get(stem, {})
        if crop_idx in cdict:
            loc = cdict[crop_idx]
            used_crop = crop_idx
        elif cdict:
            avail = sorted(cdict.keys())
            used_crop = avail[crop_idx % len(avail)]
            loc = cdict[used_crop]
        else:
            loc = index[stem]
            used_crop = 0
        raw = self._read_raw(loc)
        self.checked[f"{split}:{stem}:{used_crop}"] = hashlib.sha256(raw).hexdigest()
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        aligned, diff = align_feature_to_clip(arr, expected_steps, self.dim, f"{split}:{stem}")
        if stats is not None:
            stats["checked"] += 1
            if diff == 0:
                stats["exact_matches"] += 1
            else:
                stats["step_mismatches"] += 1
                stats["max_abs_diff"] = max(stats["max_abs_diff"], abs(diff))
                if len(stats["examples"]) < 20:
                    stats["examples"].append({
                        "file": PurePosixPath(str(official_name).replace("\\", "/")).name,
                        f"{self.tag}_steps": int(arr.shape[0]),
                        "clip_steps": int(expected_steps),
                    })
        return aligned

    def close(self):
        for zf in self._archives.values():
            zf.close()
        self._archives.clear()


class I3DStore(_ModalityStore):
    """Discover and align 1024-dim XD-Violence I3D RGB features (1-crop or multi-crop)."""

    def __init__(self, root):
        super().__init__(root, I3D_DIM, "RGB", "RGBTest", "__0.npy", "i3d", allow_multicrop=True)


class AudioStore(_ModalityStore):
    """Discover and align 128-dim XD-Violence VGGish audio features."""

    def __init__(self, root):
        super().__init__(root, AUDIO_DIM, "train", "test", "__vggish.npy", "audio")


class MultiCropCLIPPack:
    """Discover XD 10-crop CLIP features (Kaggle-safe or original) with v5 1-crop fallback."""

    def __init__(self, root, expected_manifest, train_rows):
        import json

        self.root = Path(root)
        self.archive = None
        self.directory = self.root
        self.checked = set()
        self.features = {}
        self.multicrop_paths = defaultdict(dict)
        self.num_crops = 1

        expected_names = {
            PurePosixPath(str(r["path"]).replace("\\", "/")).name.casefold(): r for r in train_rows
        }
        aliases = {}
        for orig in expected_names:
            aliases[kaggle_safe_name(orig).casefold()] = orig
        found_multi = {}
        dir_dim_ok = {}
        for npy_path in sorted(self.root.rglob("*.npy")):
            nm = npy_path.name.casefold()
            orig_key = nm if nm in expected_names else aliases.get(nm)
            if orig_key is not None and orig_key not in found_multi:
                parent = npy_path.parent
                if parent not in dir_dim_ok:
                    dir_dim_ok[parent] = _is_npy_with_dim(npy_path, CLIP_DIM)
                if dir_dim_ok[parent]:
                    found_multi[orig_key] = npy_path

        if len(found_multi) >= len(expected_names):
            for orig_key, npy_path in found_multi.items():
                stem = canonical_xd_stem(orig_key)
                cidx = crop_index_from_name(orig_key)
                self.multicrop_paths[stem][cidx] = npy_path
                if cidx == 0:
                    row = expected_names[orig_key]
                    arr = np.load(npy_path, mmap_mode="r", allow_pickle=False)
                    self.features[stem] = {
                        "path": str(npy_path),
                        "original": PurePosixPath(str(row["path"]).replace("\\", "/")).name,
                        "steps": int(arr.shape[0]),
                    }
            self.num_crops = max((len(v) for v in self.multicrop_paths.values()), default=1)
            return

        name = "vadclip_xd_train_v5"
        cands = sorted(self.root.rglob(f"{name}_manifest.json")) or sorted(
            self.root.rglob(f"{name}.zip")
        )
        if len(cands) != 1:
            raise ValueError(f"Expected 10-crop XD CLIP or one {name} under {self.root}.")
        loc = cands[0]
        self.archive = ZipFile(loc) if loc.suffix == ".zip" else None
        self.directory = loc.parent
        payload = self.archive.read(f"{name}_manifest.json") if self.archive else loc.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected_manifest:
            raise ValueError("XD train manifest SHA-256 mismatch.")
        content = json.loads(payload)
        if content["dataset"] != "xd" or len(content["features"]) != 3954:
            raise ValueError("Invalid XD train manifest schema.")
        for item in content["features"]:
            stem = canonical_xd_stem(item["original"])
            self.features[stem] = item
            if self.archive is None:
                self.multicrop_paths[stem][0] = self.directory / item["path"]

    def array(self, item, crop_idx=0):
        stem = canonical_xd_stem(item["original"])
        cdict = self.multicrop_paths.get(stem, {})
        if crop_idx in cdict and self.archive is None:
            arr = np.load(cdict[crop_idx], mmap_mode="r", allow_pickle=False)
            if arr.ndim != 2 or arr.shape[1] != CLIP_DIM or not np.isfinite(arr).all():
                raise ValueError(f"Invalid CLIP crop {crop_idx} for {stem}")
            return np.asarray(arr, dtype=np.float16)
        path = item["path"]
        raw = self.archive.read(path) if self.archive else (self.directory / path).read_bytes()
        if path not in self.checked and "sha256" in item:
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError(f"Train CLIP SHA-256 mismatch: {path}")
            self.checked.add(path)
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        if arr.shape != (item["steps"], CLIP_DIM) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid train CLIP shape/values: {path}")
        return arr

    def close(self):
        if self.archive is not None:
            self.archive.close()


def discover_test_clip_crops(test_rows, root):
    """Discover extra test CLIP crops (__0..__9.npy, 512-dim); returns {stem: {cidx: Path}}."""
    root = Path(root)
    expected_stems = {canonical_xd_stem(r["official_path"]) for r in test_rows}
    found = defaultdict(dict)
    dir_dim_ok = {}
    for npy_path in sorted(root.rglob("*.npy")):
        if not _CROP_SUFFIX_RE.search(canonical_xd_name(npy_path.name)):
            continue
        stem = canonical_xd_stem(npy_path.name)
        if stem in expected_stems:
            parent = npy_path.parent
            if parent not in dir_dim_ok:
                dir_dim_ok[parent] = _is_npy_with_dim(npy_path, CLIP_DIM)
            if dir_dim_ok[parent]:
                cidx = crop_index_from_name(npy_path.name)
                found[stem].setdefault(cidx, npy_path)
    return found
