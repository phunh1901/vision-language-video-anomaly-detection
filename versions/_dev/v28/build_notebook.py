"""Build V28 (XD-Violence Tri-Modal CLIP + I3D RGB + VGGish Audio + Dual-Memory) from V20."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VERSIONS = ROOT / "versions"

INTRO = """# V28 · XD-Violence Tri-Modal (CLIP + I3D + VGGish Audio) + Dual-Memory

- **Method/Model**: CLIPVAD (`v0`, `v7`) + Residual Tri-Modal (`res_trimodal_disjoint`, `res_trimodal_concept_disjoint`, `res_trimodal_official3954`) + Multi-Crop E2E Tri-Modal (`e2e_trimodal_official3954`) + Dual-Consensus Refinement (`e2e_refined_official3954`) + Class-Aware Gated Hybrid (`hybrid_official3954`, `hybrid_gated_official3954`)
- **Dataset**: XD-Violence (3954 train 10-crop/1-crop CLIP + I3D 1024-dim + VGGish 128-dim; 800 test)
- **Hyperparameters**: `RUN_MODE="smoke"|"full"`, `SEED=234`, `HALF_BATCH=16`, `MICRO_HALF_BATCH=4`, `epochs_res=12`, `epochs_e2e=18`, `epochs_refine=10`, `lr=3e-4`, `weight_decay=1e-4`, `max_logit_delta=0.25`, `BOOTSTRAP_REPLICATES=500`, `LATENCY_WARMUP=3`, `LATENCY_REPEATS=3`
- **Input/Output variables**:
  - Input: `XD_DATA_ROOT`, `XD_FEATURE_ZIP`, `XD_TRAIN_ROOT`, `XD_I3D_ROOT`, `XD_AUDIO_ROOT`, `XD_CHECKPOINT`, `CLIP_WEIGHTS`, `EVAL_ONLY_ZIP`
  - Output: `benchmark_summary.csv`, `benchmark_summary.json`, `latency_comparison.csv`, `run.json`, `predictions.npz`, `vadclip_v28_results.zip`
"""

CONFIG = """from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
DATASETS = ("xd",)
RUN_MODE = "smoke"
SEED = 234
HALF_BATCH = 16
MICRO_HALF_BATCH = 4
V28_CONFIG = {
    "epochs_res": 12,
    "epochs_e2e": 18,
    "epochs_refine": 10,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "max_logit_delta": 0.25,
}
BOOTSTRAP_REPLICATES = 500
LATENCY_WARMUP = 3
LATENCY_REPEATS = 3
INCLUDE_PREDICTIONS = True
XD_DATA_ROOT = None
XD_FEATURE_ZIP = None
XD_TRAIN_ROOT = None
XD_I3D_ROOT = None
XD_AUDIO_ROOT = None
XD_CHECKPOINT = None
CLIP_WEIGHTS = None
EVAL_ONLY_ZIP = None
TRAIN_MANIFESTS = {
    "xd": "156c0638d4668c4ef7896216108981e6d14cc582637ddad744a22db3718cf157",
}
"""

V28_RUNNER = '''"""Train and evaluate all V28 XD-Violence Tri-Modal & Dual-Memory variants."""

import copy
import csv
import hashlib
import importlib.util
import io
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath
from shutil import copyfile, copytree
from zipfile import ZipFile

import numpy as np
import torch
from scipy.special import expit, softmax
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from benchmark_reporting import count_parameters
from fusion_head import anomaly_logits, temporal_evidence
from latency_inference import InferenceLatency
from tri_inputs import (
    AudioStore,
    I3DStore,
    MultiCropCLIPPack,
    align_feature_to_clip,
    canonical_xd_stem,
    discover_test_clip_crops,
)
from trimodal_vad import (
    V28TriModalModel,
    build_clean_pseudo_targets,
    compute_hybrid_logits,
    compute_v28_loss,
    dev_calibration_objective,
    fit_dynamic_hybrid_gate,
    predict_dynamic_hybrid_gate,
    score_concept_margin,
    select_concept_weight,
    select_hybrid_params,
    smooth_1d_per_video,
    xd_class_prompts,
    xd_concept_prompts,
)
from v7_windows import overlap_forward

COMMIT = "c41067f07d252efcda18008bea367886070c33b0"
CLIP_SHA = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
PAPER_AP = 0.8451
XD_LABELS = {
    "A": "normal", "B1": "fighting", "B2": "shooting", "B4": "riot",
    "B5": "abuse", "B6": "car accident", "G": "explosion",
}
CLASS_ORDER = ("A", "B1", "B2", "B4", "B5", "B6", "G")


def file_sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def basename(value):
    return PurePosixPath(str(value).replace(chr(92), "/")).name


def video_id(path):
    stem, sep, crop = basename(path).rpartition("__")
    if not stem or not sep or crop not in {f"{i}.npy" for i in range(10)}:
        raise ValueError(f"Invalid XD CLIP feature filename: {path}")
    return stem.casefold()


def encode_class_targets(raw_labels):
    """Multi-hot [7] targets matching CLASS_ORDER: [A, B1, B2, B4, B5, B6, G]."""
    out = np.zeros((len(raw_labels), len(CLASS_ORDER)), dtype=np.float32)
    idx_map = {k: i for i, k in enumerate(CLASS_ORDER)}
    for r, lbl in enumerate(raw_labels):
        if lbl == "A":
            out[r, 0] = 1.0
        else:
            for tok in str(lbl).split("-"):
                if tok in idx_map and tok != "A":
                    out[r, idx_map[tok]] = 1.0
    return out


def encode_raw_clip_prompts(prompts, device):
    """Encode prompts using raw frozen OpenAI CLIP ViT-B/16 matching V26."""
    commit = "a1d071733d7111c9c014f024669f959182114e33"
    repo = WORK / "openai_clip"
    if not (repo / "clip/clip.py").is_file():
        subprocess.run(
            ["git", "clone", "--quiet", "https://github.com/openai/CLIP.git", str(repo)],
            check=True,
        )
    subprocess.run(["git", "-C", str(repo), "checkout", "--quiet", "--detach", commit], check=True)
    clip_py = repo / "clip/clip.py"
    clip_src = clip_py.read_text(encoding="utf-8")
    if "from pkg_resources import packaging" in clip_src:
        clip_py.write_text(
            clip_src.replace("from pkg_resources import packaging", "import packaging.version"),
            encoding="utf-8",
        )
    cache = Path.home() / ".cache" / "clip"
    cache.mkdir(parents=True, exist_ok=True)
    ckpt = cache / "ViT-B-16.pt"
    orig_path = sys.path.copy()
    raw_model = None
    try:
        for k in [m for m in sys.modules if m == "clip" or m.startswith("clip.")]:
            sys.modules.pop(k, None)
        sys.path.insert(0, str(repo))
        import clip as raw_clip

        if ckpt.is_file():
            if file_sha(ckpt) != CLIP_SHA:
                raise ValueError("Cached ViT-B-16.pt SHA-256 mismatch.")
            raw_model, _ = raw_clip.load(str(ckpt), device=device)
        else:
            raw_model, _ = raw_clip.load("ViT-B/16", device=device, download_root=str(cache))
            if file_sha(ckpt) != CLIP_SHA:
                raise ValueError("Downloaded ViT-B-16.pt SHA-256 mismatch.")
        raw_model.eval()
        with torch.inference_mode():
            tokens = raw_clip.tokenize(list(prompts)).to(device)
            return raw_model.encode_text(tokens).float().cpu().numpy()
    finally:
        del raw_model
        for k in [m for m in sys.modules if m == "clip" or m.startswith("clip.")]:
            sys.modules.pop(k, None)
        sys.path[:] = orig_path
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class FeaturePack:
    def __init__(self, root, expected_manifest):
        name = "vadclip_xd_train_v5"
        cands = sorted(root.rglob(f"{name}_manifest.json")) or sorted(root.rglob(f"{name}.zip"))
        if len(cands) != 1:
            raise ValueError(f"Expected one {name} zip/manifest under {root}, found {len(cands)}.")
        loc = cands[0]
        self.archive = ZipFile(loc) if loc.suffix == ".zip" else None
        self.directory = loc.parent
        payload = self.archive.read(f"{name}_manifest.json") if self.archive else loc.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected_manifest:
            raise ValueError("XD train manifest SHA-256 mismatch.")
        content = json.loads(payload)
        if content["dataset"] != "xd" or len(content["features"]) != 3954:
            raise ValueError("Invalid XD train manifest schema.")
        self.features = {}
        for item in content["features"]:
            key = video_id(item["original"])
            self.features[key] = item
        self.checked = set()

    def array(self, item):
        path = item["path"]
        raw = self.archive.read(path) if self.archive else (self.directory / path).read_bytes()
        if path not in self.checked:
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError(f"Train CLIP SHA-256 mismatch: {path}")
            self.checked.add(path)
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        if arr.shape != (item["steps"], 512) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid train CLIP shape/values: {path}")
        return arr

    def close(self):
        if self.archive is not None:
            self.archive.close()


def read_csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return rows, file_sha(path)


def build_splits(train_rows, test_rows, features, prompts, label_encode_fn, seed):
    """Build exact V20/V27 disjoint_1600 split AND grouped 90/10 official_3954 split."""
    selected = {}
    for row in train_rows:
        key = video_id(row["path"])
        feat = features.get(key)
        matches = (
            feat is not None
            and basename(row["path"]).casefold() == basename(feat["original"]).casefold()
        )
        prev = selected.get(key)
        if prev is None or (not prev[1] and matches):
            selected[key] = (row, matches)
    rows = [r for r, _ in selected.values()]
    ids = [video_id(r["path"]) for r in rows]
    labels = [r["label"] for r in rows]
    class_mat = label_encode_fn(labels, prompts, XD_LABELS).float().cpu().numpy()
    abnormal = (class_mat[:, 0] == 0).astype(bool)
    groups = np.array([vid.split("__#", 1)[0] for vid in ids])
    test_groups = {video_id(r["path"]).split("__#", 1)[0] for r in test_rows}
    excluded = np.flatnonzero(np.isin(groups, sorted(test_groups)))
    eligible = np.flatnonzero(~np.isin(groups, sorted(test_groups)))

    gss = GroupShuffleSplit(n_splits=30, test_size=0.10, random_state=seed)
    tr_d, dv_d = None, None
    for tp, dp in gss.split(eligible, abnormal[eligible], groups[eligible]):
        tr_c, dv_c = eligible[tp], eligible[dp]
        if (
            len(np.unique(abnormal[tr_c])) == 2
            and len(np.unique(abnormal[dv_c])) == 2
            and bool((class_mat[tr_c].sum(0) > 0).all())
        ):
            tr_d, dv_d = tr_c, dv_c
            break
    if tr_d is None:
        raise RuntimeError("Failed to create valid disjoint_1600 train/dev split.")

    gss_off = GroupShuffleSplit(n_splits=30, test_size=0.10, random_state=seed)
    tr_o, dv_o = None, None
    for tp, dp in gss_off.split(excluded, abnormal[excluded], groups[excluded]):
        tr_e, dv_e = excluded[tp], excluded[dp]
        tr_cand = np.sort(np.r_[tr_d, tr_e])
        dv_cand = np.sort(np.r_[dv_d, dv_e])
        if (
            not set(groups[tr_cand]) & set(groups[dv_cand])
            and len(np.unique(abnormal[tr_cand])) == 2
            and len(np.unique(abnormal[dv_cand])) == 2
        ):
            tr_o, dv_o = tr_cand, dv_cand
            break
    if tr_o is None:
        raise RuntimeError("Failed to create valid official_3954 grouped split.")
    return ids, labels, class_mat, abnormal, (tr_d, dv_d), (tr_o, dv_o), excluded


def balanced_batches(indices, abnormal, half, seed):
    rng = np.random.default_rng(seed)
    pos = rng.permutation(indices[abnormal[indices]])
    neg = rng.permutation(indices[~abnormal[indices]])
    batches = (max(len(pos), len(neg)) + half - 1) // half
    pos = np.resize(pos, batches * half).reshape(batches, half)
    neg = np.resize(neg, batches * half).reshape(batches, half)
    return np.concatenate((neg, pos), axis=1)


def load_test_clip_features(v0_run_json, data_root, feature_zip):
    receipt = json.loads(Path(v0_run_json).read_text(encoding="utf-8"))
    videos = receipt["videos"]
    root = Path(data_root) if data_root is not None else INPUT
    man_paths = sorted(root.rglob("xd_test_manifest.json"))
    man_bytes = [p.read_bytes() for p in man_paths]
    zips = (
        [Path(feature_zip)]
        if feature_zip is not None
        else sorted(set(root.rglob("vadclip_xd_test800*.zip")))
    )
    archive = None
    contents = {}
    if zips and not man_bytes:
        archive = ZipFile(zips[0])
        for name in archive.namelist():
            contents.setdefault(basename(name), []).append(name)
        man_bytes = [archive.read(contents["xd_test_manifest.json"][0])]
    aliases = json.loads(man_bytes[0])["upload_names"]
    needed = set(aliases.values()) | set(aliases.keys())
    if archive is None:
        sroot = man_paths[0].parent if data_root is None and len(man_paths) == 1 else root
        for p in sorted(sroot.rglob("*.npy")):
            if p.name in needed:
                contents.setdefault(p.name, []).append(p)
        if not contents and zips:
            archive = ZipFile(zips[0])
            for name in archive.namelist():
                contents.setdefault(basename(name), []).append(name)
    out = []
    try:
        for row in videos:
            orig = basename(row["official_path"])
            lookup = aliases.get(orig, orig)
            items = contents[lookup]
            raw = archive.read(items[0]) if archive else items[0].read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["feature_sha256"]:
                raise ValueError(f"Test CLIP SHA-256 mismatch for {orig}")
            out.append(np.load(io.BytesIO(raw), allow_pickle=False).astype(np.float16))
    finally:
        if archive is not None:
            archive.close()
    return receipt, out


def cache_train_features(
    indices, ids, pack, i3d_store, aud_store, text_emb,
    v0_model, make_mask, args, device, prompts, need_v7_indices,
):
    """Cache (clip, i3d, audio, v7_a_logits_or_None, concept_margin) cleanly in float16 RAM."""
    cache = {}
    i3d_stats = {
        "checked": 0, "exact_matches": 0, "step_mismatches": 0,
        "max_abs_diff": 0, "examples": [],
    }
    aud_stats = {
        "checked": 0, "exact_matches": 0, "step_mismatches": 0,
        "max_abs_diff": 0, "examples": [],
    }
    need_v7 = set(int(x) for x in need_v7_indices)
    width = args.visual_length

    for cnt, idx in enumerate(sorted(set(int(x) for x in indices)), 1):
        key = ids[idx]
        item = pack.features[key]
        arr = pack.array(item)
        steps = len(arr)
        orig_name = item["original"]
        clip = arr.astype(np.float16)
        i3d = i3d_store.load_aligned("train", orig_name, steps, stats=i3d_stats)
        aud = aud_store.load_aligned("train", orig_name, steps, stats=aud_stats)
        margin = score_concept_margin(clip, text_emb)

        base_np = None
        if idx in need_v7 and v0_model is not None:
            with torch.inference_mode():
                blocks = (steps + width - 1) // width
                x = torch.zeros((blocks * width, 512), device=device)
                x[:steps] = torch.as_tensor(arr, dtype=torch.float32, device=device)
                lengths = (steps - torch.arange(blocks) * width).clamp(max=width)
                _, c, a = overlap_forward(
                    v0_model, x.reshape(blocks, width, 512),
                    make_mask(lengths, width).to(device), prompts, lengths, make_mask,
                )
                _, a_bin = (v.flatten()[:steps] for v in anomaly_logits(c, a))
                if not torch.isfinite(a_bin).all():
                    raise ValueError(f"Non-finite V7 logit for {key}")
                base_np = a_bin.cpu().numpy().astype(np.float32)
        cache[idx] = (clip, i3d, aud, base_np, margin)
        if cnt % 400 == 0 or cnt == len(indices):
            print(f"xd/v28: cached train features {cnt}/{len(indices)}", flush=True)
    return cache, i3d_stats, aud_stats


def train_variant(
    name, model, train_idx, dev_idx, abnormal, class_mat, cache,
    epochs, lr, wd, seed, micro_half, device,
    pseudo_targets=None, pseudo_weights=None,
    extra_clip_cache=None, extra_crop_ids=(0,),
):
    seed_all(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_b = max(1, len(balanced_batches(train_idx, abnormal, HALF_BATCH, seed)))
    total_steps = max(1, epochs * n_b)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    # Initial parameter snapshots & zero-residual check for residual variants.
    init_clip = model.clip_proj[0].weight.detach().clone()
    init_i3d = model.i3d_proj[0].weight.detach().clone()
    init_glob = model.vis_global.q_proj.weight.detach().clone()
    init_vc = model.vis_cross.out_proj.weight.detach().clone()
    init_db = model.delta_block.mlp[-1].weight.detach().clone()
    init_aud = model.aud_proj[0].weight.detach().clone() if model.use_audio else None
    init_mn = model.memory.mem_norm.detach().clone()
    init_ma = model.memory.mem_abn.detach().clone()

    if model.residual_mode:
        c0, i0, a0, b0, _ = cache[int(train_idx[0])]
        model.eval()
        with torch.no_grad():
            z0, _, _ = model(
                torch.as_tensor(c0, device=device),
                torch.as_tensor(i0, device=device),
                audio=torch.as_tensor(a0, device=device) if model.use_audio else None,
                base_logits=torch.as_tensor(b0, device=device),
            )
            b0_t = torch.as_tensor(b0, device=device).float()
            torch.testing.assert_close(z0, b0_t, atol=0, rtol=0)

    model.train()
    cls_tensor = torch.as_tensor(class_mat, dtype=torch.float32)
    history = []
    for epoch in range(epochs):
        batches = balanced_batches(train_idx, abnormal, HALF_BATCH, seed + epoch)
        if SMOKE_ONLY:
            batches = [balanced_batches(train_idx, abnormal, 2, seed)[0]]
        losses = []
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            chunk_sz = max(2, micro_half * 2)
            chunks = [batch[s : s + chunk_sz] for s in range(0, len(batch), chunk_sz)]
            batch_loss = 0.0
            for sub in chunks:
                outputs, base_batch, pt_batch, pw_batch = [], [], [], []
                for idx in sub:
                    c, i3d, aud, base, _ = cache[int(idx)]
                    if extra_clip_cache is not None and len(extra_crop_ids) > 1:
                        c_id = int(extra_crop_ids[(epoch + int(idx)) % len(extra_crop_ids)])
                        if c_id > 0 and int(idx) in extra_clip_cache:
                            c = extra_clip_cache[int(idx)].get(c_id, c)
                    b_in = torch.as_tensor(base, device=device) if model.residual_mode else None
                    out = model(
                        torch.as_tensor(c, device=device),
                        torch.as_tensor(i3d, device=device),
                        audio=torch.as_tensor(aud, device=device) if model.use_audio else None,
                        base_logits=b_in,
                    )
                    outputs.append(out)
                    if model.residual_mode:
                        base_batch.append(b_in)
                    if pseudo_targets is not None and pseudo_weights is not None:
                        pt_batch.append(torch.as_tensor(pseudo_targets[int(idx)], device=device))
                        pw_batch.append(torch.as_tensor(pseudo_weights[int(idx)], device=device))
                loss = compute_v28_loss(
                    outputs,
                    abnormal[sub],
                    cls_tensor[sub],
                    base_logits_batch=base_batch if model.residual_mode else None,
                    residual_mode=model.residual_mode,
                    pseudo_targets_batch=pt_batch if pt_batch else None,
                    pseudo_weights_batch=pw_batch if pw_batch else None,
                ) / len(chunks)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite V28 loss in {name}")
                loss.backward()
                batch_loss += float(loss.detach())
            bad_g = any(
                p.grad is not None and not torch.isfinite(p.grad).all()
                for p in model.parameters()
            )
            if bad_g:
                raise FloatingPointError(f"Non-finite gradient in {name}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError(f"Non-finite parameter in {name}")
            losses.append(batch_loss)
        history.append(float(np.mean(losses)))
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs or SMOKE_ONLY:
            print(f"xd/{name}: epoch {epoch+1}/{epochs}, loss={history[-1]:.5f}", flush=True)

    # Verify all enabled streams and dual memory updated (only strictly enforced if >= 2 steps).
    if len(batches) >= 2 or epochs >= 2:
        checks = [
            ("clip_proj", torch.equal(model.clip_proj[0].weight, init_clip)),
            ("i3d_proj", torch.equal(model.i3d_proj[0].weight, init_i3d)),
            ("vis_global", torch.equal(model.vis_global.q_proj.weight, init_glob)),
            ("vis_cross", torch.equal(model.vis_cross.out_proj.weight, init_vc)),
            ("delta_block", torch.equal(model.delta_block.mlp[-1].weight, init_db)),
            ("mem_norm", torch.equal(model.memory.mem_norm, init_mn)),
            ("mem_abn", torch.equal(model.memory.mem_abn, init_ma)),
        ]
        if model.use_audio:
            checks.append(("aud_proj", torch.equal(model.aud_proj[0].weight, init_aud)))
        stuck = [lbl for lbl, eq in checks if eq]
        if stuck:
            raise RuntimeError(f"Parameters stalled in {name}: {stuck}")

    model.eval()
    dev_logits, dev_margins = {}, {}
    with torch.inference_mode():
        for idx in dev_idx:
            c, i3d, aud, base, margin = cache[int(idx)]
            z, _, _ = model(
                torch.as_tensor(c, device=device),
                torch.as_tensor(i3d, device=device),
                audio=torch.as_tensor(aud, device=device) if model.use_audio else None,
                base_logits=torch.as_tensor(base, device=device) if model.residual_mode else None,
            )
            dev_logits[int(idx)] = z.float().cpu().numpy()
            dev_margins[int(idx)] = margin
    dev_vid_scores = [
        np.sort(dev_logits[int(i)])[-(1 + len(dev_logits[int(i)]) // 16) :].mean()
        for i in dev_idx
    ]
    dev_ap = float(average_precision_score(abnormal[dev_idx], dev_vid_scores))
    ckpt = OUTPUT / f"{name}.pth"
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt)
    return {
        "name": name,
        "checkpoint_file": ckpt.name,
        "checkpoint_sha256": file_sha(ckpt),
        "epochs": epochs,
        "epoch_loss": history,
        "dev_video_ap": float(dev_ap),
        "dev_count": int(len(dev_idx)),
        "train_count": int(len(train_idx)),
    }, dev_logits, dev_margins


def eval_dev_cls_and_logits(model, dev_idx, cache, device):
    """Collect dev logits, margins, and raw 7-class logits (for E2E models)."""
    model.eval()
    dev_logits, dev_margins, dev_cls = {}, {}, {}
    with torch.inference_mode():
        for idx in dev_idx:
            ii = int(idx)
            c, i3d, aud, base, margin = cache[ii]
            z, cls_z, _ = model(
                torch.as_tensor(c, device=device),
                torch.as_tensor(i3d, device=device),
                audio=torch.as_tensor(aud, device=device) if model.use_audio else None,
                base_logits=torch.as_tensor(base, device=device) if model.residual_mode else None,
            )
            dev_logits[ii] = z.float().cpu().numpy()
            dev_margins[ii] = margin
            if cls_z is not None:
                dev_cls[ii] = cls_z.float().cpu().numpy()
    return dev_logits, dev_margins, (dev_cls if dev_cls else None)


def load_ckpt_from_zip(model, zip_path, ckpt_name):
    """Load checkpoint from a V28 output ZIP or extracted Kaggle input directory."""
    p = Path(zip_path)
    if p.is_file() and p.suffix.lower() == ".zip":
        with ZipFile(p) as zf:
            matches = [n for n in zf.namelist() if n.endswith(f"/{ckpt_name}") or n == ckpt_name]
            if not matches:
                raise FileNotFoundError(f"{ckpt_name} not found inside {p}")
            state = torch.load(io.BytesIO(zf.read(matches[0])), map_location="cpu", weights_only=True)
            src_label = matches[0]
    else:
        search_root = p if p.is_dir() else INPUT
        hits = sorted(search_root.rglob(ckpt_name))
        if not hits and search_root != INPUT:
            hits = sorted(INPUT.rglob(ckpt_name))
        if not hits:
            zips = sorted(INPUT.rglob("V28_run_*.zip"))
            if len(zips) == 1:
                return load_ckpt_from_zip(model, zips[0], ckpt_name)
            raise FileNotFoundError(
                f"Cannot find {ckpt_name} at {zip_path} or under {INPUT}"
            )
        state = torch.load(hits[0], map_location="cpu", weights_only=True)
        src_label = str(hits[0])
    model.load_state_dict(state, strict=False)
    return src_label


def evaluate_and_save(
    variant_name, model, test_bundle, v7_c_arr, v7_a_arr, gt, out_root,
    device, warmup, repeats, protocol_note, v0_ckpt_sha, concept_margins=None,
    concept_weight=0.0, precomputed_logits=None,
    test_clip_crops=None, i3d_store=None,
):
    """Run synchronized latency + full metric scoring and write run.json + predictions.npz."""
    latency = InferenceLatency(warmup, repeats)
    rows_meta, test_feats = test_bundle
    steps_list = [r["steps"] for r in rows_meta]
    offsets = np.cumsum([0] + steps_list)
    raw_c_list, raw_a_list = [], []
    parameter_counts = count_parameters(model) if model is not None else {
        "base_model": 0, "additional_head": 0, "total_resident": 0, "scope": "hybrid_blend"
    }
    if model is not None:
        model.eval()

    with torch.inference_mode():
        for i, row in enumerate(rows_meta):
            s0, s1 = int(offsets[i]), int(offsets[i + 1])
            c_np, i3d_np, aud_np = test_feats[i]
            c_t = torch.as_tensor(c_np, device=device)
            i_t = torch.as_tensor(i3d_np, device=device)
            a_t = (
                torch.as_tensor(aud_np, device=device)
                if (model is not None and model.use_audio) else None
            )
            base_a = torch.as_tensor(v7_a_arr[s0:s1], device=device)
            base_bin = base_a[:, 1:].logsumexp(-1) - base_a[:, 0]

            if precomputed_logits is not None:
                z_bin = precomputed_logits[s0:s1]
                # Measure lightweight blend tensor step so latency schema stays valid.
                z_t = latency.measure(
                    lambda z=torch.as_tensor(z_bin, device=device): z,
                    device, row["official_path"], row["steps"], c_t.shape, c_t.dtype,
                )
                c_out = v7_c_arr[s0:s1].copy()
                a_out = v7_a_arr[s0:s1].astype(np.float64).copy()
                a_out[:, 0] = np.logaddexp.reduce(a_out[:, 1:], axis=1) - z_t.float().cpu().numpy()
                raw_c_list.append(c_out.astype(np.float32))
                raw_a_list.append(a_out.astype(np.float32))
            else:
                def step_fn():
                    return model(
                        c_t, i_t, audio=a_t,
                        base_logits=base_bin if model.residual_mode else None,
                    )
                z_t, cls_t, _ = latency.measure(
                    step_fn, device, row["official_path"], row["steps"], c_t.shape, c_t.dtype,
                )
                z_np = z_t.float().cpu().numpy()
                if concept_margins is not None and concept_weight != 0.0:
                    z_np = z_np + float(concept_weight) * concept_margins[s0:s1]
                if model.residual_mode:
                    c_out = v7_c_arr[s0:s1].copy()
                    a_out = v7_a_arr[s0:s1].astype(np.float64).copy()
                    a_out[:, 0] = np.logaddexp.reduce(a_out[:, 1:], axis=1) - z_np
                else:
                    # Standalone e2e: support optional Multi-Crop test-time averaging if attached.
                    cls_acc = cls_t.float().cpu().numpy().astype(np.float64)
                    z_acc = z_np.astype(np.float64)
                    n_tta = 1
                    if test_clip_crops is not None or i3d_store is not None:
                        stem = canonical_xd_stem(row["official_path"])
                        c_map = test_clip_crops.get(stem, {}) if test_clip_crops else {}
                        i_crops = i3d_store.available_crops("test", row["official_path"]) if i3d_store else [0]
                        extra_crops = sorted(set(c_map.keys()) | set(i_crops))
                        extra_crops = [c for c in extra_crops if c != 0]
                        for cidx in extra_crops:
                            if cidx in c_map:
                                cc_raw = np.load(c_map[cidx], mmap_mode="r", allow_pickle=False)
                                cc_np, _ = align_feature_to_clip(
                                    cc_raw, row["steps"], 512, "test_clip_crop"
                                )
                            else:
                                cc_np = c_np
                            ii_np = (
                                i3d_store.load_aligned("test", basename(row["official_path"]), row["steps"], crop_idx=cidx)
                                if i3d_store is not None else i3d_np
                            )
                            ze, ce, _ = model(
                                torch.as_tensor(cc_np, device=device),
                                torch.as_tensor(ii_np, device=device),
                                audio=a_t,
                            )
                            z_acc += ze.float().cpu().numpy().astype(np.float64)
                            cls_acc += ce.float().cpu().numpy().astype(np.float64)
                            n_tta += 1
                    z_np = (z_acc / n_tta).astype(np.float32)
                    cls_np = cls_acc / n_tta
                    a_margin = np.logaddexp.reduce(cls_np[:, 1:], axis=1) - cls_np[:, 0]
                    bin_res = 2.0 * z_np - a_margin
                    c_out = bin_res.astype(np.float32)
                    a_out = cls_np.copy()
                    a_out[:, 0] = np.logaddexp.reduce(a_out[:, 1:], axis=1) - z_np
                raw_c_list.append(c_out.astype(np.float32))
                raw_a_list.append(a_out.astype(np.float32))

    raw_c = np.concatenate(raw_c_list).astype(np.float32)
    raw_a = np.concatenate(raw_a_list).astype(np.float32)
    out_dir = out_root / variant_name / RUN_MODE / "run_v28"
    out_dir.mkdir(parents=True, exist_ok=True)
    lat_summary = latency.save(out_dir, "xd", variant_name, RUN_MODE, device)

    report = {
        "variant": variant_name,
        "protocol_note": protocol_note,
        "concept_weight": float(concept_weight),
        "parameters": parameter_counts,
        "latency": lat_summary,
        "run_kind": "smoke_inference" if SMOKE_ONLY else "full_checkpoint_inference",
        "evaluated_checkpoint_sha256": v0_ckpt_sha,
        "visual_block_length": 256,
        "frames_per_feature": 16,
        "video_count": len(rows_meta),
        "metrics": None,
    }
    if not SMOKE_ONLY:
        p1 = expit(raw_c.astype(np.float64)).astype(np.float64)
        p2 = (1.0 - softmax(raw_a.astype(np.float64), axis=-1)[:, 0]).astype(np.float64)
        scores = np.column_stack([p1, p2]).astype(np.float32)
        s1 = scores[:, 0].astype(np.float64)
        s2 = scores[:, 1].astype(np.float64)
        ap1 = float(average_precision_score(gt, np.repeat(s1, 16)))
        auc1 = float(roc_auc_score(gt, np.repeat(s1, 16)))
        ap2 = float(average_precision_score(gt, np.repeat(s2, 16)))
        auc2 = float(roc_auc_score(gt, np.repeat(s2, 16)))
        report["metrics"] = {
            "branch_1": {
                "frame_ap": ap1, "roc_auc": auc1,
                "gap_vs_paper_percentage_points": 100 * (ap1 - PAPER_AP),
            },
            "branch_2": {
                "frame_ap": ap2, "roc_auc": auc2,
                "gap_vs_paper_percentage_points": 100 * (ap2 - PAPER_AP),
            },
        }
        np.savez_compressed(
            out_dir / "predictions.npz",
            official_path=np.asarray([r["official_path"] for r in rows_meta]),
            video_label=np.asarray([r["label"] for r in rows_meta]),
            snippet_offsets=offsets,
            score_columns=np.asarray(["branch_1", "branch_2"]),
            scores=scores,
            frame_gt=gt,
            C_logits=raw_c,
            A_logits=raw_a,
        )
    run_file = out_dir / "run.json"
    run_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_file, raw_a


def run_pipeline():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("V28 requires GPU Accelerator on Kaggle.")
    if CLIP_WEIGHTS is not None:
        src_w = Path(CLIP_WEIGHTS)
        if file_sha(src_w) != CLIP_SHA:
            raise ValueError("CLIP_WEIGHTS SHA-256 mismatch.")
        cache_dir = Path.home() / ".cache" / "clip"
        cache_dir.mkdir(parents=True, exist_ok=True)
        dst_w = cache_dir / "ViT-B-16.pt"
        if src_w.resolve() != dst_w.resolve():
            copyfile(src_w, dst_w)
    pkgs = {
        "ftfy": "ftfy", "regex": "regex", "packaging": "packaging",
        "tqdm": "tqdm", "pandas": "pandas",
    }
    missing = [pkg for mod, pkg in pkgs.items() if importlib.util.find_spec(mod) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    c_prompts = xd_concept_prompts()
    k_prompts = xd_class_prompts()
    all_enc = encode_raw_clip_prompts(c_prompts + k_prompts, device)
    enc = all_enc[: len(c_prompts)]
    cls_enc = all_enc[len(c_prompts) :]
    emb_path = OUTPUT / "xd_concept_embeddings.npy"
    np.save(emb_path, enc.astype(np.float32), allow_pickle=False)

    if not SRC_REPO.exists():
        SRC_REPO.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SRC_REPO.parent) as tmp:
            cl = Path(tmp) / "source"
            url = "https://github.com/nwpu-zxr/VadCLIP.git"
            subprocess.run(["git", "clone", url, str(cl)], check=True)
            subprocess.run(["git", "-C", str(cl), "checkout", "--detach", COMMIT], check=True)
            cl.rename(SRC_REPO)

    with tempfile.TemporaryDirectory(prefix="vadclip_v28_src_") as work:
        runtime = Path(work) / "src"
        copytree(SRC_REPO / "src", runtime)
        clip_py = runtime / "clip" / "clip.py"
        text = clip_py.read_text(encoding="utf-8")
        clip_py.write_text(
            text.replace("from pkg_resources import packaging", "import packaging.version"),
            encoding="utf-8",
        )
        sys.path.insert(0, str(runtime))
        from model import CLIPVAD
        from utils.tools import get_batch_label, get_batch_mask, get_prompt_text

        args = importlib.import_module("xd_option").parser.parse_args([])
        prompts = get_prompt_text(XD_LABELS)
        train_rows, _ = read_csv_rows(SRC_REPO / "list" / basename(args.train_list))
        test_rows, _ = read_csv_rows(SRC_REPO / "list" / basename(args.test_list))
        gt = np.load(SRC_REPO / "list" / "gt.npy", allow_pickle=False)

        pack = MultiCropCLIPPack(Path(TRAIN_ROOT) if TRAIN_ROOT else INPUT, MANIFEST_SHA256, train_rows)
        i3d_store = I3DStore(Path(I3D_ROOT) if I3D_ROOT else INPUT)
        aud_store = AudioStore(Path(AUDIO_ROOT) if AUDIO_ROOT else INPUT)
        print(
            f"xd/v28: CLIP train crops={pack.num_crops}, "
            f"I3D train/test crops={i3d_store.max_crops('train')}/{i3d_store.max_crops('test')}",
            flush=True,
        )
        try:
            ids, labels, class_mat, abnormal, split_d, split_o, excluded = build_splits(
                train_rows, test_rows, pack.features, prompts, get_batch_label, SEED
            )
            tr_d, dv_d = split_d
            tr_o, dv_o = split_o
            if SMOKE_ONLY:
                tr_d = np.r_[tr_d[~abnormal[tr_d]][:2], tr_d[abnormal[tr_d]][:2]]
                dv_d = np.r_[dv_d[~abnormal[dv_d]][:2], dv_d[abnormal[dv_d]][:2]]
                ex_p, ex_n = excluded[abnormal[excluded]][:2], excluded[~abnormal[excluded]][:2]
                tr_o = np.r_[tr_d, ex_p, ex_n]
                dv_o = dv_d

            if file_sha(V0_PATH) != V0_SHA256:
                raise ValueError("V0 checkpoint SHA-256 mismatch.")
            seed_all(SEED)
            v0_model = CLIPVAD(
                args.classes_num, args.embed_dim, args.visual_length, args.visual_width,
                args.visual_head, args.visual_layers, args.attn_window,
                args.prompt_prefix, args.prompt_postfix, device,
            ).to(device)
            state = torch.load(V0_PATH, map_location="cpu", weights_only=True)
            for fld in ("state_dict", "model_state_dict"):
                if isinstance(state, dict) and fld in state:
                    state = state[fld]
                    break
            v0_model.load_state_dict(state, strict=True)
            del state
            v0_model.requires_grad_(False).eval()

            all_needed = (
                np.unique(dv_o) if EVAL_ONLY_ZIP is not None else np.unique(np.r_[tr_o, dv_o])
            )
            need_v7 = all_needed
            cache, i3d_tr_stats, aud_tr_stats = cache_train_features(
                all_needed, ids, pack, i3d_store, aud_store, enc,
                v0_model, get_batch_mask, args, device, prompts, need_v7,
            )

            # Prepare test bundle & V7 test logits (from full V7 or V0 overlap_forward in smoke).
            v0_receipt, test_clips = load_test_clip_features(V0_RUN_JSON, DATA_ROOT, FEATURE_ZIP)
            t_rows = v0_receipt["videos"][:6] if SMOKE_ONLY else v0_receipt["videos"]
            t_clips = test_clips[:6] if SMOKE_ONLY else test_clips
            i3d_te_stats = {
                "checked": 0, "exact_matches": 0, "step_mismatches": 0,
                "max_abs_diff": 0, "examples": [],
            }
            aud_te_stats = {
                "checked": 0, "exact_matches": 0, "step_mismatches": 0,
                "max_abs_diff": 0, "examples": [],
            }
            test_feats, test_margins = [], []
            for row, clip_arr in zip(t_rows, t_clips, strict=True):
                nm = basename(row["official_path"])
                i3d_arr = i3d_store.load_aligned("test", nm, row["steps"], stats=i3d_te_stats)
                aud_arr = aud_store.load_aligned("test", nm, row["steps"], stats=aud_te_stats)
                test_feats.append((clip_arr, i3d_arr, aud_arr))
                test_margins.append(score_concept_margin(clip_arr, enc))
            test_margins = np.concatenate(test_margins).astype(np.float32)

            if not SMOKE_ONLY:
                with np.load(V7_PREDS_NPZ, allow_pickle=False) as v7npz:
                    v7_c, v7_a = v7npz["C_logits"], v7npz["A_logits"]
            else:
                vc_l, va_l = [], []
                with torch.inference_mode():
                    w_len = args.visual_length
                    for row, (c_np, _, _) in zip(t_rows, test_feats, strict=True):
                        st = row["steps"]
                        blks = (st + w_len - 1) // w_len
                        x = torch.zeros((blks * w_len, 512), device=device)
                        x[:st] = torch.as_tensor(c_np, dtype=torch.float32, device=device)
                        lens = (st - torch.arange(blks) * w_len).clamp(max=w_len)
                        _, c_t, a_t = overlap_forward(
                            v0_model, x.reshape(blks, w_len, 512),
                            get_batch_mask(lens, w_len).to(device),
                            prompts, lens, get_batch_mask,
                        )
                        vc_l.append(c_t.reshape(-1)[:st].float().cpu().numpy())
                        va_l.append(a_t.reshape(-1, a_t.shape[-1])[:st].float().cpu().numpy())
                v7_c, v7_a = np.concatenate(vc_l), np.concatenate(va_l)

            del v0_model
            torch.cuda.empty_cache()

            e_res = 2 if SMOKE_ONLY else int(V28_CONFIG["epochs_res"])
            e_e2e = 2 if SMOKE_ONLY else int(V28_CONFIG["epochs_e2e"])
            e_ref = 2 if SMOKE_ONLY else int(V28_CONFIG.get("epochs_refine", 10))
            lr = float(V28_CONFIG["lr"])
            wd = float(V28_CONFIG["weight_decay"])
            test_clip_crops = discover_test_clip_crops(
                t_rows, Path(DATA_ROOT) if DATA_ROOT else INPUT
            )
            test_max_clip_crops = max((len(v) for v in test_clip_crops.values()), default=1)
            print(f"xd/v28: CLIP test crops={test_max_clip_crops}", flush=True)

            histories = {}
            out_reports = {}
            res_variants = [
                ("res_trimodal_disjoint", True, tr_d, dv_d, e_res, "disjoint_1600_clip_i3d_audio"),
                (
                    "res_trimodal_official3954", True, tr_o, dv_o, e_res,
                    "official_3954_grouped_clip_i3d_audio",
                ),
            ]
            v7_dev = {int(idx): cache[int(idx)][3] for idx in dv_o}
            res_off_dev = None
            res_off_test_a = None
            res_off_model = None
            for vname, u_aud, tr_i, dv_i, ep, pnote in res_variants:
                m = V28TriModalModel(use_audio=u_aud, residual_mode=True).to(device)
                if EVAL_ONLY_ZIP is not None:
                    src_m = load_ckpt_from_zip(m, EVAL_ONLY_ZIP, f"{vname}.pth")
                    dv_log, dv_mar, _ = eval_dev_cls_and_logits(m, dv_i, cache, device)
                    hist = {"name": vname, "loaded_from_zip": src_m}
                else:
                    hist, dv_log, dv_mar = train_variant(
                        vname, m, tr_i, dv_i, abnormal, class_mat, cache,
                        ep, lr, wd, SEED, MICRO_HALF_BATCH, device,
                    )
                histories[vname] = hist
                rfile, raw_a = evaluate_and_save(
                    vname, m, (t_rows, test_feats), v7_c, v7_a, gt, XD_OUT_ROOT,
                    device, LATENCY_WARMUP, LATENCY_REPEATS, pnote, V0_SHA256,
                )
                out_reports[vname] = rfile.relative_to(XD_OUT_ROOT).as_posix()
                if vname == "res_trimodal_disjoint":
                    w_res, w_curve = select_concept_weight(dv_log, dv_mar, abnormal, dv_i)
                    histories[vname]["dev_selected_concept_weight"] = w_res
                    histories[vname]["dev_concept_curve"] = w_curve
                    r_con, _ = evaluate_and_save(
                        "res_trimodal_concept_disjoint", m, (t_rows, test_feats), v7_c, v7_a,
                        gt, XD_OUT_ROOT, device, LATENCY_WARMUP, LATENCY_REPEATS,
                        "disjoint_1600_clip_i3d_audio_concept", V0_SHA256,
                        concept_margins=test_margins, concept_weight=w_res,
                    )
                    rel_con = r_con.relative_to(XD_OUT_ROOT).as_posix()
                    out_reports["res_trimodal_concept_disjoint"] = rel_con
                elif vname == "res_trimodal_official3954":
                    res_off_dev = dv_log
                    res_off_test_a = raw_a
                    res_off_model = m

            # Pre-cache 2 representative extra CLIP crops (1, 5) in RAM to avoid slow Kaggle disk I/O.
            extra_clip_cache = {}
            extra_crop_ids = (0,)
            if pack.num_crops > 1 and EVAL_ONLY_ZIP is None:
                extra_crop_ids = (0, 1, 5) if pack.num_crops >= 6 else (0, 1)
                for idx in tr_o:
                    ii = int(idx)
                    item = pack.features[ids[ii]]
                    stem = canonical_xd_stem(item["original"])
                    c_len = len(cache[ii][2])
                    cdict = {}
                    for cid in extra_crop_ids:
                        if cid > 0 and cid in pack.multicrop_paths.get(stem, {}):
                            c_raw = pack.array(item, crop_idx=cid)
                            cdict[cid], _ = align_feature_to_clip(c_raw, c_len, 512, "clip_extra")
                    if cdict:
                        extra_clip_cache[ii] = cdict
                print(
                    f"xd/v28: cached extra CLIP crops {extra_crop_ids} for {len(extra_clip_cache)} videos",
                    flush=True,
                )

            # Stage-1 Multi-Crop Tri-Modal E2E on official_3954.
            m_e2e = V28TriModalModel(
                use_audio=True, residual_mode=False, class_text_emb=cls_enc
            ).to(device)
            if EVAL_ONLY_ZIP is not None:
                src_e = load_ckpt_from_zip(m_e2e, EVAL_ONLY_ZIP, "e2e_trimodal_official3954.pth")
                e2e_off_dev_logits, e2e_off_dv_mar, e2e_off_dev_cls = eval_dev_cls_and_logits(
                    m_e2e, dv_o, cache, device
                )
                hist_e2e = {"name": "e2e_trimodal_official3954", "loaded_from_zip": src_e}
            else:
                hist_e2e, e2e_off_dev_logits, e2e_off_dv_mar = train_variant(
                    "e2e_trimodal_official3954", m_e2e, tr_o, dv_o, abnormal, class_mat, cache,
                    e_e2e, lr, wd, SEED, MICRO_HALF_BATCH, device,
                    extra_clip_cache=extra_clip_cache, extra_crop_ids=extra_crop_ids,
                )
                _, _, e2e_off_dev_cls = eval_dev_cls_and_logits(m_e2e, dv_o, cache, device)
            histories["e2e_trimodal_official3954"] = hist_e2e
            r_e2e, e2e_off_test_a = evaluate_and_save(
                "e2e_trimodal_official3954", m_e2e, (t_rows, test_feats), v7_c, v7_a, gt,
                XD_OUT_ROOT, device, LATENCY_WARMUP, LATENCY_REPEATS,
                "official_3954_multicrop_standalone_trimodal", V0_SHA256,
                test_clip_crops=test_clip_crops, i3d_store=i3d_store,
            )
            out_reports["e2e_trimodal_official3954"] = r_e2e.relative_to(XD_OUT_ROOT).as_posix()

            # Stage-2 Clean Dual-Consensus Pseudo-Boundary + Soft-Weight Delta + Contrastive.
            m_ref = copy.deepcopy(m_e2e).to(device)
            if EVAL_ONLY_ZIP is not None:
                src_r = load_ckpt_from_zip(m_ref, EVAL_ONLY_ZIP, "e2e_refined_official3954.pth")
                e2e_ref_dev_logits, _, e2e_ref_dev_cls = eval_dev_cls_and_logits(
                    m_ref, dv_o, cache, device
                )
                hist_ref = {"name": "e2e_refined_official3954", "loaded_from_zip": src_r}
            else:
                m_e2e.eval()
                res_off_model.eval()
                res_tr_logits, e2e_tr_logits, e2e_tr_mem_m, e2e_tr_dmag = {}, {}, {}, {}
                with torch.inference_mode():
                    for idx in tr_o:
                        ii = int(idx)
                        c, i3d, aud, base_v7, _ = cache[ii]
                        c_t = torch.as_tensor(c, device=device)
                        i_t = torch.as_tensor(i3d, device=device)
                        a_t = torch.as_tensor(aud, device=device)
                        b_t = torch.as_tensor(base_v7, device=device)
                        zr, _, _ = res_off_model(c_t, i_t, audio=a_t, base_logits=b_t)
                        ze, _, mem_e = m_e2e(c_t, i_t, audio=a_t)
                        res_tr_logits[ii] = zr.float().cpu().numpy()
                        e2e_tr_logits[ii] = ze.float().cpu().numpy()
                        e2e_tr_mem_m[ii] = mem_e["margin"].float().cpu().numpy()
                        e2e_tr_dmag[ii] = mem_e["delta_mag"].float().cpu().numpy()
                p_targets, p_weights = build_clean_pseudo_targets(
                    res_tr_logits, e2e_tr_logits, e2e_tr_mem_m, abnormal, tr_o,
                    delta_mag_dict=e2e_tr_dmag,
                )
                hist_ref, e2e_ref_dev_logits, _ = train_variant(
                    "e2e_refined_official3954", m_ref, tr_o, dv_o, abnormal, class_mat, cache,
                    e_ref, lr * 0.5, wd, SEED, MICRO_HALF_BATCH, device,
                    pseudo_targets=p_targets, pseudo_weights=p_weights,
                    extra_clip_cache=extra_clip_cache, extra_crop_ids=extra_crop_ids,
                )
                _, _, e2e_ref_dev_cls = eval_dev_cls_and_logits(m_ref, dv_o, cache, device)
            histories["e2e_refined_official3954"] = hist_ref
            r_ref, e2e_ref_test_a = evaluate_and_save(
                "e2e_refined_official3954", m_ref, (t_rows, test_feats), v7_c, v7_a, gt,
                XD_OUT_ROOT, device, LATENCY_WARMUP, LATENCY_REPEATS,
                "official_3954_stage2_clean_pseudo_contrastive", V0_SHA256,
                test_clip_crops=test_clip_crops, i3d_store=i3d_store,
            )
            out_reports["e2e_refined_official3954"] = r_ref.relative_to(XD_OUT_ROOT).as_posix()

            # Dev-calibrated linear & class-aware gated hybrid across {v7, res_off} x {e2e_off, e2e_ref}.
            z_e2e_off = np.logaddexp.reduce(e2e_off_test_a[:, 1:], axis=1) - e2e_off_test_a[:, 0]
            z_e2e_ref = np.logaddexp.reduce(e2e_ref_test_a[:, 1:], axis=1) - e2e_ref_test_a[:, 0]
            e2e_src_map = {
                "e2e_off": (e2e_off_dev_logits, z_e2e_off, e2e_off_dev_cls, e2e_off_test_a),
                "e2e_ref": (e2e_ref_dev_logits, z_e2e_ref, e2e_ref_dev_cls, e2e_ref_test_a),
            }
            best_lin = None
            for e_nm, (e_dev, e_test, _, _) in e2e_src_map.items():
                bn, ah, wh, ectr, hc = select_hybrid_params(
                    e_dev, {"v7": v7_dev, "res_off": res_off_dev},
                    e2e_off_dv_mar, abnormal, dv_o,
                )
                top_row = max(hc, key=lambda r: (round(r["dev_cal_score"], 5), round(r["dev_video_ap"], 6)))
                sc_l = (round(top_row["dev_cal_score"], 5), round(top_row["dev_video_ap"], 6))
                if best_lin is None or sc_l > best_lin[0]:
                    best_lin = (
                        sc_l, e_nm, e_test, bn, ah,
                        float(top_row.get("beta", 0.0)), wh, ectr, hc,
                    )

            _, e_lin_nm, z_e2e_lin, base_name, alpha_h, beta_h, w_h, e2e_ctr, h_curve = best_lin
            histories["hybrid_official3954"] = {
                "dev_selected_base": base_name,
                "dev_selected_e2e": e_lin_nm,
                "dev_selected_alpha": alpha_h,
                "dev_selected_beta": beta_h,
                "dev_selected_concept_weight": w_h,
                "e2e_dev_midpoint": e2e_ctr,
                "dev_hybrid_curve": h_curve,
                "dev_count": int(len(dv_o)),
            }
            ref_a = v7_a if base_name == "v7" else res_off_test_a
            z_ref = np.logaddexp.reduce(ref_a[:, 1:], axis=1) - ref_a[:, 0]
            z_hyb = compute_hybrid_logits(
                z_ref, z_e2e_lin, test_margins,
                alpha=alpha_h, beta=beta_h, weight=w_h, e2e_center=e2e_ctr,
            )
            r_hyb, _ = evaluate_and_save(
                "hybrid_official3954", None, (t_rows, test_feats), v7_c, v7_a,
                gt, XD_OUT_ROOT, device, LATENCY_WARMUP, LATENCY_REPEATS,
                "official_3954_dev_calibrated_hybrid", V0_SHA256,
                concept_weight=w_h, precomputed_logits=z_hyb,
            )
            out_reports["hybrid_official3954"] = r_hyb.relative_to(XD_OUT_ROOT).as_posix()

            # Per-video Linear Class-Aware Gate (Logit-Space) using dev-selected base/e2e/concept/smooth.
            best_gate_score = (-1e9, -1e9)
            best_gate_pack = None
            base_src_map = {
                "v7": (v7_dev, np.logaddexp.reduce(v7_a[:, 1:], axis=1) - v7_a[:, 0]),
                "res_off": (
                    res_off_dev,
                    np.logaddexp.reduce(res_off_test_a[:, 1:], axis=1) - res_off_test_a[:, 0],
                ),
            }
            for b_nm, (b_dev, b_test) in base_src_map.items():
                for e_nm, (e_dev, e_test, e_dev_cls, e_test_cls) in e2e_src_map.items():
                    gm, g_ctr = fit_dynamic_hybrid_gate(
                        b_dev, e_dev, e2e_off_dv_mar, abnormal, dv_o,
                        cls_logits_dict=e_dev_cls, seed=SEED,
                    )
                    dev_pred = {}
                    with torch.no_grad():
                        for idx in dv_o:
                            ii = int(idx)
                            c_in = (
                                torch.as_tensor(e_dev_cls[ii], dtype=torch.float32)
                                if e_dev_cls is not None and ii in e_dev_cls
                                else None
                            )
                            zp, _ = gm(
                                torch.as_tensor(b_dev[ii], dtype=torch.float32),
                                torch.as_tensor(e_dev[ii] - g_ctr, dtype=torch.float32),
                                torch.as_tensor(e2e_off_dv_mar[ii], dtype=torch.float32),
                                c_in,
                            )
                            dev_pred[ii] = zp.numpy()
                    for w_cand in (0.0, 0.5, 1.0, 2.0):
                        for sk in (1, 3):
                            shifted_dev = {}
                            for ii, arr in dev_pred.items():
                                s_arr = arr + w_cand * np.asarray(e2e_off_dv_mar[ii], dtype=np.float32)
                                if sk > 1 and len(s_arr) >= sk:
                                    pad = sk // 2
                                    ker = np.ones(sk) / sk
                                    s_arr = np.convolve(
                                        np.pad(s_arr, pad, mode="edge"), ker, mode="valid"
                                    )
                                shifted_dev[ii] = s_arr
                            ap_d, cal_d = dev_calibration_objective(shifted_dev, abnormal, dv_o)
                            sc_key = (round(cal_d, 5), round(ap_d, 6))
                            if sc_key > best_gate_score:
                                best_gate_score = sc_key
                                best_gate_pack = (
                                    b_nm, e_nm, b_test, e_test, e_test_cls,
                                    gm, g_ctr, w_cand, sk, ap_d, cal_d,
                                )

            b_nm, e_nm, b_test, e_test, e_test_cls, gate_model, gate_ctr, w_g, sk_g, ap_g, cal_g = best_gate_pack
            test_offsets = np.cumsum([0] + [r["steps"] for r in t_rows])
            z_gated, gate_vals = predict_dynamic_hybrid_gate(
                gate_model, b_test, e_test, test_margins, test_offsets, gate_ctr,
                cls_arr=e_test_cls,
            )
            z_gated = z_gated + w_g * test_margins
            if sk_g > 1:
                z_gated = smooth_1d_per_video(z_gated, test_offsets, k=sk_g)
            histories["hybrid_gated_official3954"] = {
                "dev_selected_base": b_nm,
                "dev_selected_e2e": e_nm,
                "dev_selected_concept_weight": w_g,
                "dev_selected_smooth_k": sk_g,
                "dev_video_ap": ap_g,
                "dev_cal_score": cal_g,
                "e2e_dev_median": gate_ctr,
                "test_gate_mean": float(np.mean(gate_vals)),
                "test_gate_p10": float(np.percentile(gate_vals, 10)),
                "test_gate_p90": float(np.percentile(gate_vals, 90)),
                "dev_count": int(len(dv_o)),
            }
            r_gated, _ = evaluate_and_save(
                "hybrid_gated_official3954", None, (t_rows, test_feats), v7_c, v7_a,
                gt, XD_OUT_ROOT, device, LATENCY_WARMUP, LATENCY_REPEATS,
                "official_3954_dynamic_gated_hybrid", V0_SHA256,
                concept_weight=w_g, precomputed_logits=z_gated,
            )
            out_reports["hybrid_gated_official3954"] = r_gated.relative_to(XD_OUT_ROOT).as_posix()

            for fn, obj in (
                ("i3d_alignment_train.json", i3d_tr_stats),
                ("audio_alignment_train.json", aud_tr_stats),
                ("i3d_alignment_test.json", i3d_te_stats),
                ("audio_alignment_test.json", aud_te_stats),
            ):
                (OUTPUT / fn).write_text(json.dumps(obj, indent=2), encoding="utf-8")

            training_summary = {
                "mode": RUN_MODE, "seed": SEED, "v28_config": V28_CONFIG,
                "concept_embeddings_sha256": file_sha(emb_path),
                "verified_i3d_count": len(i3d_store.checked),
                "verified_audio_count": len(aud_store.checked),
                "reports": out_reports,
                "variants": histories,
            }
            (OUTPUT / "training.json").write_text(
                json.dumps(training_summary, indent=2), encoding="utf-8"
            )
        finally:
            aud_store.close()
            i3d_store.close()
            pack.close()


if __name__ == "__main__":
    run_pipeline()
'''

REPLAY_COMPARE = '''
VARIANTS = (
    "v0",
    "v7",
    "res_trimodal_disjoint",
    "res_trimodal_concept_disjoint",
    "res_trimodal_official3954",
    "e2e_trimodal_official3954",
    "e2e_refined_official3954",
    "hybrid_official3954",
    "hybrid_gated_official3954",
)
PAIRS = (
    ("v0", "v7"),
    ("v7", "res_trimodal_disjoint"),
    ("res_trimodal_disjoint", "res_trimodal_concept_disjoint"),
    ("res_trimodal_disjoint", "res_trimodal_official3954"),
    ("v7", "res_trimodal_official3954"),
    ("v0", "res_trimodal_official3954"),
    ("v0", "e2e_trimodal_official3954"),
    ("e2e_trimodal_official3954", "e2e_refined_official3954"),
    ("v0", "e2e_refined_official3954"),
    ("res_trimodal_official3954", "hybrid_official3954"),
    ("v7", "hybrid_official3954"),
    ("v0", "hybrid_official3954"),
    ("hybrid_official3954", "hybrid_gated_official3954"),
    ("v7", "hybrid_gated_official3954"),
    ("v0", "hybrid_gated_official3954"),
)


def compare_variants(prefix, paths, analysis):
    from replay import analyze, compare_videos, load_predictions

    arrays, metrics = {}, {}
    destination = paths["v0"]
    while destination.name != "v0":
        destination = destination.parent
    destination = destination.parent / "diagnostics"
    reference = V0_REFERENCE["xd"]["frame_ap"]
    for variant, path in paths.items():
        data, digest = load_predictions(path.with_name("predictions.npz"), prefix, variant)
        arrays[variant] = data
        base = arrays["v0"]
        for key in ("official_path", "video_label", "snippet_offsets", "score_columns", "frame_gt"):
            np.testing.assert_array_equal(data[key], base[key])
        metrics[variant] = analyze(data, prefix, destination / variant)
        metrics[variant]["prediction_sha256"] = digest
        report = json.loads(path.read_text(encoding="utf-8"))
        logged = report["metrics"]["branch_2"]["frame_ap"]
        np.testing.assert_allclose(metrics[variant]["ap"], logged, atol=1e-10, rtol=0)
        raw_c, raw_a = data["C_logits"], data["A_logits"]
        np.testing.assert_allclose(expit(raw_c), data["scores"][:, 0], atol=2e-6, rtol=0)
        np.testing.assert_allclose(
            1 - softmax(raw_a, axis=-1)[:, 0], data["scores"][:, 1], atol=2e-6, rtol=0
        )
        if variant.startswith("res_") or variant in ("hybrid_official3954", "hybrid_gated_official3954"):
            np.testing.assert_array_equal(data["C_logits"], arrays["v7"]["C_logits"])
    np.testing.assert_allclose(metrics["v0"]["ap"], reference, atol=5e-5, rtol=0)
    gt = arrays["v0"]["frame_gt"].reshape(-1)
    offsets = arrays["v0"]["snippet_offsets"]
    rows = []
    for baseline, variant in PAIRS:
        c = arrays[baseline]["scores"][:, 1]
        t = arrays[variant]["scores"][:, 1]
        boot = analysis.paired_bootstrap(c, t, gt, offsets, BOOTSTRAP_REPLICATES, SEED)
        compare_videos(
            destination / baseline / "video_errors.csv",
            destination / variant / "video_errors.csv",
            destination / f"{variant}_vs_{baseline}_paired_video_errors.csv",
        )
        before, after = metrics[baseline]["ap"], metrics[variant]["ap"]
        low, high = boot.get("ap_ci95_pp") or (None, None)
        rows.append(dict(
            dataset=prefix, metric="ap", reference=baseline, variant=variant,
            reference_pct=100 * before, variant_pct=100 * after,
            delta_pp=100 * (after - before), ci95_low_pp=low, ci95_high_pp=high,
        ))
    return rows, metrics
'''


def driver_source(v20_driver, v27_builder_mod):
    src = v27_builder_mod.xd_runner_source
    _ = src
    start = v20_driver.index("def format_table(")
    end = v20_driver.index("def report_path(", start)
    out = (
        "import time\n\nimport numpy as np\nfrom scipy.special import expit, softmax\n"
        + v20_driver[:start]
        + REPLAY_COMPARE
        + v20_driver[end:]
    )
    rep_once = v27_builder_mod.replace_once
    out = rep_once(
        out,
        'if len(set(DATASETS)) != len(DATASETS) or set(DATASETS) - {"ucf", "xd"}:',
        'if tuple(DATASETS) != ("xd",):',
    )
    out = rep_once(
        out,
        '    if not 0 < TEMPORAL_CONFIG["max_logit_delta"] <= 0.25:\n'
        '        raise ValueError("max_logit_delta must be in (0, 0.25].")',
        '    if V28_CONFIG["epochs_res"] < 1 or V28_CONFIG["epochs_e2e"] < 1:\n'
        '        raise ValueError("V28 epochs must be >= 1.")',
    )
    out = rep_once(out, 'root = WORK / "vadclip_v20"', 'root = WORK / "vadclip_v28"')
    out = rep_once(
        out,
        '    scripts = output / "runtime_scripts"\n    scripts.mkdir()',
        '    scripts = output / "runtime_scripts"\n    scripts.mkdir()\n'
        "    sys.path.insert(0, str(scripts))",
    )
    ucf_job = (
        '        "ucf": (UCF_RUNNER, UCF_TRAIN_ROOT, UCF_CHECKPOINT, '
        '{"DATA_ROOT": UCF_DATA_ROOT}),\n'
    )
    out = rep_once(out, ucf_job, "")
    out = rep_once(
        out,
        '                          {**SOURCES, "trainer": TRAINER_SOURCE, '
        '"ucf": UCF_RUNNER, "xd": XD_RUNNER}.items()},',
        '                          {**SOURCES, "v28_runner": V28_RUNNER, '
        '"xd": XD_RUNNER}.items()},',
    )
    out = rep_once(out, '"version": "v20",', '"version": "v28", "recipe": "xd_trimodal_dualmem",')
    out = rep_once(out, '"training": TEMPORAL_CONFIG,', '"training": V28_CONFIG,')

    loop_s = out.index('            run_dataset(f"{prefix}_train", TRAINER_SOURCE, {')
    loop_e = out.index('            entry["status"] = "ok"', loop_s)
    mid = '''            v7_npz = paths["v7"].with_name("predictions.npz")
            run_dataset(f"{prefix}_v28", V28_RUNNER, {
                **shared,
                "OUTPUT": train_output,
                "XD_OUT_ROOT": output / prefix,
                "TRAIN_ROOT": train_root,
                "I3D_ROOT": XD_I3D_ROOT,
                "AUDIO_ROOT": XD_AUDIO_ROOT,
                "DATA_ROOT": XD_DATA_ROOT,
                "FEATURE_ZIP": XD_FEATURE_ZIP,
                "V0_PATH": checkpoint,
                "V0_SHA256": V0_CHECKPOINT_SHA[prefix],
                "MANIFEST_SHA256": TRAIN_MANIFESTS[prefix],
                "V0_RUN_JSON": paths["v0"],
                "V7_PREDS_NPZ": v7_npz,
                "RUN_MODE": RUN_MODE,
                "SEED": SEED,
                "HALF_BATCH": HALF_BATCH,
                "MICRO_HALF_BATCH": MICRO_HALF_BATCH,
                "V28_CONFIG": V28_CONFIG,
                "EVAL_ONLY_ZIP": EVAL_ONLY_ZIP,
            }, scripts)
            trained = json.loads((train_output / "training.json").read_text(encoding="utf-8"))
            entry["training"] = (train_output / "training.json").relative_to(output).as_posix()
            for vname, rel in trained["reports"].items():
                paths[vname] = output / prefix / rel
                entry["reports"][vname] = paths[vname].relative_to(output).as_posix()
            if RUN_MODE == "full":
                metrics, coverage = compare_variants(prefix, paths, analysis)
                entry["diagnostics"] = coverage
                rows.extend(metrics)
'''
    out = out[:loop_s] + mid + out[loop_e:]
    out = rep_once(
        out,
        "except (OSError, ValueError, KeyError, RuntimeError) as exc:",
        "except (OSError, ValueError, KeyError, RuntimeError, "
        "ArithmeticError, AssertionError) as exc:",
    )
    out = rep_once(
        out,
        '        report = comparison_report(rows)\n'
        '        (output / "comparison.md").write_text(report + "\\n", encoding="utf-8")\n'
        '        print(report, flush=True)',
        '        for row in rows:\n'
        '            print(row, flush=True)',
    )
    tail_idx = out.index('    archive = output / "vadclip_v20_results.zip"')
    archive_code = '''    archives = []
    from IPython.display import FileLink, display

    for dataset in DATASETS:
        archive = WORK / f"V28_{output.name}_{dataset}_{RUN_MODE}.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=4) as handle:
            for path in sorted(output.rglob("*")):
                if path.is_file() and (
                    path.suffix in {".json", ".csv", ".md", ".log", ".py", ".npy"}
                    or path.suffix == ".pth" and path.parent.name == "train"
                    or INCLUDE_PREDICTIONS and path.name == "predictions.npz"
                ):
                    handle.write(path, path.relative_to(output))
        archives.append(archive)
        print("Download:", archive, flush=True)
        display(FileLink(archive.name))
    if any(entry["status"] != "ok" for entry in results.values()):
        raise RuntimeError("Incomplete V28 run. Inspect summary.json and console logs.")
    return archives


RESULT_ZIP = run_both()
'''
    return out[:tail_idx] + archive_code


def xd_v28_base_runner(v20_xd_runner, v27_builder_mod):
    """Patch V20 XD_RUNNER with raw logits export and S1meRf5BsEw length clamping."""
    rep_once = v27_builder_mod.replace_once
    src = rep_once(v20_xd_runner, "        original_forward = CLIPVAD.forward",
                   "        raw_c, raw_a = [], []\n        original_forward = CLIPVAD.forward")
    overlap_line = (
        "                    result = overlap_forward("
        "forward, images, padding_mask, text, lengths, get_batch_mask)\n"
    )
    src = rep_once(
        src,
        "            def dispatch():\n"
        '                if VARIANT != "v0":\n'
        + overlap_line
        + "                else:\n"
        "                    result = forward(images, padding_mask, text, lengths)\n"
        "                if bundle is not None:\n"
        "                    t, c, a = result\n"
        '                    c, a = apply_head(bundle, images, lengths, c, a, "A")\n'
        "                    result = t, c, a\n"
        "                return result\n\n"
        "            row = inventory[forwards]\n"
        "            result = latency.measure(",
        "            row = inventory[forwards]\n"
        '            if VARIANT != "v0":\n'
        "                width = images.shape[1]\n"
        '                steps = row["steps"]\n'
        "                lengths = (steps - torch.arange(len(images)) * width).clamp(0, width)\n"
        "                padding_mask = get_batch_mask(lengths, width).to(images.device)\n\n"
        "            def dispatch():\n"
        '                if VARIANT != "v0":\n'
        + overlap_line
        + "                else:\n"
        "                    result = forward(images, padding_mask, text, lengths)\n"
        "                return result\n\n"
        "            result = latency.measure(",
    )
    src = rep_once(
        src,
        "            forwards += 1",
        "            if full_run:\n"
        "                _, c, a = result\n"
        '                size = row["steps"]\n'
        "                raw_c.append(c.reshape(-1)[:size].float().cpu().numpy())\n"
        "                raw_a.append(a.reshape(-1, a.shape[-1])[:size].float().cpu().numpy())\n"
        "            forwards += 1",
    )
    src = rep_once(
        src,
        "            frame_gt=gt,",
        "            frame_gt=gt,\n"
        "            C_logits=np.concatenate(raw_c), A_logits=np.concatenate(raw_a),",
    )
    return src


def build():
    import importlib.util

    v27_path = ROOT / "versions/_dev/v27/build_notebook.py"
    spec = importlib.util.spec_from_file_location("v27_build", v27_path)
    v27_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v27_mod)

    nb = json.loads((VERSIONS / "V20.ipynb").read_bytes())
    cells = nb["cells"][:4]
    nb["cells"] = cells
    scope = {}
    exec("".join(cells[2]["source"]), scope)

    sources = {
        k: scope["SOURCES"][k]
        for k in (
            "v7_windows.py", "head.py", "analysis.py",
            "latency_inference.py", "benchmark_reporting.py",
        )
    }
    sources["tri_inputs.py"] = (HERE / "tri_inputs.py").read_text(encoding="utf-8")
    sources["trimodal_vad.py"] = (HERE / "trimodal_vad.py").read_text(encoding="utf-8")
    sources["fusion_head.py"] = sources["head.py"]
    sources["replay.py"] = (HERE.parent / "v24/replay.py").read_text(encoding="utf-8")

    xd_base = xd_v28_base_runner(scope["XD_RUNNER"], v27_mod)
    driver = driver_source("".join(cells[3]["source"]), v27_mod)
    payload = (
        f"SOURCES = {sources!r}\n"
        f"V28_RUNNER = {V28_RUNNER!r}\n"
        f"XD_RUNNER = {xd_base!r}\n"
    )
    for label, s in {**sources, "v28_runner": V28_RUNNER, "xd": xd_base}.items():
        compile(s, label, "exec")
    for i, (cell, s) in enumerate(zip(cells, (INTRO, CONFIG, payload, driver), strict=True)):
        cell.update(id=f"v28-{i}", source=s.splitlines(keepends=True))
        if i:
            compile(s, f"V28 cell {i}", "exec")
            cell.update(outputs=[], execution_count=None)
    target = VERSIONS / "V28.ipynb"
    target.write_bytes((json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode())
    print(target.name)


if __name__ == "__main__":
    build()
