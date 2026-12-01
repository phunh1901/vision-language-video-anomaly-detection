"""Build V32 Lossless V0 Inference Caching Benchmark notebook."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VERSIONS = ROOT / "versions"

INTRO = """# V32 · Lossless V0 Inference Caching Benchmark

- **Method/Model**: Upstream CLIPVAD (V0 checkpoint, commit `c41067f`) with eval-mode caching (`v0_uncached`, `v0_cache_text`, `v0_cache_text_disadj`)
- **Dataset**: UCF-Crime (290 test), XD-Violence (800 test)
- **Hyperparameters**: `RUN_MODE="smoke"|"full"`, `SEED=234`, `logit_tol=1e-5`, `target_latency_reduction_pct=50.0`, `profile_latency_videos=32`, `trace_error_videos=30`, `BOOTSTRAP_REPLICATES=500`, `LATENCY_WARMUP=3`, `LATENCY_REPEATS=3`
- **Input/Output variables**:
  - Input: `DATA_ROOTS`, `FEATURE_ZIPS`, `CHECKPOINTS`, `CLIP_WEIGHTS`
  - Output: `latency_comparison.csv`, `latency_summary.json`, `stage_latency_breakdown.csv`, `stage_latency_summary.json`, `sample_stage_trace.csv`, `stage_error_attribution.csv`, `characteristic_summary.csv`, `stage_evidence.csv`, `ERROR_ANALYSIS.md`
"""

CONFIG = """from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
DATASETS = ("ucf", "xd")
RUN_MODE = "smoke"
SEED = 234
V32_CONFIG = {
    "modes": ("v0_uncached", "v0_cache_text", "v0_cache_text_disadj"),
    "logit_tol": 1e-5,
    "target_latency_reduction_pct": 50.0,
    "profile_latency_videos": 32,
    "trace_error_videos": 30,
}
BOOTSTRAP_REPLICATES = 500
LATENCY_WARMUP = 3
LATENCY_REPEATS = 3
INCLUDE_PREDICTIONS = True

DATA_ROOTS = {"ucf": None, "xd": None}
FEATURE_ZIPS = {"ucf": None, "xd": None}
CHECKPOINTS = {"ucf": None, "xd": None}
CLIP_WEIGHTS = None
"""

V32_RUNNER = '''# ruff: noqa: F821
"""Run V32 lossless V0 caching benchmark on all official test videos for UCF-Crime or XD-Violence."""

import csv
import gc
import hashlib
import importlib.util
import io
import json
import random
from shutil import copyfile, copytree
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
from pathlib import Path, PurePosixPath
from scipy.special import expit, softmax
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from benchmark_reporting import count_parameters, render_table
from latency_inference import InferenceLatency
from lossless_cache import (
    LosslessCachedVadCLIP,
    get_dataset_spec,
    split_windows_np,
    verify_branch_parity,
)
from pipeline_profiler import (
    profile_stage_latency,
    trace_sample_transformations,
)

COMMIT = "c41067f07d252efcda18008bea367886070c33b0"
CLIP_SHA = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
PAPER_XD_AP = 0.8451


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


def parse_crop_stem(path_like):
    stem = PurePosixPath(str(path_like).replace(chr(92), "/")).stem
    if "__" in stem:
        head, tail = stem.rsplit("__", 1)
        if tail.isdigit() or tail.lower() == "vggish":
            return head
    return stem


def read_csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return rows, file_sha(path)


def _normalize_test_rows(videos, test_rows_csv):
    csv_by_stem = {parse_crop_stem(r["path"]): r["path"] for r in test_rows_csv}
    normalized = []
    for row in videos:
        item = dict(row)
        raw_ref = item.get("official_path") or item.get("feature_name") or item.get("id")
        stem = parse_crop_stem(raw_ref)
        if not item.get("official_path"):
            item["official_path"] = csv_by_stem.get(stem, str(raw_ref))
        if not item.get("id"):
            item["id"] = stem
        normalized.append(item)
    return normalized


def load_test_clip_features(v0_run_json, test_rows_csv, data_root, feature_zip):
    """Load and SHA-verify official test CLIP features in exact canonical V0 order."""
    receipt = json.loads(Path(v0_run_json).read_text(encoding="utf-8"))
    videos = _normalize_test_rows(receipt["videos"], test_rows_csv)
    root = Path(data_root) if data_root is not None else INPUT

    man_paths = sorted(root.rglob("xd_test_manifest.json")) if PREFIX == "xd" else []
    man_bytes = [p.read_bytes() for p in man_paths]
    if feature_zip is not None:
        zip_cands = [Path(feature_zip)]
    elif PREFIX == "ucf":
        zip_cands = sorted(root.rglob("ucfclipfeatures_test290.zip")) or sorted(
            p for p in root.rglob("*.zip")
            if "ucf" in p.name.lower()
            and "train_v5" not in p.name.lower()
            and "checkpoint" not in p.name.lower()
        )
    else:
        zip_cands = sorted(root.rglob("vadclip_xd_test800*.zip"))

    archives = []
    contents_by_name = {}
    contents_by_stem = {}
    zip_contents_by_name = {}
    zip_contents_by_stem = {}

    if zip_cands and not man_bytes and PREFIX == "xd":
        zf0 = ZipFile(zip_cands[0])
        archives.append(zf0)
        for name in zf0.namelist():
            contents_by_name.setdefault(basename(name).casefold(), []).append((zf0, name))
        if "xd_test_manifest.json" in contents_by_name:
            zf_m, mem_m = contents_by_name["xd_test_manifest.json"][0]
            man_bytes = [zf_m.read(mem_m)]

    raw_aliases = json.loads(man_bytes[0])["upload_names"] if man_bytes else {}
    aliases = {basename(k).casefold(): basename(v).casefold() for k, v in raw_aliases.items()}
    orig_names = {basename(r.get("feature_name") or r["official_path"]).casefold() for r in videos}
    needed_names = orig_names | {aliases[n] for n in orig_names if n in aliases}
    needed_stems = {parse_crop_stem(r["official_path"]) for r in videos}

    search_root = man_paths[0].parent if data_root is None and len(man_paths) == 1 else root
    for npy_p in sorted(search_root.rglob("*.npy")):
        if "/normal_videos_event/" in ("/" + npy_p.as_posix().lower()):
            continue
        nm = npy_p.name.casefold()
        if nm in needed_names or parse_crop_stem(npy_p.name) in needed_stems:
            contents_by_name.setdefault(nm, []).append((None, npy_p))
            contents_by_stem.setdefault(parse_crop_stem(npy_p.name), []).append((None, npy_p))

    out = []
    try:
        for row in videos:
            orig_base = basename(row.get("feature_name") or row["official_path"]).casefold()
            lookup_name = aliases.get(orig_base, orig_base)
            stem_k = parse_crop_stem(row["official_path"])
            by_nm = contents_by_name.get(lookup_name, [])
            cands = by_nm + [c for c in contents_by_stem.get(stem_k, []) if c not in by_nm]
            matched_arr = None
            for zf_h, loc in cands or ():
                raw = zf_h.read(loc) if zf_h is not None else Path(loc).read_bytes()
                if hashlib.sha256(raw).hexdigest() == row["feature_sha256"]:
                    matched_arr = np.load(io.BytesIO(raw), allow_pickle=False).astype(np.float32)
                    break

            if matched_arr is None and zip_cands:
                if not zip_contents_by_name and not zip_contents_by_stem:
                    for zp in zip_cands:
                        zf_x = ZipFile(zp)
                        archives.append(zf_x)
                        for mem in zf_x.namelist():
                            if not mem.lower().endswith(".npy"):
                                continue
                            if "/normal_videos_event/" in ("/" + mem.replace(chr(92), "/").lower()):
                                continue
                            nm = basename(mem).casefold()
                            zip_contents_by_name.setdefault(nm, []).append((zf_x, mem))
                            zip_contents_by_stem.setdefault(
                                parse_crop_stem(mem), []
                            ).append((zf_x, mem))
                zcands = zip_contents_by_name.get(lookup_name) or zip_contents_by_stem.get(stem_k)
                for zf_h, mem in zcands or ():
                    raw = zf_h.read(mem)
                    if hashlib.sha256(raw).hexdigest() == row["feature_sha256"]:
                        matched_arr = np.load(io.BytesIO(raw), allow_pickle=False).astype(np.float32)
                        break

            if matched_arr is None:
                raise FileNotFoundError(
                    f"Missing or SHA-mismatched test CLIP feature for {row['official_path']}"
                )
            out.append(matched_arr)
    finally:
        for zf_x in archives:
            zf_x.close()
    return receipt, videos, out


def _ensure_clip_weights():
    cache_dir = Path.home() / ".cache" / "clip"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst_w = cache_dir / "ViT-B-16.pt"
    if CLIP_WEIGHTS is not None:
        src_w = Path(CLIP_WEIGHTS)
        if file_sha(src_w) != CLIP_SHA:
            raise ValueError("CLIP_WEIGHTS SHA-256 mismatch.")
        if src_w.resolve() != dst_w.resolve():
            copyfile(src_w, dst_w)
        return
    if dst_w.is_file():
        if file_sha(dst_w) != CLIP_SHA:
            raise ValueError("Cached ViT-B-16.pt SHA-256 mismatch.")
        return
    for cand in sorted(INPUT.rglob("ViT-B-16.pt")):
        if file_sha(cand) == CLIP_SHA:
            copyfile(cand, dst_w)
            return


def build_base_clipvad(clipvad_cls, spec, device):
    return clipvad_cls(
        num_class=len(spec["classes"]),
        embed_dim=spec["visual_width"],
        visual_length=spec["visual_length"],
        visual_width=spec["visual_width"],
        visual_head=spec["visual_head"],
        visual_layers=spec["visual_layers"],
        attn_window=spec["attn_window"],
        prompt_prefix=spec["prompt_prefix"],
        prompt_postfix=spec["prompt_postfix"],
        device=device,
    )


def _compute_metrics_payload(s1, s2, gt, rows_meta, steps_list, spec):
    f1 = np.repeat(s1.astype(np.float64), 16)
    f2 = np.repeat(s2.astype(np.float64), 16)
    ap1 = float(average_precision_score(gt, f1))
    auc1 = float(roc_auc_score(gt, f1))
    ap2 = float(average_precision_score(gt, f2))
    auc2 = float(roc_auc_score(gt, f2))
    if PREFIX == "ucf":
        abn_mask = np.repeat(
            [r["label"] != spec["normal_label"] for r in rows_meta],
            np.asarray(steps_list) * 16,
        )
        return {
            "classification": {
                "roc_auc": auc1,
                "ap": ap1,
                "ano_auc": float(roc_auc_score(gt[abn_mask], f1[abn_mask])),
            },
            "alignment": {
                "roc_auc": auc2,
                "ap": ap2,
                "ano_auc": float(roc_auc_score(gt[abn_mask], f2[abn_mask])),
            },
        }
    return {
        "branch_1": {
            "frame_ap": ap1,
            "roc_auc": auc1,
            "gap_vs_paper_percentage_points": 100.0 * (ap1 - PAPER_XD_AP),
        },
        "branch_2": {
            "frame_ap": ap2,
            "roc_auc": auc2,
            "gap_vs_paper_percentage_points": 100.0 * (ap2 - PAPER_XD_AP),
        },
    }


def _per_video_medians(latency_rows):
    grouped = {}
    for row in latency_rows:
        grouped.setdefault(row["video_id"], []).append(float(row["latency_ms"]))
    return {vid: float(np.median(vals)) for vid, vals in grouped.items()}


def evaluate_mode(
    mode_name,
    model,
    rows_meta,
    clips_list,
    prompt_text,
    gt,
    out_root,
    device,
    warmup,
    repeats,
    v0_ckpt_sha,
    spec,
    get_batch_mask,
):
    """Run exact device-resident forward latency + predictions for one V0 cache mode."""
    vlen = int(spec["visual_length"])
    cache_info = model.configure_mode(
        mode_name, prompt_text=prompt_text, seq_len=vlen, device=device
    )
    latency = InferenceLatency(warmup, repeats)
    steps_list = [int(r["steps"]) for r in rows_meta]
    offsets = np.cumsum([0] + steps_list)
    raw_c_list, raw_a_list = [], []
    parameter_counts = count_parameters(model)

    with torch.inference_mode():
        for row, clip_arr in zip(rows_meta, clips_list, strict=True):
            steps = int(row["steps"])
            if len(clip_arr) != steps:
                raise ValueError(f"Step mismatch for {row['official_path']}: {len(clip_arr)} vs {steps}")
            c_win, lens_np = split_windows_np(clip_arr, vlen)
            visual_t = torch.from_numpy(c_win).to(device=device, dtype=torch.float32)
            lengths_t = torch.from_numpy(lens_np)
            mask_t = get_batch_mask(lengths_t, vlen).to(device)

            def dispatch(v_in=visual_t, m_in=mask_t, l_in=lengths_t):
                return model(v_in, m_in, prompt_text, l_in)

            _, logits1, logits2 = latency.measure(
                dispatch, device, row["official_path"], steps, visual_t.shape, visual_t.dtype
            )
            c_out = logits1.reshape(-1)[:steps].float().cpu().numpy().astype(np.float32)
            a_out = logits2.reshape(-1, logits2.shape[-1])[:steps].float().cpu().numpy().astype(
                np.float32
            )
            if not (np.isfinite(c_out).all() and np.isfinite(a_out).all()):
                raise FloatingPointError(f"Non-finite logits in {PREFIX}/{mode_name}")
            raw_c_list.append(c_out)
            raw_a_list.append(a_out)
            del visual_t, mask_t, logits1, logits2

    raw_c = np.concatenate(raw_c_list).astype(np.float32)
    raw_a = np.concatenate(raw_a_list).astype(np.float32)
    out_dir = out_root / mode_name / RUN_MODE / "run_v32"
    out_dir.mkdir(parents=True, exist_ok=True)
    lat_summary = latency.save(out_dir, PREFIX, mode_name, RUN_MODE, device)
    vid_meds = _per_video_medians(latency.rows)
    med_arr = np.asarray(list(vid_meds.values()), dtype=np.float64)
    # Keep latency_summary.json strictly aligned with InferenceLatency canonical schema for collect_latency().
    lat_metrics = dict(lat_summary)
    lat_metrics["p99_ms_per_video"] = float(np.percentile(med_arr, 99))
    lat_metrics["cache_setup"] = cache_info
    lat_metrics["amortized_cache_build_ms_per_video"] = float(
        cache_info["total_cache_build_ms"] / max(1, len(rows_meta))
    )

    report = {
        "variant": mode_name,
        "dataset": PREFIX,
        "protocol_note": f"lossless_v0_inference_cache_{mode_name}",
        "cache_setup": cache_info,
        "parameters": parameter_counts,
        "latency": lat_metrics,
        "run_kind": "smoke_inference" if SMOKE_ONLY else "full_checkpoint_inference",
        "evaluated_checkpoint_sha256": v0_ckpt_sha,
        "visual_block_length": vlen,
        "frames_per_feature": 16,
        "video_count": len(rows_meta),
        "metrics": None,
    }
    if not SMOKE_ONLY:
        p1 = expit(raw_c.astype(np.float64)).astype(np.float64)
        p2 = (1.0 - softmax(raw_a.astype(np.float64), axis=-1)[:, 0]).astype(np.float64)
        scores = np.column_stack([p1, p2]).astype(np.float32)
        report["metrics"] = _compute_metrics_payload(
            scores[:, 0], scores[:, 1], gt, rows_meta, steps_list, spec
        )
        score_cols = ["classification", "alignment"] if PREFIX == "ucf" else ["branch_1", "branch_2"]
        npz_payload = {
            "video_label": np.asarray([r["label"] for r in rows_meta]),
            "snippet_offsets": offsets,
            "score_columns": np.asarray(score_cols),
            "scores": scores,
            "frame_gt": gt,
            "C_logits": raw_c,
            "A_logits": raw_a,
        }
        if PREFIX == "ucf":
            npz_payload["video_id"] = np.asarray([r["id"] for r in rows_meta])
        else:
            npz_payload["official_path"] = np.asarray([r["official_path"] for r in rows_meta])
        np.savez_compressed(out_dir / "predictions.npz", **npz_payload)
    run_file = out_dir / "run.json"
    run_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_file, raw_c, raw_a, lat_metrics, vid_meds


def run_pipeline():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("V32 requires GPU Accelerator on Kaggle.")
    pkgs = {"ftfy": "ftfy", "regex": "regex", "packaging": "packaging", "tqdm": "tqdm"}
    missing = [pkg for mod, pkg in pkgs.items() if importlib.util.find_spec(mod) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    _ensure_clip_weights()

    spec = get_dataset_spec(PREFIX)
    prompt_text = list(spec["label_map"].values())
    vlen = int(spec["visual_length"])
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    seed_all(SEED)

    if not SRC_REPO.exists():
        SRC_REPO.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SRC_REPO.parent) as tmp:
            cl = Path(tmp) / "source"
            subprocess.run(["git", "clone", "https://github.com/nwpu-zxr/VadCLIP.git", str(cl)], check=True)
            subprocess.run(["git", "-C", str(cl), "checkout", "--detach", COMMIT], check=True)
            cl.rename(SRC_REPO)

    with tempfile.TemporaryDirectory(prefix=f"vadclip_v32_{PREFIX}_") as work:
        runtime = Path(work) / "src"
        copytree(SRC_REPO / "src", runtime)
        clip_py = runtime / "clip" / "clip.py"
        if clip_py.is_file():
            clip_src = clip_py.read_text(encoding="utf-8")
            if "from pkg_resources import packaging" in clip_src:
                clip_py.write_text(
                    clip_src.replace("from pkg_resources import packaging", "import packaging.version"),
                    encoding="utf-8",
                )
        for mod_k in [
            m
            for m in sys.modules
            if m in {"model", "clip", f"{PREFIX}_option"} or m.startswith(("clip.", "utils."))
        ]:
            sys.modules.pop(mod_k, None)
        sys.path.insert(0, str(runtime))
        try:
            opt_mod = importlib.import_module(f"{PREFIX}_option")
            args = opt_mod.parser.parse_args([])
            clipvad_cls = importlib.import_module("model").CLIPVAD
            get_batch_mask = importlib.import_module("utils.tools").get_batch_mask

            test_rows, _ = read_csv_rows(SRC_REPO / "list" / basename(args.test_list))
            gt = np.load(SRC_REPO / "list" / spec["gt_file"], allow_pickle=False)
            _, t_rows, t_clips = load_test_clip_features(
                V0_RUN_JSON, test_rows, DATA_ROOT, FEATURE_ZIP
            )
            if SMOKE_ONLY:
                limit = min(6, len(t_rows))
                t_rows = t_rows[:limit]
                t_clips = t_clips[:limit]

            v0_ckpt_p = Path(V0_PATH)
            if file_sha(v0_ckpt_p) != V0_SHA256:
                raise ValueError(f"{PREFIX}: V0 checkpoint SHA-256 mismatch.")
            base_model = build_base_clipvad(clipvad_cls, spec, device)
            v0_state = torch.load(v0_ckpt_p, map_location="cpu", weights_only=True)
            for fld in ("state_dict", "model_state_dict"):
                if isinstance(v0_state, dict) and fld in v0_state:
                    v0_state = v0_state[fld]
                    break
            base_model.load_state_dict(v0_state, strict=True)
            del v0_state
            model = LosslessCachedVadCLIP(base_model).to(device)
            model.requires_grad_(False).eval()

            modes = tuple(V32_CONFIG.get("modes", ("v0_uncached", "v0_cache_text", "v0_cache_text_disadj")))
            if "v0_uncached" not in modes:
                raise ValueError("V32_CONFIG['modes'] must include 'v0_uncached' as baseline.")
            logit_tol = float(V32_CONFIG.get("logit_tol", 1e-5))
            target_red = float(V32_CONFIG.get("target_latency_reduction_pct", 50.0))

            out_reports = {}
            mode_outputs = {}
            for mode_name in modes:
                r_path, raw_c, raw_a, lat_sum, vid_meds = evaluate_mode(
                    mode_name,
                    model,
                    t_rows,
                    t_clips,
                    prompt_text,
                    gt,
                    OUT_ROOT,
                    device,
                    LATENCY_WARMUP,
                    LATENCY_REPEATS,
                    V0_SHA256,
                    spec,
                    get_batch_mask,
                )
                out_reports[mode_name] = r_path.relative_to(OUT_ROOT).as_posix()
                mode_outputs[mode_name] = {
                    "raw_c": raw_c,
                    "raw_a": raw_a,
                    "latency": lat_sum,
                    "vid_meds": vid_meds,
                }
                gc.collect()
                torch.cuda.empty_cache()

            # Cross-check v0_uncached against canonical upstream V0 predictions.npz in full mode.
            upstream_parity = None
            v0_npz_p = Path(V0_RUN_JSON).with_name("predictions.npz")
            ref_c = mode_outputs["v0_uncached"]["raw_c"]
            ref_a = mode_outputs["v0_uncached"]["raw_a"]
            if not SMOKE_ONLY and v0_npz_p.is_file():
                with np.load(v0_npz_p, allow_pickle=False) as v0_d:
                    upstream_parity = verify_branch_parity(
                        v0_d["C_logits"], v0_d["A_logits"], ref_c, ref_a, gt=gt, tol_logits=logit_tol
                    )
                if not upstream_parity["within_tolerance"]:
                    raise AssertionError(
                        f"{PREFIX}: v0_uncached diverged from upstream v0: {upstream_parity}"
                    )

            # Compare every cached mode against same-run, same-boundary v0_uncached.
            ref_lat = mode_outputs["v0_uncached"]["latency"]
            ref_vid_meds = mode_outputs["v0_uncached"]["vid_meds"]
            benchmark_rows = []
            parity_by_mode = {}
            table_rows = []
            for mode_name in modes:
                mo = mode_outputs[mode_name]
                ls = mo["latency"]
                cs = ls["cache_setup"]
                par = verify_branch_parity(
                    ref_c,
                    ref_a,
                    mo["raw_c"],
                    mo["raw_a"],
                    gt=None if SMOKE_ONLY else gt,
                    tol_logits=logit_tol,
                )
                if not par["within_tolerance"]:
                    raise AssertionError(f"{PREFIX}/{mode_name} failed logit parity: {par}")
                parity_by_mode[mode_name] = par

                mean_red = 100.0 * (ref_lat["mean_ms_per_video"] - ls["mean_ms_per_video"]) / max(
                    ref_lat["mean_ms_per_video"], 1e-9
                )
                med_red = 100.0 * (ref_lat["median_ms_per_video"] - ls["median_ms_per_video"]) / max(
                    ref_lat["median_ms_per_video"], 1e-9
                )
                p95_red = 100.0 * (ref_lat["p95_ms_per_video"] - ls["p95_ms_per_video"]) / max(
                    ref_lat["p95_ms_per_video"], 1e-9
                )
                p99_red = 100.0 * (ref_lat["p99_ms_per_video"] - ls["p99_ms_per_video"]) / max(
                    ref_lat["p99_ms_per_video"], 1e-9
                )
                snip_red = 100.0 * (ref_lat["ms_per_snippet"] - ls["ms_per_snippet"]) / max(
                    ref_lat["ms_per_snippet"], 1e-9
                )
                per_vid_reds = [
                    100.0 * (ref_vid_meds[k] - mo["vid_meds"][k]) / max(ref_vid_meds[k], 1e-9)
                    for k in ref_vid_meds
                ]
                meets_gate = bool(
                    mode_name == "v0_uncached"
                    or (mean_red >= target_red and p95_red >= target_red and par["within_tolerance"])
                )
                row_rec = {
                    "dataset": PREFIX,
                    "variant": mode_name,
                    "video_count": int(len(t_rows)),
                    "mean_ms": ls["mean_ms_per_video"],
                    "median_ms": ls["median_ms_per_video"],
                    "p95_ms": ls["p95_ms_per_video"],
                    "p99_ms": ls["p99_ms_per_video"],
                    "ms_per_snippet": ls["ms_per_snippet"],
                    "mean_reduction_pct": mean_red,
                    "median_reduction_pct": med_red,
                    "p95_reduction_pct": p95_red,
                    "p99_reduction_pct": p99_red,
                    "ms_per_snippet_reduction_pct": snip_red,
                    "mean_speedup_x": ref_lat["mean_ms_per_video"] / max(ls["mean_ms_per_video"], 1e-9),
                    "p95_speedup_x": ref_lat["p95_ms_per_video"] / max(ls["p95_ms_per_video"], 1e-9),
                    "min_video_reduction_pct": float(np.min(per_vid_reds)),
                    "cache_build_total_ms": cs["total_cache_build_ms"],
                    "cache_build_text_ms": cs["text_cache_build_ms"],
                    "cache_build_disadj_ms": cs["disadj_cache_build_ms"],
                    "cache_vram_bytes": cs["total_cache_bytes"],
                    "amortized_cache_ms_per_video": ls["amortized_cache_build_ms_per_video"],
                    "max_abs_diff_C_logits": par["max_abs_diff_C_logits"],
                    "max_abs_diff_A_logits": par["max_abs_diff_A_logits"],
                    "exact_rank_equal_C": par["exact_rank_equal_C"],
                    "exact_rank_equal_A": par["exact_rank_equal_A"],
                    "spearman_C": par["spearman_C"],
                    "spearman_A": par["spearman_A"],
                    "C_roc_auc_diff_pp": par["C_roc_auc_diff_pp"],
                    "A_ap_diff_pp": par["A_ap_diff_pp"],
                    "meets_50pct_mean_and_p95_gate": meets_gate,
                }
                benchmark_rows.append(row_rec)
                table_rows.append([
                    mode_name,
                    f"{ls['mean_ms_per_video']:.3f}",
                    f"{ls['p95_ms_per_video']:.3f}",
                    f"{mean_red:+.1f}%",
                    f"{p95_red:+.1f}%",
                    f"{cs['total_cache_build_ms']:.2f}",
                    f"{max(par['max_abs_diff_C_logits'], par['max_abs_diff_A_logits']):.2e}",
                    "PASS" if meets_gate else "FAIL",
                ])

            print(f"\\n=== STEP-1 LOSSLESS CACHE AUDIT ({PREFIX.upper()}, {len(t_rows)} videos) ===", flush=True)
            print(
                render_table(
                    ["Variant", "Mean ms", "P95 ms", "Mean Red", "P95 Red", "Build ms", "MaxLogitDiff", "Gate>=50%"],
                    table_rows,
                    numeric=(1, 2, 3, 4, 5, 6),
                ),
                flush=True,
            )

            diag_root = OUT_ROOT / "diagnostics"
            test_bundle = (t_rows, [(c, None, None) for c in t_clips])
            prof_limit = 4 if SMOKE_ONLY else int(V32_CONFIG.get("profile_latency_videos", 32))
            stage_diags = {}

            model.clear_all_caches()
            prof_unc = profile_stage_latency(
                model,
                test_bundle,
                prompt_text,
                device,
                diag_root / "v0_uncached",
                PREFIX,
                "v0_uncached",
                maxlen=vlen,
                sample_limit=prof_limit,
                warmup=LATENCY_WARMUP,
                repeats=LATENCY_REPEATS,
            )
            stage_diags["v0_uncached"] = {
                "mean_total_uncached_ms": prof_unc["mean_total_uncached_ms"],
                "mean_total_cached_ms": prof_unc["mean_total_cached_ms"],
                "text_cache_latency_reduction_pct": prof_unc["text_cache_latency_reduction_pct"],
                "cached_vs_uncached_max_logit_diff": prof_unc["cached_vs_uncached_max_logit_diff"],
            }
            (diag_root / "v0_cache_text").mkdir(parents=True, exist_ok=True)
            copyfile(
                diag_root / "v0_uncached" / "stage_latency_breakdown.csv",
                diag_root / "v0_cache_text" / "stage_latency_breakdown.csv",
            )
            copyfile(
                diag_root / "v0_uncached" / "stage_latency_summary.json",
                diag_root / "v0_cache_text" / "stage_latency_summary.json",
            )

            model.clear_all_caches()
            model.cache_disadj_matrix(seq_len=vlen, device=device)
            prof_dis = profile_stage_latency(
                model,
                test_bundle,
                prompt_text,
                device,
                diag_root / "v0_cache_text_disadj",
                PREFIX,
                "v0_cache_text_disadj",
                maxlen=vlen,
                sample_limit=prof_limit,
                warmup=LATENCY_WARMUP,
                repeats=LATENCY_REPEATS,
            )
            stage_diags["v0_cache_text_disadj"] = {
                "mean_total_uncached_ms": prof_dis["mean_total_uncached_ms"],
                "mean_total_cached_ms": prof_dis["mean_total_cached_ms"],
                "text_cache_latency_reduction_pct": prof_dis["text_cache_latency_reduction_pct"],
                "cached_vs_uncached_max_logit_diff": prof_dis["cached_vs_uncached_max_logit_diff"],
            }
            model.clear_all_caches()

            traced_count = 0
            if not SMOKE_ONLY:
                pri_scores = (
                    expit(ref_c.astype(np.float64))
                    if spec["primary_branch"] == "C"
                    else (1.0 - softmax(ref_a.astype(np.float64), axis=-1)[:, 0])
                )
                _, attr_rows = trace_sample_transformations(
                    model,
                    test_bundle,
                    prompt_text,
                    gt,
                    pri_scores,
                    device,
                    diag_root / "v0_uncached",
                    PREFIX,
                    "v0_uncached",
                    normal_label=spec["normal_label"],
                    primary_branch=spec["primary_branch"],
                    maxlen=vlen,
                    max_videos=int(V32_CONFIG.get("trace_error_videos", 30)),
                )
                traced_count = len(attr_rows)
                for dst_var in ("v0", "v0_cache_text", "v0_cache_text_disadj"):
                    (diag_root / dst_var).mkdir(parents=True, exist_ok=True)
                    for fn in ("sample_stage_trace.csv", "stage_error_attribution.csv"):
                        copyfile(diag_root / "v0_uncached" / fn, diag_root / dst_var / fn)
                copyfile(
                    diag_root / "v0_uncached" / "stage_latency_breakdown.csv",
                    diag_root / "v0" / "stage_latency_breakdown.csv",
                )
                copyfile(
                    diag_root / "v0_uncached" / "stage_latency_summary.json",
                    diag_root / "v0" / "stage_latency_summary.json",
                )

            with (OUTPUT / "cache_benchmark_table.csv").open(
                "w", newline="", encoding="utf-8-sig"
            ) as fh:
                writer = csv.DictWriter(fh, fieldnames=list(benchmark_rows[0].keys()))
                writer.writeheader()
                writer.writerows(benchmark_rows)

            summary_payload = {
                "dataset": PREFIX,
                "mode": RUN_MODE,
                "seed": SEED,
                "video_count": len(t_rows),
                "v32_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in V32_CONFIG.items()},
                "measurement_boundaries": {
                    "primary_full_dataset": (
                        "Device-resident padded [B, 256, 512] + mask -> (logits1, logits2), "
                        "synchronized CUDA wall-clock via InferenceLatency; excludes H2D/D2H, "
                        "raw video decode, and CLIP visual feature extraction."
                    ),
                    "stage_profiler_32_videos": (
                        "Feature-to-logit stage breakdown including H2D/windowing and D2H; "
                        "excludes raw video decode and CLIP visual feature extraction."
                    ),
                },
                "reports": out_reports,
                "upstream_v0_parity": upstream_parity,
                "parity_vs_v0_uncached": parity_by_mode,
                "benchmark_rows": benchmark_rows,
                "stage_diagnostics": stage_diags,
                "traced_videos": traced_count,
            }
            (OUTPUT / "cache_benchmark_summary.json").write_text(
                json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        finally:
            if str(runtime) in sys.path:
                sys.path.remove(str(runtime))


if __name__ == "__main__":
    run_pipeline()
'''

DRIVER = '''import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.special import expit, softmax

V0_REFERENCE = {
    "ucf": {"roc_auc": 0.8801992605166816, "ano_auc": 0.7023225660564671, "ap": 0.3355725526808031},
    "xd": {"frame_ap": 0.8450448809004643, "roc_auc": 0.946812650099563},
}

V0_CHECKPOINT_SHA = {
    "ucf": "d064aba05190ce5f6652151e6259b24ca6dda83a1e6289bf343afb6f905a2c79",
    "xd": "a676c14d794a7046f7636041e601a5d9a2bef03708dbc4cae90f8b37ac2af2b4",
}


def file_sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def runner_header(config):
    source = ["from pathlib import Path", ""]
    for key, value in config.items():
        code = f"Path({str(value)!r})" if isinstance(value, Path) else repr(value)
        source.append(f"{key} = {code}")
    return "\\n".join(source)


def run_dataset(name, runner, config, work_dir):
    report_spec = importlib.util.spec_from_file_location(
        "benchmark_reporting", work_dir / "benchmark_reporting.py"
    )
    reporting = importlib.util.module_from_spec(report_spec)
    report_spec.loader.exec_module(reporting)
    reporting.save_run_config(work_dir / f"{name}.config.json", config, runner)
    script = work_dir / f"{name}.py"
    script.write_text(runner_header(config) + "\\n\\n" + runner, encoding="utf-8")
    console_path = work_dir.parent / f"{name}_console.log"
    print(f"\\n--- {name} ---", flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    with (
        console_path.open("w", encoding="utf-8") as console,
        subprocess.Popen(
            [sys.executable, "-u", str(script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            env=env,
        ) as process,
    ):
        for line in process.stdout:
            console.write(line)
            print(line, end="", flush=True)
        if process.wait() != 0:
            raise RuntimeError(f"Tiến trình {name} dừng với mã {process.returncode}.")
    for saved in sorted(Path(config["OUTPUT"]).rglob("run.json")):
        reporting.emit_report(saved)


def resolve_checkpoint(prefix, override, directory):
    if override is not None:
        candidates = [Path(override)]
    else:
        files = {f"model_{prefix}.pth"}
        if prefix == "xd":
            files.add("model.pth")
        candidates = sorted(
            path
            for path in INPUT.rglob("*")
            if path.is_file()
            and (
                path.name.lower() in files
                or (
                    path.suffix.lower() == ".zip"
                    and prefix in path.stem.lower()
                    and "checkpoint" in path.stem.lower()
                )
            )
        )
    expected = V0_CHECKPOINT_SHA[prefix]
    for path in candidates:
        if not path.is_file():
            continue
        if path.suffix.lower() == ".pth" and file_sha(path) == expected:
            return path
        if path.suffix.lower() != ".zip":
            continue
        with ZipFile(path) as archive:
            for member in archive.infolist():
                if member.is_dir() or not member.filename.lower().endswith(".pth"):
                    continue
                with archive.open(member) as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                if digest != expected:
                    continue
                directory.mkdir(parents=True, exist_ok=True)
                target = directory / f"model_{prefix}.pth"
                with archive.open(member) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                if file_sha(target) != expected:
                    raise ValueError(f"{prefix}: staged checkpoint SHA-256 mismatch.")
                return target
    raise FileNotFoundError(
        f"{prefix}: attach the original V0 checkpoint (model_{prefix}.pth) or set "
        f"CHECKPOINTS[{prefix!r}]. Candidates must match pinned V0 SHA-256."
    )


def report_path(directory):
    found = sorted(Path(directory).rglob("run.json"))
    if len(found) != 1:
        raise RuntimeError(f"Expected 1 run.json under {directory}, found {len(found)}")
    return found[0]


def comparison_report(rows):
    headers = ["Dataset", "Metric", "Reference", "Variant", "Ref (%)", "Var (%)", "Delta (pp)", "CI 95% (pp)"]
    lines = ["## V32 Lossless V0 Caching Paired Comparison", "", "| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lo, hi = row["ci95_low_pp"], row["ci95_high_pp"]
        bounds = "—" if lo is None or hi is None else f"[{lo:+.5f}, {hi:+.5f}]"
        lines.append(
            f"| {row['dataset']} | {row['metric']} | {row['reference']} | {row['variant']} | "
            f"{row['reference_pct']:.5f} | {row['variant_pct']:.5f} | {row['delta_pp']:+.5f} | {bounds} |"
        )
    return "\\n".join(lines)


def compare_variants(prefix, paths, analysis):
    from pipeline_profiler import generate_characteristic_report, load_attribution_csv
    from replay import analyze, compare_videos, load_predictions

    is_ucf = prefix == "ucf"
    id_key = "video_id" if is_ucf else "official_path"
    branch_key = "classification" if is_ucf else "branch_2"
    logged_field = "roc_auc" if is_ucf else "frame_ap"
    replay_field = "roc_auc" if is_ucf else "ap"
    ci_field = "auc_ci95_pp" if is_ucf else "ap_ci95_pp"
    primary_col = 0 if is_ucf else 1
    ref_score = V0_REFERENCE[prefix][logged_field]

    arrays, metrics = {}, {}
    destination = paths["v0"]
    while destination.name != "v0":
        destination = destination.parent
    destination = destination.parent / "diagnostics"
    for variant, path in paths.items():
        data, digest = load_predictions(path.with_name("predictions.npz"), prefix, variant)
        arrays[variant] = data
        base = arrays["v0"]
        for key in (id_key, "video_label", "snippet_offsets", "score_columns", "frame_gt"):
            np.testing.assert_array_equal(data[key], base[key])
        v_diag = destination / variant
        metrics[variant] = analyze(data, prefix, v_diag)
        metrics[variant]["prediction_sha256"] = digest
        lat_p = v_diag / "stage_latency_summary.json"
        lat_sum = json.loads(lat_p.read_text(encoding="utf-8")) if lat_p.is_file() else None
        attr_rows = load_attribution_csv(v_diag / "stage_error_attribution.csv")
        generate_characteristic_report(
            data,
            prefix,
            variant,
            v_diag,
            stage_latency_summary=lat_sum,
            attr_rows=attr_rows,
            maxlen=256,
        )
        report = json.loads(path.read_text(encoding="utf-8"))
        logged = report["metrics"][branch_key][logged_field]
        np.testing.assert_allclose(metrics[variant][replay_field], logged, atol=1e-10, rtol=0)
        raw_c, raw_a = data["C_logits"], data["A_logits"]
        np.testing.assert_allclose(expit(raw_c), data["scores"][:, 0], atol=2e-6, rtol=0)
        np.testing.assert_allclose(
            1.0 - softmax(raw_a, axis=-1)[:, 0], data["scores"][:, 1], atol=2e-6, rtol=0
        )

    np.testing.assert_allclose(metrics["v0"][replay_field], ref_score, atol=5e-5, rtol=0)
    gt = arrays["v0"]["frame_gt"].reshape(-1)
    offsets = arrays["v0"]["snippet_offsets"]
    rows = []
    pairs = []
    for var in ("v0_uncached", "v0_cache_text", "v0_cache_text_disadj"):
        if var in paths:
            pairs.append(("v0", var))
    for var in ("v0_cache_text", "v0_cache_text_disadj"):
        if "v0_uncached" in paths and var in paths:
            pairs.append(("v0_uncached", var))
    for baseline, variant in pairs:
        c = arrays[baseline]["scores"][:, primary_col]
        t = arrays[variant]["scores"][:, primary_col]
        boot = analysis.paired_bootstrap(c, t, gt, offsets, BOOTSTRAP_REPLICATES, SEED)
        compare_videos(
            destination / baseline / "video_errors.csv",
            destination / variant / "video_errors.csv",
            destination / f"{variant}_vs_{baseline}_paired_video_errors.csv",
        )
        before, after = metrics[baseline][replay_field], metrics[variant][replay_field]
        low, high = boot.get(ci_field) or (None, None)
        rows.append({
            "dataset": prefix,
            "metric": replay_field,
            "reference": baseline,
            "variant": variant,
            "reference_pct": 100.0 * before,
            "variant_pct": 100.0 * after,
            "delta_pp": 100.0 * (after - before),
            "ci95_low_pp": low,
            "ci95_high_pp": high,
        })
    return rows, metrics


def run_both():
    if RUN_MODE not in {"smoke", "full"}:
        raise ValueError("RUN_MODE must be 'smoke' or 'full'.")
    if not DATASETS or len(set(DATASETS)) != len(DATASETS) or set(DATASETS) - {"ucf", "xd"}:
        raise ValueError("DATASETS must be a non-empty subset of ('ucf', 'xd').")
    started = time.perf_counter()
    root = WORK / "vadclip_v32"
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run_", dir=root))
    scripts = output / "runtime_scripts"
    scripts.mkdir()
    sys.path.insert(0, str(scripts))
    for name, source in SOURCES.items():
        (scripts / name).write_text(source, encoding="utf-8")
    analysis_spec = importlib.util.spec_from_file_location("analysis", scripts / "analysis.py")
    analysis = importlib.util.module_from_spec(analysis_spec)
    analysis_spec.loader.exec_module(analysis)

    src_repo = WORK / "VadCLIP_source"
    shared = {
        "INPUT": INPUT,
        "WORK": WORK,
        "SRC_REPO": src_repo,
        "CLIP_WEIGHTS": CLIP_WEIGHTS,
        "LATENCY_WARMUP": LATENCY_WARMUP,
        "LATENCY_REPEATS": LATENCY_REPEATS,
        "SMOKE_ONLY": RUN_MODE == "smoke",
    }
    jobs = {
        "ucf": (
            UCF_RUNNER,
            CHECKPOINTS["ucf"],
            {"DATA_ROOT": DATA_ROOTS["ucf"], "FEATURE_ZIP": FEATURE_ZIPS["ucf"]},
        ),
        "xd": (
            XD_RUNNER,
            CHECKPOINTS["xd"],
            {
                "DATA_ROOT": DATA_ROOTS["xd"],
                "FEATURE_ZIP": FEATURE_ZIPS["xd"],
                "REFERENCE_MANIFEST": None,
                "REQUIRE_PACK_MANIFEST": True,
                "RUN_MODE": RUN_MODE,
            },
        ),
    }
    experiment = {
        "version": "v32",
        "recipe": "lossless_v0_inference_cache_step1",
        "mode": RUN_MODE,
        "seed": SEED,
        "bootstrap": BOOTSTRAP_REPLICATES,
        "v32_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in V32_CONFIG.items()},
        "source_sha256": {
            name: hashlib.sha256(src.encode()).hexdigest()
            for name, src in {
                **SOURCES,
                "v32_runner": V32_RUNNER,
                "ucf": UCF_RUNNER,
                "xd": XD_RUNNER,
            }.items()
        },
    }
    results, rows, cache_tables = {}, [], []
    print("Output:", output, flush=True)
    for prefix in DATASETS:
        runner, checkpoint_override, config = jobs[prefix]
        entry = results[prefix] = {"status": "running", "reports": {}}
        bench_output = output / prefix / "cache_benchmark"
        paths = {}
        try:
            checkpoint = resolve_checkpoint(prefix, checkpoint_override, output / prefix / "v0_input")
            evaluation = {**shared, **config, "CHECKPOINT": checkpoint}
            dest_v0 = output / prefix / "v0"
            run_dataset(
                f"{prefix}_v0",
                runner,
                {
                    **evaluation,
                    "OUTPUT": dest_v0,
                    "VARIANT": "v0",
                    "HEAD_PATH": None,
                    "STRENGTH": 0.0,
                    "USE_TEMPORAL": False,
                },
                scripts,
            )
            paths["v0"] = report_path(dest_v0)
            entry["reports"]["v0"] = paths["v0"].relative_to(output).as_posix()

            run_dataset(
                f"{prefix}_v32",
                V32_RUNNER,
                {
                    **shared,
                    "OUTPUT": bench_output,
                    "OUT_ROOT": output / prefix,
                    "PREFIX": prefix,
                    "DATA_ROOT": DATA_ROOTS[prefix],
                    "FEATURE_ZIP": FEATURE_ZIPS[prefix],
                    "V0_PATH": checkpoint,
                    "V0_SHA256": V0_CHECKPOINT_SHA[prefix],
                    "V0_RUN_JSON": paths["v0"],
                    "RUN_MODE": RUN_MODE,
                    "SEED": SEED,
                    "V32_CONFIG": V32_CONFIG,
                },
                scripts,
            )
            bench_sum = json.loads(
                (bench_output / "cache_benchmark_summary.json").read_text(encoding="utf-8")
            )
            entry["cache_benchmark"] = (
                bench_output / "cache_benchmark_summary.json"
            ).relative_to(output).as_posix()
            cache_tables.extend(bench_sum["benchmark_rows"])
            for vname, rel in bench_sum["reports"].items():
                paths[vname] = output / prefix / rel
                entry["reports"][vname] = paths[vname].relative_to(output).as_posix()

            if RUN_MODE == "full":
                metrics, coverage = compare_variants(prefix, paths, analysis)
                entry["diagnostics"] = coverage
                rows.extend(metrics)
            entry["status"] = "ok"
        except (OSError, ValueError, KeyError, RuntimeError, ArithmeticError, AssertionError) as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            print(prefix, entry["error"], flush=True)
        finally:
            (output / "summary.json").write_text(
                json.dumps(
                    {
                        **experiment,
                        "runs": results,
                        "metrics": rows,
                        "elapsed_seconds": time.perf_counter() - started,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    if cache_tables:
        with (output / "step1_lossless_cache_summary.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as fh:
            writer = csv.DictWriter(fh, fieldnames=list(cache_tables[0].keys()))
            writer.writeheader()
            writer.writerows(cache_tables)

    if rows:
        with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        report = comparison_report(rows)
        (output / "comparison.md").write_text(report + "\\n", encoding="utf-8")
        print(report, flush=True)

    latency_spec = importlib.util.spec_from_file_location(
        "latency_results", scripts / "latency_inference.py"
    )
    latency_module = importlib.util.module_from_spec(latency_spec)
    latency_spec.loader.exec_module(latency_module)
    latency_module.collect_latency(output)
    report_spec = importlib.util.spec_from_file_location(
        "benchmark_reporting", scripts / "benchmark_reporting.py"
    )
    reporting = importlib.util.module_from_spec(report_spec)
    report_spec.loader.exec_module(reporting)
    reporting.collect_reports(output)

    from IPython.display import FileLink, display

    tag = "_".join(DATASETS)
    archive = WORK / f"V32_{output.name}_{tag}_{RUN_MODE}.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=4) as handle:
        for path in sorted(output.rglob("*")):
            if path.is_file() and (
                path.suffix in {".json", ".csv", ".md", ".log", ".py"}
                or (INCLUDE_PREDICTIONS and path.name == "predictions.npz")
            ):
                handle.write(path, path.relative_to(output))
    print("Download:", archive, flush=True)
    display(FileLink(archive.name))
    if any(entry["status"] != "ok" for entry in results.values()):
        raise RuntimeError("Incomplete V32 run. Inspect summary.json and console logs.")
    return [archive]


RESULT_ZIP = run_both()
'''


def build():
    nb = json.loads((VERSIONS / "V31.ipynb").read_bytes())
    cells = nb["cells"][:4]
    nb["cells"] = cells
    scope = {}
    exec("".join(cells[2]["source"]), scope)

    sources = {
        k: scope["SOURCES"][k]
        for k in (
            "v7_windows.py",
            "head.py",
            "analysis.py",
            "latency_inference.py",
            "benchmark_reporting.py",
            "replay.py",
        )
    }
    sources["lossless_cache.py"] = (HERE / "lossless_cache.py").read_text(encoding="utf-8")
    sources["pipeline_profiler.py"] = (
        ROOT / "versions/_dev/common/clip_vad/pipeline_profiler.py"
    ).read_text(encoding="utf-8")
    sources["fusion_head.py"] = sources["head.py"]

    ucf_base = scope["UCF_RUNNER"]
    xd_base = scope["XD_RUNNER"]
    payload = (
        f"SOURCES = {sources!r}\n"
        f"V32_RUNNER = {V32_RUNNER!r}\n"
        f"UCF_RUNNER = {ucf_base!r}\n"
        f"XD_RUNNER = {xd_base!r}\n"
    )
    for label, src in {
        **sources,
        "v32_runner": V32_RUNNER,
        "ucf": ucf_base,
        "xd": xd_base,
        "driver": DRIVER,
    }.items():
        compile(src, label, "exec")
    for idx, (cell, src) in enumerate(zip(cells, (INTRO, CONFIG, payload, DRIVER), strict=True)):
        cell.update(id=f"v32-{idx}", source=src.splitlines(keepends=True))
        if idx:
            compile(src, f"V32 cell {idx}", "exec")
            cell.update(outputs=[], execution_count=None)
    target = VERSIONS / "V32.ipynb"
    target.write_bytes((json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode())
    print(target.name)


if __name__ == "__main__":
    build()
