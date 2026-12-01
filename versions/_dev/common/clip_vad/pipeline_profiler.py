"""Shared per-stage latency profiler, sample transformation tracer, and characteristic audit.

Mandatory diagnostic contract for V31+ versions:
1. Stage-by-stage GPU/CPU timing breakdown (with uncached vs cached text encoder verification).
2. Per-sample internal representation tracing (raw CLIP -> adapters -> temporal -> adj4/disAdj GCN
   -> linear/kinetic -> static vs visual-fused text alignment -> logits -> probabilities) measuring
   leak-free FG vs AbnBG separability at every layer to pinpoint where failures originate.
3. Full-dataset characteristic aggregation (label, length, fg_density, short_event, source,
   saturation) + stage_evidence.csv + ERROR_ANALYSIS.md.
"""

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, softmax
from sklearn.metrics import average_precision_score, roc_auc_score

STRIDE = 16
THRESHOLD = 0.5

TRACE_COLUMNS = (
    "dataset",
    "variant",
    "video_id",
    "label",
    "steps",
    "fg_ratio",
    "stage",
    "stage_kind",
    "separability_auc",
    "fg_abg_centroid_cos",
    "fg_abg_centroid_l2",
    "tensor_rms",
    "fg_med",
    "abg_med",
    "fg_abg_gap",
    "abg_fpr_at_0_5",
)

ATTRIBUTION_COLUMNS = (
    "dataset",
    "variant",
    "video_id",
    "label",
    "steps",
    "fg_ratio",
    "raw_clip_sep_auc",
    "after_temporal_sep_auc",
    "after_adj4_sep_auc",
    "after_disadj_sep_auc",
    "after_linear_sep_auc",
    "static_text_auc",
    "fused_text_auc",
    "final_primary_auc",
    "abg_fpr_at_0_5",
    "largest_drop_transition",
    "largest_drop_delta_auc",
    "attributed_failure_stage",
)

STAGE_EVIDENCE_COLUMNS = (
    "dataset",
    "variant",
    "video_id",
    "label",
    "steps",
    "fg_ratio",
    "observed_stage",
    "probability_auc",
    "raw_auc",
    "fp_frames_at_0_5",
    "fn_frames_at_0_5",
    "abg_pos_frac",
)

CHARACTERISTIC_COLUMNS = (
    "dataset",
    "variant",
    "characteristic",
    "value",
    "video_count",
    "eligible_within_auc_videos",
    "macro_within_auc",
    "pooled_auc",
    "pooled_ap",
    "median_video_fg_logit",
    "median_video_abg_logit",
    "fp_frames_at_0_5",
    "fn_frames_at_0_5",
    "event_recall_at_0_5",
    "background_fpr_at_0_5",
    "note",
)


def _write_csv(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        cols = list(columns) if columns else ["empty"]
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            csv.DictWriter(handle, fieldnames=cols).writeheader()
        return
    cols = list(columns) if columns else list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def _fmt_pct1(val):
    return "N/A" if val is None else f"{100.0 * float(val):.1f}%"


def _fmt_pct2(val):
    return "N/A" if val is None else f"{100.0 * float(val):.2f}%"


def load_attribution_csv(path):
    """Read stage_error_attribution.csv back with typed numeric/None fields."""
    path = Path(path)
    if not path.is_file():
        return []
    float_cols = {
        "fg_ratio",
        "raw_clip_sep_auc",
        "after_temporal_sep_auc",
        "after_adj4_sep_auc",
        "after_disadj_sep_auc",
        "after_linear_sep_auc",
        "static_text_auc",
        "fused_text_auc",
        "final_primary_auc",
        "abg_fpr_at_0_5",
        "largest_drop_delta_auc",
    }
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for raw in csv.DictReader(handle):
            rec = dict(raw)
            if rec.get("steps") not in (None, ""):
                rec["steps"] = int(float(rec["steps"]))
            for col in float_cols:
                val = rec.get(col)
                rec[col] = None if val in (None, "") else float(val)
            rows.append(rec)
    return rows


def _sync_timer_start(device):
    if device.type == "cuda":
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev
    return time.perf_counter()


def _sync_timer_stop(start_token, device):
    if device.type == "cuda":
        end_ev = torch.cuda.Event(enable_timing=True)
        end_ev.record()
        torch.cuda.synchronize(device)
        return float(start_token.elapsed_time(end_ev))
    return float((time.perf_counter() - start_token) * 1000.0)


def _select_stratified_indices(rows_meta, limit):
    """Select deterministic stratified indices spanning short/median/long videos."""
    n = len(rows_meta)
    if n <= limit:
        return list(range(n))
    steps = np.array([int(r["steps"]) for r in rows_meta], dtype=np.int64)
    order = np.argsort(steps, kind="stable")
    picks = np.linspace(0, n - 1, limit, dtype=np.int64)
    return sorted({int(order[p]) for p in picks})


def profile_stage_latency(
    model,
    test_bundle,
    prompt_text,
    device,
    out_dir,
    dataset,
    variant,
    maxlen=256,
    sample_limit=32,
    warmup=3,
    repeats=3,
):
    """Measure synchronized per-stage latency (ms/video) and cached-text parity."""
    device = torch.device(device)
    rows_meta, test_feats = test_bundle
    n_limit = max(1, int(sample_limit))
    n_warmup = max(0, int(warmup))
    n_repeats = max(1, int(repeats))
    indices = _select_stratified_indices(rows_meta, n_limit)
    model.eval()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_names = (
        "h2d_and_window_split",
        "multimodal_adapters",
        "mota_salience",
        "local_temporal_transformer",
        "semantic_graph_adj4_gcn",
        "distance_graph_disadj_gcn",
        "linear_and_kinetic",
        "branch_c_head",
        "text_encoder_uncached",
        "text_encoder_cached",
        "branch_a_fusion_and_align",
        "d2h_and_stitch",
    )

    def _run_one(clip_np, mot_np, aud_np, use_text_cache=False):
        t_len = int(len(clip_np))
        m_in = mot_np if getattr(model, "use_motion", False) else None
        a_in = aud_np if getattr(model, "use_audio", False) else None
        timings = {}

        t0 = _sync_timer_start(device)
        c_win, lens_np = model.split_windows(clip_np, maxlen)
        m_win = model.split_windows(m_in, maxlen)[0] if m_in is not None else None
        a_win = model.split_windows(a_in, maxlen)[0] if a_in is not None else None
        c_t = torch.as_tensor(c_win, device=device, dtype=torch.float32)
        m_t = (
            torch.as_tensor(m_win, device=device, dtype=torch.float32)
            if m_win is not None
            else None
        )
        a_t = (
            torch.as_tensor(a_win, device=device, dtype=torch.float32)
            if a_win is not None
            else None
        )
        lens_t = torch.as_tensor(lens_np, device=device, dtype=torch.long)
        timings["h2d_and_window_split"] = _sync_timer_stop(t0, device)

        out = model.forward_profiled(
            c_t,
            prompt_text,
            lens_t,
            motion=m_t,
            audio=a_t,
            use_text_cache=use_text_cache,
            timer_start=_sync_timer_start,
            timer_stop=_sync_timer_stop,
        )
        timings.update(out["timings"])

        t_end = _sync_timer_start(device)
        raw_c = out["logits1"].reshape(-1)[:t_len].float().cpu().numpy()
        raw_a = out["logits2"].reshape(-1, out["logits2"].shape[-1])[:t_len].float().cpu().numpy()
        timings["d2h_and_stitch"] = _sync_timer_stop(t_end, device)
        return timings, raw_c, raw_a

    # Warm up on first video (uncached and cached) without recording.
    model.clear_text_cache()
    with torch.inference_mode():
        if indices:
            c0, m0, a0 = test_feats[indices[0]]
            for _ in range(n_warmup):
                _run_one(c0, m0, a0, use_text_cache=False)
            model.cache_text_features(prompt_text)
            for _ in range(n_warmup):
                _run_one(c0, m0, a0, use_text_cache=True)

    per_stage_video_meds = {k: [] for k in stage_names}
    total_uncached_meds = []
    total_cached_meds = []
    measured_cached_meds = []
    max_logit_diff = 0.0

    try:
        with torch.inference_mode():
            for idx in indices:
                c_np, m_np, a_np = test_feats[idx]
                rep_unc = {k: [] for k in stage_names}
                rep_cac_txt = []
                rep_cac_tot = []
                first_c_u, first_a_u = None, None
                first_c_c, first_a_c = None, None

                model.clear_text_cache()
                for r in range(n_repeats):
                    tm_u, cu, au = _run_one(c_np, m_np, a_np, use_text_cache=False)
                    if r == 0:
                        first_c_u, first_a_u = cu, au
                    for k in stage_names:
                        if k != "text_encoder_cached":
                            rep_unc[k].append(float(tm_u.get(k, 0.0)))

                model.cache_text_features(prompt_text)
                for r in range(n_repeats):
                    tm_c, cc, ac = _run_one(c_np, m_np, a_np, use_text_cache=True)
                    if r == 0:
                        first_c_c, first_a_c = cc, ac
                    rep_cac_txt.append(float(tm_c.get("text_encoder_cached", 0.0)))
                    rep_cac_tot.append(
                        sum(float(tm_c.get(k, 0.0)) for k in stage_names if k != "text_encoder_uncached")
                    )

                diff_c = float(np.max(np.abs(first_c_u - first_c_c)))
                diff_a = float(np.max(np.abs(first_a_u - first_a_c)))
                max_logit_diff = max(max_logit_diff, diff_c, diff_a)

                tot_u = 0.0
                tot_c = 0.0
                for k in stage_names:
                    src = rep_cac_txt if k == "text_encoder_cached" else rep_unc[k]
                    val = float(np.median(src))
                    per_stage_video_meds[k].append(val)
                    if k != "text_encoder_cached":
                        tot_u += val
                    if k != "text_encoder_uncached":
                        tot_c += val
                total_uncached_meds.append(tot_u)
                total_cached_meds.append(tot_c)
                measured_cached_meds.append(float(np.median(rep_cac_tot)))
    finally:
        model.clear_text_cache()

    mean_unc = float(np.mean(total_uncached_meds)) if total_uncached_meds else 0.0
    mean_cac = float(np.mean(total_cached_meds)) if total_cached_meds else 0.0
    mean_cac_direct = float(np.mean(measured_cached_meds)) if measured_cached_meds else 0.0
    speedup_pct = 100.0 * (mean_unc - mean_cac) / max(mean_unc, 1e-9)

    rows = []
    for k in stage_names:
        arr = np.asarray(per_stage_video_meds[k], dtype=np.float64)
        mean_v = float(arr.mean()) if len(arr) else 0.0
        pct_unc = (100.0 * mean_v / max(mean_unc, 1e-9)) if k != "text_encoder_cached" else 0.0
        pct_cac = (100.0 * mean_v / max(mean_cac, 1e-9)) if k != "text_encoder_uncached" else 0.0
        rows.append({
            "dataset": dataset,
            "variant": variant,
            "stage": k,
            "mean_ms": mean_v,
            "median_ms": float(np.median(arr)) if len(arr) else 0.0,
            "p95_ms": float(np.percentile(arr, 95)) if len(arr) else 0.0,
            "pct_of_uncached_total": pct_unc,
            "pct_of_cached_total": pct_cac,
        })
    _write_csv(out_dir / "stage_latency_breakdown.csv", rows)

    summary = {
        "dataset": dataset,
        "variant": variant,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "sample_video_count": len(indices),
        "warmup": n_warmup,
        "repeats": n_repeats,
        "mean_total_uncached_ms": mean_unc,
        "mean_total_cached_ms": mean_cac,
        "mean_measured_cached_total_ms": mean_cac_direct,
        "text_cache_latency_reduction_pct": speedup_pct,
        "cached_vs_uncached_max_logit_diff": max_logit_diff,
        "scope_note": (
            "Feature-to-logit stage breakdown including H2D/windowing and D2H; "
            "excludes raw video decode and CLIP/I3D/VGGish feature extraction."
        ),
        "stages": {r["stage"]: r for r in rows},
    }
    (out_dir / "stage_latency_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def _loo_centroid_separability(feat_np, fg_mask):
    """Compute leak-free LOO cosine centroid ROC-AUC and centroid cosine/L2 for FG vs AbnBG."""
    x = np.asarray(feat_np, dtype=np.float64)
    n = len(x)
    fg = np.asarray(fg_mask, dtype=bool)
    bg = ~fg
    n_fg = int(fg.sum())
    n_bg = int(bg.sum())
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    if n_fg < 2 or n_bg < 2:
        return None, None, None, rms

    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    u = x / np.maximum(norms, 1e-8)

    sum_fg = u[fg].sum(axis=0)
    sum_bg = u[bg].sum(axis=0)
    c_fg = sum_fg / np.maximum(np.linalg.norm(sum_fg), 1e-8)
    c_bg = sum_bg / np.maximum(np.linalg.norm(sum_bg), 1e-8)
    cent_cos = float(np.clip(np.dot(c_fg, c_bg), -1.0, 1.0))
    cent_l2 = float(np.sqrt(max(0.0, 2.0 * (1.0 - cent_cos))))

    # Leave-one-out cosine margin: cos(u_i, c_fg^{-i}) - cos(u_i, c_bg^{-i})
    loo_scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        sf = sum_fg - u[i] if fg[i] else sum_fg
        sb = sum_bg - u[i] if bg[i] else sum_bg
        cf = sf / max(float(np.linalg.norm(sf)), 1e-8)
        cb = sb / max(float(np.linalg.norm(sb)), 1e-8)
        loo_scores[i] = float(np.dot(u[i], cf) - np.dot(u[i], cb))
    sep_auc = float(roc_auc_score(fg.astype(np.int64), loo_scores))
    return sep_auc, cent_cos, cent_l2, rms


def _select_trace_videos(rows_meta, gt, normal_label, raw_primary_scores, max_videos=30):
    """Select worst abnormal videos + per-class representatives that have both FG and AbnBG."""
    offsets = np.cumsum([0] + [int(r["steps"]) for r in rows_meta])
    candidates = []
    for i, row in enumerate(rows_meta):
        if row["label"] == normal_label:
            continue
        s0, s1 = int(offsets[i]), int(offsets[i + 1])
        gt_snip = gt[s0 * STRIDE : s1 * STRIDE].reshape(s1 - s0, STRIDE).max(axis=1)
        n_fg = int((gt_snip == 1).sum())
        n_bg = int((gt_snip == 0).sum())
        if n_fg < 2 or n_bg < 2:
            continue
        sc = raw_primary_scores[s0:s1]
        w_auc = float(roc_auc_score(gt_snip, sc))
        candidates.append((w_auc, i, row["label"]))

    if not candidates:
        return []
    candidates.sort(key=lambda item: item[0])  # worst within-video AUC first
    chosen = []
    seen = set()
    # 1. Include worst video from each anomaly class first for broad class coverage.
    by_cls = {}
    for _, idx, lbl in candidates:
        by_cls.setdefault(lbl, idx)
    for idx in by_cls.values():
        if idx not in seen and len(chosen) < max_videos:
            chosen.append(idx)
            seen.add(idx)
    # 2. Fill remainder with overall worst videos.
    for _, idx, _ in candidates:
        if idx not in seen and len(chosen) < max_videos:
            chosen.append(idx)
            seen.add(idx)
    return chosen


def trace_sample_transformations(
    model,
    test_bundle,
    prompt_text,
    gt,
    raw_primary_scores,
    device,
    out_dir,
    dataset,
    variant,
    normal_label,
    primary_branch,
    maxlen=256,
    max_videos=30,
):
    """Trace FG vs AbnBG separability across every internal pipeline stage for selected videos."""
    device = torch.device(device)
    rows_meta, test_feats = test_bundle
    offsets = np.cumsum([0] + [int(r["steps"]) for r in rows_meta])
    selected = _select_trace_videos(
        rows_meta, gt, normal_label, raw_primary_scores, max_videos=int(max_videos)
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    model.cache_text_features(prompt_text)

    feature_stage_order = (
        "0_raw_clip",
        "1_after_adapters",
        "2_after_temporal",
        "3a_after_adj4_gcn",
        "3b_after_disadj_gcn",
        "4_after_linear_kinetic",
    )
    score_stage_order = (
        "5_logits1_branch_c",
        "6a_static_text_margin",
        "6b_fused_text_margin",
        "7_prob_primary",
    )
    trace_rows = []
    attr_rows = []

    try:
        with torch.inference_mode():
            for idx in selected:
                row = rows_meta[idx]
                vid_id = str(row.get("id") or row.get("official_path"))
                s0, s1 = int(offsets[idx]), int(offsets[idx + 1])
                t_len = s1 - s0
                gt_seg = gt[s0 * STRIDE : s1 * STRIDE].reshape(t_len, STRIDE)
                gt_snip = gt_seg.max(axis=1).astype(bool)
                fg_ratio = float(gt_snip.mean())
                c_np, m_np, a_np = test_feats[idx]
                m_in = m_np if getattr(model, "use_motion", False) else None
                a_in = a_np if getattr(model, "use_audio", False) else None

                snaps = model.collect_video_stage_snapshots(
                    c_np,
                    prompt_text,
                    device,
                    maxlen=maxlen,
                    motion_arr=m_in,
                    audio_arr=a_in,
                )
                per_stage_sep = {}
                for st_name in feature_stage_order:
                    arr = snaps[st_name]
                    sep_auc, c_cos, c_l2, rms = _loo_centroid_separability(arr, gt_snip)
                    per_stage_sep[st_name] = sep_auc
                    trace_rows.append({
                        "dataset": dataset,
                        "variant": variant,
                        "video_id": vid_id,
                        "label": row["label"],
                        "steps": t_len,
                        "fg_ratio": fg_ratio,
                        "stage": st_name,
                        "stage_kind": "feature",
                        "separability_auc": sep_auc,
                        "fg_abg_centroid_cos": c_cos,
                        "fg_abg_centroid_l2": c_l2,
                        "tensor_rms": rms,
                        "fg_med": None,
                        "abg_med": None,
                        "fg_abg_gap": None,
                        "abg_fpr_at_0_5": None,
                    })

                c_log = snaps["5_logits1_branch_c"]
                s_stat = snaps["6a_static_text_margin"]
                s_fuse = snaps["6b_fused_text_margin"]
                if primary_branch == "C":
                    p_pri = expit(c_log.astype(np.float64))
                else:
                    l2_raw = snaps["logits2_raw"].astype(np.float64)
                    p_pri = 1.0 - softmax(l2_raw, axis=-1)[:, 0]
                score_map = {
                    "5_logits1_branch_c": c_log,
                    "6a_static_text_margin": s_stat,
                    "6b_fused_text_margin": s_fuse,
                    "7_prob_primary": p_pri,
                }
                for st_name in score_stage_order:
                    sc = np.asarray(score_map[st_name], dtype=np.float64)
                    w_auc = float(roc_auc_score(gt_snip.astype(np.int64), sc))
                    fg_med = float(np.median(sc[gt_snip]))
                    abg_med = float(np.median(sc[~gt_snip]))
                    abg_fpr = (
                        float((sc[~gt_snip] >= THRESHOLD).mean())
                        if st_name == "7_prob_primary"
                        else None
                    )
                    per_stage_sep[st_name] = w_auc
                    trace_rows.append({
                        "dataset": dataset,
                        "variant": variant,
                        "video_id": vid_id,
                        "label": row["label"],
                        "steps": t_len,
                        "fg_ratio": fg_ratio,
                        "stage": st_name,
                        "stage_kind": "score",
                        "separability_auc": w_auc,
                        "fg_abg_centroid_cos": None,
                        "fg_abg_centroid_l2": None,
                        "tensor_rms": float(np.sqrt(np.mean(sc * sc))),
                        "fg_med": fg_med,
                        "abg_med": abg_med,
                        "fg_abg_gap": fg_med - abg_med,
                        "abg_fpr_at_0_5": abg_fpr,
                    })

                # Stage-error attribution: track sequential separability transitions.
                primary_raw_stage = (
                    "5_logits1_branch_c" if primary_branch == "C" else "6b_fused_text_margin"
                )
                transitions = [
                    ("1_after_adapters", "0_raw_clip"),
                    ("2_after_temporal", "1_after_adapters"),
                    ("3a_after_adj4_gcn", "2_after_temporal"),
                    ("3b_after_disadj_gcn", "2_after_temporal"),
                    ("4_after_linear_kinetic", "2_after_temporal"),
                    (primary_raw_stage, "4_after_linear_kinetic"),
                ]
                if primary_branch == "A":
                    transitions.append(("6b_fused_text_margin", "6a_static_text_margin"))
                transitions.append(("7_prob_primary", primary_raw_stage))

                worst_stage, worst_delta = "none", 0.0
                for cur_s, prev_s in transitions:
                    v_cur = per_stage_sep.get(cur_s)
                    v_prev = per_stage_sep.get(prev_s)
                    if v_cur is None or v_prev is None:
                        continue
                    delta = float(v_cur - v_prev)
                    if delta < worst_delta:
                        worst_delta = delta
                        worst_stage = f"{prev_s}->{cur_s}"

                raw_clip_sep = per_stage_sep.get("0_raw_clip") or 0.0
                final_auc = per_stage_sep.get("7_prob_primary") or 0.0
                abg_fpr_final = float((p_pri[~gt_snip] >= THRESHOLD).mean())
                if raw_clip_sep < 0.58 and final_auc < 0.70:
                    root_cat = "weak_at_raw_clip_input"
                elif worst_delta <= -0.05:
                    root_cat = f"drop_at_{worst_stage}"
                elif final_auc >= 0.75 and abg_fpr_final >= 0.35:
                    root_cat = "threshold_calibration_abg_high"
                elif final_auc < 0.70:
                    root_cat = "gradual_or_head_ranking_loss"
                else:
                    root_cat = "acceptable_within_ranking"

                attr_rows.append({
                    "dataset": dataset,
                    "variant": variant,
                    "video_id": vid_id,
                    "label": row["label"],
                    "steps": t_len,
                    "fg_ratio": fg_ratio,
                    "raw_clip_sep_auc": raw_clip_sep,
                    "after_temporal_sep_auc": per_stage_sep.get("2_after_temporal"),
                    "after_adj4_sep_auc": per_stage_sep.get("3a_after_adj4_gcn"),
                    "after_disadj_sep_auc": per_stage_sep.get("3b_after_disadj_gcn"),
                    "after_linear_sep_auc": per_stage_sep.get("4_after_linear_kinetic"),
                    "static_text_auc": per_stage_sep.get("6a_static_text_margin"),
                    "fused_text_auc": per_stage_sep.get("6b_fused_text_margin"),
                    "final_primary_auc": final_auc,
                    "abg_fpr_at_0_5": abg_fpr_final,
                    "largest_drop_transition": worst_stage,
                    "largest_drop_delta_auc": worst_delta,
                    "attributed_failure_stage": root_cat,
                })
    finally:
        model.clear_text_cache()

    _write_csv(out_dir / "sample_stage_trace.csv", trace_rows, columns=TRACE_COLUMNS)
    _write_csv(out_dir / "stage_error_attribution.csv", attr_rows, columns=ATTRIBUTION_COLUMNS)
    return trace_rows, attr_rows


def _video_source_tag(video_id, dataset):
    if dataset == "xd":
        name = Path(str(video_id).replace("\\", "/")).name
        return "YouTube" if name.startswith("v=") else "Movie"
    return "Surveillance"


def _density_bucket(is_normal, fg_ratio):
    if is_normal:
        return "normal_0pct"
    if fg_ratio <= 0.10:
        return "sparse_le_10pct"
    if fg_ratio <= 0.25:
        return "low_10_25pct"
    if fg_ratio < 0.75:
        return "mid_25_75pct"
    if fg_ratio < 0.999:
        return "dense_75_99pct"
    return "all_fg_100pct"


def generate_characteristic_report(
    data,
    dataset,
    variant,
    out_dir,
    stage_latency_summary=None,
    attr_rows=None,
    maxlen=256,
):
    """Build full-dataset characteristic_summary.csv, stage_evidence.csv, and ERROR_ANALYSIS.md."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_ucf = dataset == "ucf"
    norm_lbl = "Normal" if is_ucf else "A"
    ids = data["video_id" if is_ucf else "official_path"].astype(str)
    labels = data["video_label"].astype(str)
    offsets = data["snippet_offsets"].astype(np.int64)
    gt = data["frame_gt"].astype(np.int64)
    col = 0 if is_ucf else 1
    probs = data["scores"][:, col].astype(np.float64)
    if is_ucf:
        raw_z = data["C_logits"].astype(np.float64)
    else:
        a = data["A_logits"].astype(np.float64)
        raw_z = np.logaddexp.reduce(a[:, 1:], axis=1) - a[:, 0]

    attr_by_vid = {str(r["video_id"]): r for r in (attr_rows or [])}
    vid_records = []
    stage_ev_rows = []
    for i, (vid, lbl) in enumerate(zip(ids, labels, strict=True)):
        s0, s1 = int(offsets[i]), int(offsets[i + 1])
        steps = s1 - s0
        is_norm = lbl == norm_lbl
        gt_f = gt[s0 * STRIDE : s1 * STRIDE]
        gt_s = gt_f.reshape(steps, STRIDE).max(axis=1).astype(bool)
        p_s = probs[s0:s1]
        z_s = raw_z[s0:s1]
        p_f = np.repeat(p_s, STRIDE)
        z_f = np.repeat(z_s, STRIDE)
        fg_frames = int(gt_f.sum())
        bg_frames = int(len(gt_f) - fg_frames)
        fg_ratio = float(fg_frames / max(1, len(gt_f)))
        fp_f = int(((p_f >= THRESHOLD) & (gt_f == 0)).sum())
        fn_f = int(((p_f < THRESHOLD) & (gt_f == 1)).sum())

        prob_auc, raw_auc = None, None
        if not is_norm and fg_frames > 0 and bg_frames > 0:
            prob_auc = float(roc_auc_score(gt_f, p_f))
            raw_auc = float(roc_auc_score(gt_f, z_f))
        fg_med = float(np.median(z_s[gt_s])) if gt_s.any() else None
        abg_med = float(np.median(z_s[~gt_s])) if (~gt_s).any() else None
        has_abg = (not is_norm) and bool((~gt_s).any())
        abg_pos_frac = float((z_s[~gt_s] > 0.0).mean()) if has_abg else 0.0

        # Unified stage evidence: combine internal trace attribution + tail checks.
        vid_stem = Path(str(vid).replace("\\", "/")).stem
        attr = attr_by_vid.get(vid) or attr_by_vid.get(vid_stem)
        if attr is not None:
            obs_stage = attr["attributed_failure_stage"]
        elif prob_auc is not None and raw_auc is not None and (raw_auc - prob_auc) > 0.005:
            obs_stage = "probability_rounding"
        elif prob_auc is not None and prob_auc < 0.70:
            obs_stage = "raw_output_ranking"
        elif fp_f > 0 or fn_f > 0:
            obs_stage = "fixed_threshold_decision"
        else:
            obs_stage = "clean"

        stage_ev_rows.append({
            "dataset": dataset,
            "variant": variant,
            "video_id": vid,
            "label": lbl,
            "steps": steps,
            "fg_ratio": fg_ratio,
            "observed_stage": obs_stage,
            "probability_auc": prob_auc,
            "raw_auc": raw_auc,
            "fp_frames_at_0_5": fp_f,
            "fn_frames_at_0_5": fn_f,
            "abg_pos_frac": abg_pos_frac,
        })
        short_tag = (
            "normal"
            if is_norm
            else ("short_le_64f" if fg_frames <= 64 else "long_gt_64f")
        )
        abg_sat_tag = (
            "normal"
            if is_norm
            else ("abg_ge_50pct_pos" if abg_pos_frac >= 0.5 else "abg_lt_50pct_pos")
        )
        vid_records.append({
            "idx": i,
            "video_id": vid,
            "label": lbl,
            "is_norm": is_norm,
            "steps": steps,
            "s0": s0,
            "s1": s1,
            "fg_frames": fg_frames,
            "bg_frames": bg_frames,
            "fp_frames": fp_f,
            "fn_frames": fn_f,
            "prob_auc": prob_auc,
            "fg_med": fg_med,
            "abg_med": abg_med,
            "length_bucket": "one_block_le_256" if steps <= maxlen else "multi_block_gt_256",
            "fg_density": _density_bucket(is_norm, fg_ratio),
            "short_event": short_tag,
            "source": _video_source_tag(vid, dataset),
            "abg_saturation": abg_sat_tag,
        })

    _write_csv(out_dir / "stage_evidence.csv", stage_ev_rows, columns=STAGE_EVIDENCE_COLUMNS)

    # Aggregate characteristic_summary.csv across all descriptive dimensions.
    char_rows = []
    dims = ("label", "length_bucket", "fg_density", "short_event", "source", "abg_saturation")
    for dim in dims:
        grouped = {}
        for rec in vid_records:
            grouped.setdefault(rec[dim], []).append(rec)
        for val, recs in sorted(grouped.items()):
            elig = [r["prob_auc"] for r in recs if r["prob_auc"] is not None]
            fg_m = [r["fg_med"] for r in recs if r["fg_med"] is not None]
            abg_m = [r["abg_med"] for r in recs if r["abg_med"] is not None]
            tot_fg = sum(r["fg_frames"] for r in recs)
            tot_bg = sum(r["bg_frames"] for r in recs)
            tot_fp = sum(r["fp_frames"] for r in recs)
            tot_fn = sum(r["fn_frames"] for r in recs)
            g_gt = np.concatenate([gt[r["s0"] * STRIDE : r["s1"] * STRIDE] for r in recs])
            g_sc = np.concatenate([np.repeat(probs[r["s0"] : r["s1"]], STRIDE) for r in recs])
            has_both = len(np.unique(g_gt)) == 2
            pooled_auc = float(roc_auc_score(g_gt, g_sc)) if has_both else None
            pooled_ap = float(average_precision_score(g_gt, g_sc)) if has_both else None
            char_rows.append({
                "dataset": dataset,
                "variant": variant,
                "characteristic": dim,
                "value": val,
                "video_count": len(recs),
                "eligible_within_auc_videos": len(elig),
                "macro_within_auc": float(np.mean(elig)) if elig else None,
                "pooled_auc": pooled_auc,
                "pooled_ap": pooled_ap,
                "median_video_fg_logit": float(np.median(fg_m)) if fg_m else None,
                "median_video_abg_logit": float(np.median(abg_m)) if abg_m else None,
                "fp_frames_at_0_5": tot_fp,
                "fn_frames_at_0_5": tot_fn,
                "event_recall_at_0_5": (tot_fg - tot_fn) / tot_fg if tot_fg > 0 else None,
                "background_fpr_at_0_5": tot_fp / tot_bg if tot_bg > 0 else None,
                "note": "descriptive subgroup association; official test exploratory",
            })
    _write_csv(out_dir / "characteristic_summary.csv", char_rows, columns=CHARACTERISTIC_COLUMNS)

    # Render concise human-readable ERROR_ANALYSIS.md for advisor review.
    lines = [
        f"# Pipeline Stage & Error Analysis — {dataset.upper()} / {variant}",
        "",
        "> Post-hoc descriptive audit on official test predictions (exploratory; never used for "
        "training or checkpoint selection). Raw-video decode and visual feature extraction are "
        "excluded from feature-to-logit latency.",
        "",
    ]
    if stage_latency_summary is not None:
        mean_u = stage_latency_summary["mean_total_uncached_ms"]
        mean_c = stage_latency_summary["mean_total_cached_ms"]
        red_pct = stage_latency_summary["text_cache_latency_reduction_pct"]
        max_diff = stage_latency_summary["cached_vs_uncached_max_logit_diff"]
        lines.extend([
            "## 1. Stage-by-Stage Latency Breakdown (ms/video)",
            "",
            f"- **Total uncached**: `{mean_u:.3f} ms/video`",
            f"- **Total with cached text_features_ori**: `{mean_c:.3f} ms/video` "
            f"(`-{red_pct:.1f}%`, max logit diff=`{max_diff:.2e}`)",
            "",
            "| Stage | Mean (ms) | Median (ms) | P95 (ms) | % Uncached | % Cached |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for st_info in stage_latency_summary["stages"].values():
            lines.append(
                f"| {st_info['stage']} | {st_info['mean_ms']:.3f} | "
                f"{st_info['median_ms']:.3f} | {st_info['p95_ms']:.3f} | "
                f"{st_info['pct_of_uncached_total']:.1f}% | "
                f"{st_info['pct_of_cached_total']:.1f}% |"
            )
        lines.append("")

    if attr_rows:
        lines.extend([
            "## 2. Per-Sample Internal Layer Error Attribution (Worst / Representative Videos)",
            "",
            "| Video | Label | Raw CLIP Sep | Temporal | Adj4 GCN | DisAdj GCN | "
            "Linear/Kin | Final AUC | Largest Drop | Attribution |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ])
        for ar in attr_rows[:15]:
            drop_str = f"{ar['largest_drop_transition']} ({100.0 * ar['largest_drop_delta_auc']:+.1f}pp)"
            lines.append(
                f"| {ar['video_id']} | {ar['label']} | {_fmt_pct1(ar['raw_clip_sep_auc'])} | "
                f"{_fmt_pct1(ar['after_temporal_sep_auc'])} | {_fmt_pct1(ar['after_adj4_sep_auc'])} | "
                f"{_fmt_pct1(ar['after_disadj_sep_auc'])} | {_fmt_pct1(ar['after_linear_sep_auc'])} | "
                f"{_fmt_pct1(ar['final_primary_auc'])} | {drop_str} | "
                f"{ar['attributed_failure_stage']} |"
            )
        lines.append("")

    lines.extend([
        "## 3. Characteristic Error Summary (Full Test Set)",
        "",
        "| Dimension | Group | Videos | Macro Within-AUC | Pooled AUC | Pooled AP | "
        "BG FPR@0.5 | Recall@0.5 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cr in char_rows:
        if cr["characteristic"] == "label":
            continue
        lines.append(
            f"| {cr['characteristic']} | {cr['value']} | {cr['video_count']} | "
            f"{_fmt_pct2(cr['macro_within_auc'])} | {_fmt_pct2(cr['pooled_auc'])} | "
            f"{_fmt_pct2(cr['pooled_ap'])} | {_fmt_pct2(cr['background_fpr_at_0_5'])} | "
            f"{_fmt_pct2(cr['event_recall_at_0_5'])} |"
        )
    lines.append("")
    (out_dir / "ERROR_ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")
    return char_rows, stage_ev_rows
