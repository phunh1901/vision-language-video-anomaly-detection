"""Lossless eval-time caching (text_features_ori + DistanceAdj) for V0 CLIPVAD."""

import time
from collections import OrderedDict

import numpy as np
import torch
from scipy.special import expit, softmax
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

DATASET_SPECS = {
    "ucf": {
        "name": "UCF-Crime",
        "classes": (
            "Normal",
            "Abuse",
            "Arrest",
            "Arson",
            "Assault",
            "Burglary",
            "Explosion",
            "Fighting",
            "RoadAccidents",
            "Robbery",
            "Shooting",
            "Shoplifting",
            "Stealing",
            "Vandalism",
        ),
        "label_map": OrderedDict([
            ("Normal", "normal"),
            ("Abuse", "abuse"),
            ("Arrest", "arrest"),
            ("Arson", "arson"),
            ("Assault", "assault"),
            ("Burglary", "burglary"),
            ("Explosion", "explosion"),
            ("Fighting", "fighting"),
            ("RoadAccidents", "roadAccidents"),
            ("Robbery", "robbery"),
            ("Shooting", "shooting"),
            ("Shoplifting", "shoplifting"),
            ("Stealing", "stealing"),
            ("Vandalism", "vandalism"),
        ]),
        "normal_label": "Normal",
        "primary_branch": "C",
        "primary_metric": "roc_auc",
        "gt_file": "gt_ucf.npy",
        "visual_length": 256,
        "visual_width": 512,
        "visual_head": 1,
        "visual_layers": 2,
        "attn_window": 8,
        "prompt_prefix": 10,
        "prompt_postfix": 10,
    },
    "xd": {
        "name": "XD-Violence",
        "classes": ("A", "B1", "B2", "B4", "B5", "B6", "G"),
        "label_map": OrderedDict([
            ("A", "normal"),
            ("B1", "fighting"),
            ("B2", "shooting"),
            ("B4", "riot"),
            ("B5", "abuse"),
            ("B6", "car accident"),
            ("G", "explosion"),
        ]),
        "normal_label": "A",
        "primary_branch": "A",
        "primary_metric": "ap",
        "gt_file": "gt.npy",
        "visual_length": 256,
        "visual_width": 512,
        "visual_head": 1,
        "visual_layers": 1,
        "attn_window": 64,
        "prompt_prefix": 10,
        "prompt_postfix": 10,
    },
}

CACHE_MODES = ("v0_uncached", "v0_cache_text", "v0_cache_text_disadj")


def get_dataset_spec(dataset):
    key = str(dataset).lower()
    if key not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset '{dataset}'. Expected one of {tuple(DATASET_SPECS)}")
    return DATASET_SPECS[key]


def split_windows_np(feat, maxlen):
    """Split [T, D] video features into non-overlapping [B, maxlen, D] blocks matching VadCLIP."""
    arr = np.asarray(feat, dtype=np.float32)
    t_len = int(arr.shape[0])
    dim = int(arr.shape[1])
    if t_len < 1 or not np.isfinite(arr).all():
        raise ValueError(f"Feature must be non-empty and finite, got shape={arr.shape}")
    if t_len <= maxlen:
        out = np.zeros((1, maxlen, dim), dtype=np.float32)
        out[0, :t_len] = arr
        return out, np.array([t_len], dtype=np.int64)
    n_blk = (t_len + maxlen - 1) // maxlen
    out = np.zeros((n_blk, maxlen, dim), dtype=np.float32)
    lens = np.zeros(n_blk, dtype=np.int64)
    for idx in range(n_blk):
        s0 = idx * maxlen
        s1 = min(t_len, s0 + maxlen)
        out[idx, : s1 - s0] = arr[s0:s1]
        lens[idx] = s1 - s0
    return out, lens


def _sync_device(device):
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _model_device(module):
    for param in module.parameters():
        return param.device
    return torch.device("cpu")


class LosslessCachedVadCLIP(nn.Module):
    """Exact eval-time caching wrapper around locked upstream CLIPVAD (no weight modifications)."""

    def __init__(self, base_model):
        super().__init__()
        self.base = base_model
        self.use_motion = False
        self.use_audio = False
        self.use_text_cache = False
        self.use_disadj_cache = False
        self._cached_text_key = None
        self._cached_text_ori = None
        self._cached_disadj_len = None
        self._cached_disadj_base = None
        self.last_text_cache_build_ms = 0.0
        self.last_disadj_cache_build_ms = 0.0
        self.text_cache_bytes = 0
        self.disadj_cache_bytes = 0

    @staticmethod
    def split_windows(feat, maxlen):
        return split_windows_np(feat, maxlen)

    def clear_text_cache(self):
        self.use_text_cache = False
        self._cached_text_key = None
        self._cached_text_ori = None
        self.last_text_cache_build_ms = 0.0
        self.text_cache_bytes = 0

    def clear_disadj_cache(self):
        self.use_disadj_cache = False
        self._cached_disadj_len = None
        self._cached_disadj_base = None
        self.last_disadj_cache_build_ms = 0.0
        self.disadj_cache_bytes = 0

    def clear_all_caches(self):
        self.clear_text_cache()
        self.clear_disadj_cache()

    def train(self, mode=True):
        """Auto-invalidate eval caches whenever switching to training mode."""
        if mode:
            self.clear_all_caches()
        return super().train(mode)

    def _compute_disadj_uncached(self, bsz, seq_len, device):
        base = self.base
        dev = torch.device(device)
        if hasattr(base, "disAdj") and dev.type == "cuda":
            return base.disAdj(bsz, seq_len)
        if hasattr(base, "_dis_adj"):
            return base._dis_adj(bsz, seq_len, dev)
        idx = torch.arange(seq_len, device=dev, dtype=torch.float32)
        dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
        denom = torch.exp(torch.tensor(1.0, device=dev, dtype=torch.float32))
        return torch.exp(-dist / denom).unsqueeze(0).repeat(bsz, 1, 1)

    def _base_adj4(self, x, lengths):
        base = self.base
        if hasattr(base, "adj4"):
            return base.adj4(x, lengths)
        return base._adj4(x, lengths)

    def cache_text_features(self, text):
        """Precompute constant text_features_ori once and measure synchronized build time."""
        if self.training:
            raise RuntimeError("cache_text_features() requires eval mode (call model.eval() first)")
        dev = _model_device(self.base)
        key = tuple(text)
        _sync_device(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            t_ori = self.base.encode_textprompt(list(text)).detach().contiguous()
        _sync_device(dev)
        self.last_text_cache_build_ms = float((time.perf_counter() - t0) * 1000.0)
        self._cached_text_ori = t_ori
        self._cached_text_key = key
        self.text_cache_bytes = int(t_ori.numel() * t_ori.element_size())
        self.use_text_cache = True
        return t_ori

    def cache_disadj_matrix(self, seq_len=None, device=None):
        """Precompute constant [1, L, L] DistanceAdj matrix once via upstream formula."""
        if self.training:
            raise RuntimeError("cache_disadj_matrix() requires eval mode (call model.eval() first)")
        dev = torch.device(device) if device is not None else _model_device(self.base)
        length = int(seq_len or getattr(self.base, "visual_length", 256))
        _sync_device(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            d_base = self._compute_disadj_uncached(1, length, dev).detach().contiguous()
        _sync_device(dev)
        self.last_disadj_cache_build_ms = float((time.perf_counter() - t0) * 1000.0)
        self._cached_disadj_base = d_base
        self._cached_disadj_len = length
        self.disadj_cache_bytes = int(d_base.numel() * d_base.element_size())
        self.use_disadj_cache = True
        return d_base

    def configure_mode(self, mode, prompt_text=None, seq_len=None, device=None):
        """Switch between v0_uncached, v0_cache_text, and v0_cache_text_disadj cleanly."""
        if mode not in CACHE_MODES:
            raise ValueError(f"Unknown cache mode '{mode}'. Expected one of {CACHE_MODES}")
        self.eval()
        self.clear_all_caches()
        if mode in ("v0_cache_text", "v0_cache_text_disadj"):
            if prompt_text is None:
                raise ValueError(f"Mode '{mode}' requires prompt_text")
            self.cache_text_features(prompt_text)
        if mode == "v0_cache_text_disadj":
            self.cache_disadj_matrix(seq_len=seq_len, device=device)
        return {
            "mode": mode,
            "use_text_cache": bool(self.use_text_cache),
            "use_disadj_cache": bool(self.use_disadj_cache),
            "text_cache_build_ms": float(self.last_text_cache_build_ms),
            "disadj_cache_build_ms": float(self.last_disadj_cache_build_ms),
            "total_cache_build_ms": float(
                self.last_text_cache_build_ms + self.last_disadj_cache_build_ms
            ),
            "text_cache_bytes": int(self.text_cache_bytes),
            "disadj_cache_bytes": int(self.disadj_cache_bytes),
            "total_cache_bytes": int(self.text_cache_bytes + self.disadj_cache_bytes),
        }

    def _get_text_features(self, text, use_cache):
        if (
            use_cache
            and not self.training
            and self._cached_text_ori is not None
            and self._cached_text_key == tuple(text)
        ):
            return self._cached_text_ori
        return self.base.encode_textprompt(text)

    def _get_disadj(self, bsz, seq_len, device, use_cache):
        if (
            use_cache
            and not self.training
            and self._cached_disadj_base is not None
            and self._cached_disadj_len == seq_len
            and self._cached_disadj_base.device == device
        ):
            return self._cached_disadj_base.expand(bsz, seq_len, seq_len)
        return self._compute_disadj_uncached(bsz, seq_len, device)

    def _encode_video_with_disadj_cache(self, images, lengths):
        """Bit-identical upstream CLIPVAD.encode_video with cached GPU DistanceAdj."""
        base = self.base
        x_in = images.to(torch.float)
        bsz, t_max, _ = x_in.shape
        device = x_in.device
        pos_ids = torch.arange(t_max, device=device).unsqueeze(0).expand(bsz, -1)
        pos_emb = base.frame_position_embeddings(pos_ids).permute(1, 0, 2)
        h = x_in.permute(1, 0, 2) + pos_emb
        x, _ = base.temporal.resblocks((h, None))
        x = x.permute(1, 0, 2)
        adj = self._base_adj4(x, lengths)
        disadj = self._get_disadj(bsz, t_max, device, use_cache=True)
        x1_h = base.gelu(base.gc1(x, adj))
        x2_h = base.gelu(base.gc3(x, disadj))
        x1 = base.gelu(base.gc2(x1_h, adj))
        x2 = base.gelu(base.gc4(x2_h, disadj))
        return base.linear(torch.cat((x1, x2), dim=2))

    def _branch_a_logits(self, visual_features, logits1, text_features_ori):
        """Exact upstream CLIPVAD visual-conditioned text prompt alignment (Branch A)."""
        base = self.base
        bsz = visual_features.shape[0]
        n_cls = text_features_ori.shape[0]
        logits_attn = logits1.permute(0, 2, 1)
        visual_attn = logits_attn @ visual_features
        visual_attn = visual_attn / visual_attn.norm(dim=-1, keepdim=True)
        visual_attn = visual_attn.expand(bsz, n_cls, visual_attn.shape[2])
        text_features = text_features_ori.unsqueeze(0).expand(
            bsz, n_cls, text_features_ori.shape[1]
        )
        text_features = text_features + visual_attn
        text_features = text_features + base.mlp1(text_features)
        visual_norm = visual_features / visual_features.norm(dim=-1, keepdim=True)
        text_norm = text_features / text_features.norm(dim=-1, keepdim=True)
        return (visual_norm @ text_norm.type(visual_norm.dtype).permute(0, 2, 1)) / 0.07

    def forward(self, visual, padding_mask, text, lengths):
        """Run exact upstream CLIPVAD forward with active eval-time caches."""
        use_t = self.use_text_cache and not self.training
        use_d = self.use_disadj_cache and not self.training
        if not use_t and not use_d:
            return self.base(visual, padding_mask, text, lengths)

        if use_d:
            visual_features = self._encode_video_with_disadj_cache(visual, lengths)
        else:
            visual_features = self.base.encode_video(visual, padding_mask, lengths)
        logits1 = self.base.classifier(visual_features + self.base.mlp2(visual_features))
        text_features_ori = self._get_text_features(text, use_cache=use_t)
        logits2 = self._branch_a_logits(visual_features, logits1, text_features_ori)
        return text_features_ori, logits1, logits2

    def forward_profiled(
        self,
        visual,
        text,
        lengths,
        motion=None,
        audio=None,
        use_text_cache=False,
        timer_start=None,
        timer_stop=None,
        return_snapshots=False,
    ):
        """Per-stage synchronized timing & snapshot forward compatible with pipeline_profiler."""
        del motion, audio
        device = visual.device
        base = self.base
        x_raw = visual.to(torch.float)
        bsz, t_max, _ = x_raw.shape
        use_timer = timer_start is not None and timer_stop is not None
        timings = {"multimodal_adapters": 0.0, "mota_salience": 0.0}
        snapshots = {} if return_snapshots else None

        def _t_start():
            return timer_start(device) if use_timer else None

        def _t_stop(stage, tok):
            if use_timer:
                timings[stage] = float(timer_stop(tok, device))

        if return_snapshots:
            snapshots["0_raw_clip"] = x_raw
            snapshots["1_after_adapters"] = x_raw

        tok = _t_start()
        pos_ids = torch.arange(t_max, device=device).unsqueeze(0).expand(bsz, -1)
        pos_emb = base.frame_position_embeddings(pos_ids).permute(1, 0, 2)
        h = x_raw.permute(1, 0, 2) + pos_emb
        x, _ = base.temporal.resblocks((h, None))
        x = x.permute(1, 0, 2)
        _t_stop("local_temporal_transformer", tok)
        if return_snapshots:
            snapshots["2_after_temporal"] = x

        tok = _t_start()
        adj = self._base_adj4(x, lengths)
        x1 = base.gelu(base.gc2(base.gelu(base.gc1(x, adj)), adj))
        _t_stop("semantic_graph_adj4_gcn", tok)
        if return_snapshots:
            snapshots["3a_after_adj4_gcn"] = x1

        tok = _t_start()
        disadj = self._get_disadj(bsz, t_max, device, use_cache=self.use_disadj_cache)
        x2 = base.gelu(base.gc4(base.gelu(base.gc3(x, disadj)), disadj))
        _t_stop("distance_graph_disadj_gcn", tok)
        if return_snapshots:
            snapshots["3b_after_disadj_gcn"] = x2

        tok = _t_start()
        v = base.linear(torch.cat((x1, x2), dim=2))
        _t_stop("linear_and_kinetic", tok)
        if return_snapshots:
            snapshots["4_after_linear_kinetic"] = v

        tok = _t_start()
        logits1 = base.classifier(v + base.mlp2(v))
        _t_stop("branch_c_head", tok)

        if use_text_cache:
            tok = _t_start()
            text_ori = self._get_text_features(text, use_cache=True)
            _t_stop("text_encoder_cached", tok)
            timings["text_encoder_uncached"] = 0.0
        else:
            tok = _t_start()
            text_ori = base.encode_textprompt(text)
            _t_stop("text_encoder_uncached", tok)
            timings["text_encoder_cached"] = 0.0

        tok = _t_start()
        logits2 = self._branch_a_logits(v, logits1, text_ori)
        _t_stop("branch_a_fusion_and_align", tok)

        if return_snapshots:
            v_norm = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            t_stat = text_ori / text_ori.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            l2_stat = torch.matmul(v_norm, t_stat.type(v_norm.dtype).transpose(0, 1)) / 0.07
            snapshots["5_logits1_branch_c"] = logits1.squeeze(-1)
            snapshots["6a_static_text_margin"] = (
                torch.logsumexp(l2_stat[..., 1:], dim=-1) - l2_stat[..., 0]
            )
            snapshots["6b_fused_text_margin"] = (
                torch.logsumexp(logits2[..., 1:], dim=-1) - logits2[..., 0]
            )
            snapshots["logits2_raw"] = logits2

        return {
            "text_features_ori": text_ori,
            "logits1": logits1,
            "logits2": logits2,
            "timings": timings,
            "snapshots": snapshots,
        }

    def collect_video_stage_snapshots(
        self, clip_arr, prompt_text, device, maxlen=256, motion_arr=None, audio_arr=None
    ):
        """Capture and stitch per-stage tensors [:T] for pipeline_profiler tracing."""
        del motion_arr, audio_arr
        t_len = int(len(clip_arr))
        c_win, lens = split_windows_np(clip_arr, maxlen)
        c_t = torch.as_tensor(c_win, device=device, dtype=torch.float32)
        lens_t = torch.as_tensor(lens, dtype=torch.long)
        out = self.forward_profiled(
            c_t,
            prompt_text,
            lens_t,
            use_text_cache=True,
            return_snapshots=True,
        )
        stitched = {}
        for key, tensor in out["snapshots"].items():
            if tensor.ndim == 3:
                arr = tensor.reshape(-1, tensor.shape[-1])[:t_len]
            else:
                arr = tensor.reshape(-1)[:t_len]
            stitched[key] = arr.detach().float().cpu().numpy().astype(np.float32)
        return stitched


def _top_fraction_overlap(ref_scores, var_scores, frac=0.01):
    n = len(ref_scores)
    k = max(1, int(round(n * frac)))
    ref_top = set(np.argsort(-ref_scores, kind="stable")[:k].tolist())
    var_top = set(np.argsort(-var_scores, kind="stable")[:k].tolist())
    return float(len(ref_top & var_top) / k)


def verify_branch_parity(ref_c, ref_a, var_c, var_a, gt=None, tol_logits=1e-5):
    """Verify raw logits, probabilities, ranking order, and AUC/AP parity on BOTH C & A branches."""
    rc = np.asarray(ref_c, dtype=np.float64).reshape(-1)
    vc = np.asarray(var_c, dtype=np.float64).reshape(-1)
    ra = np.asarray(ref_a, dtype=np.float64)
    va = np.asarray(var_a, dtype=np.float64)
    if rc.shape != vc.shape or ra.shape != va.shape:
        raise ValueError(f"Shape mismatch: C {rc.shape} vs {vc.shape}, A {ra.shape} vs {va.shape}")

    diff_c = np.abs(vc - rc)
    diff_a = np.abs(va - ra)
    p_ref_c = expit(rc)
    p_var_c = expit(vc)
    p_ref_a = 1.0 - softmax(ra, axis=-1)[:, 0]
    p_var_a = 1.0 - softmax(va, axis=-1)[:, 0]

    sp_c_raw = float(spearmanr(rc, vc).statistic)
    sp_a_raw = float(spearmanr(p_ref_a, p_var_a).statistic)
    sp_c = 1.0 if (not np.isfinite(sp_c_raw) and np.allclose(rc, vc)) else sp_c_raw
    sp_a = 1.0 if (not np.isfinite(sp_a_raw) and np.allclose(p_ref_a, p_var_a)) else sp_a_raw
    exact_rank_c = bool(np.array_equal(rankdata(rc), rankdata(vc)))
    exact_rank_a = bool(np.array_equal(rankdata(p_ref_a), rankdata(p_var_a)))

    c_auc_diff_pp, c_ap_diff_pp = None, None
    a_auc_diff_pp, a_ap_diff_pp = None, None
    if gt is not None:
        gt_arr = np.asarray(gt, dtype=np.int64).reshape(-1)
        if len(gt_arr) != 16 * len(rc):
            raise ValueError(f"Expected 16 frames/snippet, got gt={len(gt_arr)} vs C={len(rc)}")
        f_ref_c = np.repeat(p_ref_c, 16)
        f_var_c = np.repeat(p_var_c, 16)
        f_ref_a = np.repeat(p_ref_a, 16)
        f_var_a = np.repeat(p_var_a, 16)
        c_auc_diff_pp = float(
            100.0 * (roc_auc_score(gt_arr, f_var_c) - roc_auc_score(gt_arr, f_ref_c))
        )
        c_ap_diff_pp = float(
            100.0
            * (average_precision_score(gt_arr, f_var_c) - average_precision_score(gt_arr, f_ref_c))
        )
        a_auc_diff_pp = float(
            100.0 * (roc_auc_score(gt_arr, f_var_a) - roc_auc_score(gt_arr, f_ref_a))
        )
        a_ap_diff_pp = float(
            100.0
            * (average_precision_score(gt_arr, f_var_a) - average_precision_score(gt_arr, f_ref_a))
        )

    return {
        "max_abs_diff_C_logits": float(diff_c.max()),
        "mean_abs_diff_C_logits": float(diff_c.mean()),
        "max_abs_diff_A_logits": float(diff_a.max()),
        "mean_abs_diff_A_logits": float(diff_a.mean()),
        "exact_bit_equal_C": bool(np.array_equal(ref_c, var_c)),
        "exact_bit_equal_A": bool(np.array_equal(ref_a, var_a)),
        "max_abs_diff_C_prob": float(np.max(np.abs(p_var_c - p_ref_c))),
        "max_abs_diff_A_prob": float(np.max(np.abs(p_var_a - p_ref_a))),
        "spearman_C": sp_c,
        "spearman_A": sp_a,
        "exact_rank_equal_C": exact_rank_c,
        "exact_rank_equal_A": exact_rank_a,
        "top1pct_overlap_C": _top_fraction_overlap(p_ref_c, p_var_c, 0.01),
        "top1pct_overlap_A": _top_fraction_overlap(p_ref_a, p_var_a, 0.01),
        "C_roc_auc_diff_pp": c_auc_diff_pp,
        "C_ap_diff_pp": c_ap_diff_pp,
        "A_roc_auc_diff_pp": a_auc_diff_pp,
        "A_ap_diff_pp": a_ap_diff_pp,
        "within_tolerance": bool(
            float(diff_c.max()) <= tol_logits and float(diff_a.max()) <= tol_logits
        ),
    }
