"""V28 Tri-Modal (CLIP + I3D RGB + VGGish Audio) Dual-Memory & Global-Local WSVAD model."""

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

CONCEPT_WEIGHT_GRID = (0.0, 0.5, 1.0, 2.0, 3.0)
BLEND_ALPHA_GRID = (0.0, 0.15, 0.25, 0.35, 0.50, 0.65)
HYBRID_SUPPRESS_GRID = (0.0, 0.25, 0.50)
DILATIONS = (1, 2, 4)

XD_PROMPT_TEMPLATE = "a video frame showing {}"
XD_CONCEPT_BANK = (
    # Abnormal concepts covering all 6 XD classes (B1, B2, B4, B5, B6, G).
    "people fighting or brawling violently",
    "a person punching or kicking another person",
    "a person firing a gun or shooting a weapon",
    "an armed shooter pointing a firearm",
    "a violent crowd riot clashing in the street",
    "protesters throwing objects during street unrest",
    "a person physically abusing or beating someone",
    "someone bullying or dragging a victim on the ground",
    "a car crash or collision between vehicles",
    "a badly damaged or overturned vehicle after a crash",
    "an explosion with bright blast and fireball",
    "thick smoke and fire rising from a blast",
    # Normal matched-context counterparts.
    "people walking calmly along a street",
    "people standing and talking peacefully",
    "a peaceful crowd gathering or watching an event",
    "people sitting together indoors",
    "cars driving smoothly on a road",
    "cars parked along a street",
    "a quiet empty street or room",
    "people dancing or performing on stage",
    "police or guards standing calmly",
    "people entering a building normally",
    "a vehicle stopped normally at an intersection",
    "clear sky or calm outdoor scenery",
)
XD_CLASS_PROMPTS = (
    "normal",
    "fighting",
    "shooting",
    "riot",
    "abuse",
    "car accident",
    "explosion",
)


def xd_concept_prompts():
    """Return the locked 24 V26 XD concept prompts."""
    return tuple(XD_PROMPT_TEMPLATE.format(c) for c in XD_CONCEPT_BANK)


def xd_class_prompts():
    """Return raw CLIP text prompts aligned with XD CLASS_ORDER [A, B1, B2, B4, B5, B6, G]."""
    return tuple(XD_PROMPT_TEMPLATE.format(c) for c in XD_CLASS_PROMPTS)


def _normalize_np(array):
    arr = np.asarray(array, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if not np.isfinite(arr).all() or not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Invalid embeddings for concept scoring")
    return arr / norms


def score_concept_margin(clip_features, text_embeddings):
    """Compute top-3 abnormal minus top-3 normal cosine margin matching V26."""
    sim = _normalize_np(clip_features) @ _normalize_np(text_embeddings).T
    abnormal, normal = np.split(sim, 2, axis=1)
    margin = np.partition(abnormal, -3, axis=1)[:, -3:].mean(1)
    margin -= np.partition(normal, -3, axis=1)[:, -3:].mean(1)
    return margin.astype(np.float32)


def video_top_score(logits_1d):
    """Match MIL top-k snippet mean score."""
    k = 1 + len(logits_1d) // 16
    return float(np.sort(logits_1d)[-k:].mean())


def _sigmoid_np(logits):
    x = np.clip(np.asarray(logits, dtype=np.float64), -30.0, 30.0)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def compute_e2e_midpoint(primary_logits, abnormal, indices):
    """Compute dev midpoint between normal floor and abnormal peaks to prevent upward abn_bg bias."""
    norm_vals, abn_peaks = [], []
    for idx in indices:
        i = int(idx)
        arr = np.asarray(primary_logits[i], dtype=np.float64)
        if abnormal[i] < 0.5:
            norm_vals.append(arr)
        else:
            k = 1 + len(arr) // 16
            abn_peaks.append(float(np.sort(arr)[-k:].mean()))
    if norm_vals and abn_peaks:
        norm_med = float(np.median(np.concatenate(norm_vals)))
        abn_med = float(np.median(abn_peaks))
        return 0.5 * (norm_med + abn_med)
    all_vals = np.concatenate([np.asarray(primary_logits[int(i)], dtype=np.float64) for i in indices])
    return float(np.median(all_vals))


def compute_hybrid_logits(
    ref_arr,
    e2e_arr,
    margin_arr=None,
    alpha=0.0,
    beta=0.0,
    weight=0.0,
    e2e_center=0.0,
):
    """Convex-anchored hybrid blend with optional asymmetric negative suppression."""
    ref = np.asarray(ref_arr, dtype=np.float64)
    centered = np.asarray(e2e_arr, dtype=np.float64) - float(e2e_center)
    out = (1.0 - 0.5 * float(alpha)) * ref + float(alpha) * centered
    if float(beta) != 0.0:
        out = out - float(beta) * np.maximum(0.0, -centered)
    if float(weight) != 0.0 and margin_arr is not None:
        out = out + float(weight) * np.asarray(margin_arr, dtype=np.float64)
    return out


def dev_calibration_objective(logits_by_idx, abnormal, dev_indices):
    """Rank dev candidates by video AP, bounded peak separation, Normal FP, and scale safety."""
    y_dev = np.asarray(abnormal[dev_indices], dtype=np.int64)
    vid_logits = np.array([video_top_score(logits_by_idx[int(i)]) for i in dev_indices])
    ap = float(average_precision_score(y_dev, vid_logits))
    top_probs = _sigmoid_np(vid_logits)
    eps = 1e-6
    top_bce = float(
        -np.mean(y_dev * np.log(top_probs + eps) + (1 - y_dev) * np.log(1 - top_probs + eps))
    )
    norm_means, abn_contrasts, scale_excess = [], [], []
    for idx, label in zip(dev_indices, y_dev, strict=True):
        arr = np.asarray(logits_by_idx[int(idx)], dtype=np.float64)
        p = _sigmoid_np(arr)
        scale_excess.append(max(0.0, float(np.percentile(np.abs(arr), 95)) - 7.5))
        if label == 0:
            norm_means.append(float(p.mean()))
        else:
            k = 1 + len(arr) // 16
            kb = max(1, len(arr) // 4)
            s_log = np.sort(arr)
            # Bounded tanh contrast in logit space avoids sigmoid saturation and scale gaming.
            abn_contrasts.append(float(np.tanh((s_log[-k:].mean() - s_log[:kb].mean()) / 6.0)))
    norm_fp = float(np.mean(norm_means)) if norm_means else 0.0
    contrast = float(np.mean(abn_contrasts)) if abn_contrasts else 0.0
    scale_pen = float(np.mean(scale_excess)) if scale_excess else 0.0
    cal_score = float(
        ap - 0.15 * top_bce - 0.18 * norm_fp + 0.40 * contrast - 0.03 * scale_pen
    )
    return ap, cal_score


def select_concept_weight(
    logits_by_idx, margins_by_idx, abnormal, dev_indices, weights=CONCEPT_WEIGHT_GRID
):
    """Select residual weight w strictly on dev videos, breaking ties via calibration score."""
    curve = []
    best_w, best_key = float(weights[0]), (-1.0, -1e9)
    for weight in weights:
        w = float(weight)
        shifted = {
            int(i): np.asarray(logits_by_idx[int(i)], dtype=np.float64)
            + w * np.asarray(margins_by_idx[int(i)], dtype=np.float64)
            for i in dev_indices
        }
        ap, cal = dev_calibration_objective(shifted, abnormal, dev_indices)
        curve.append({"weight": w, "dev_video_ap": ap, "dev_cal_score": cal})
        key = (round(ap, 6), cal)
        if key > best_key:
            best_key = key
            best_w = w
    return best_w, curve


def select_hybrid_params(
    primary_logits,
    ref_logits,
    margins,
    abnormal,
    dev_indices,
    alphas=BLEND_ALPHA_GRID,
    betas=HYBRID_SUPPRESS_GRID,
    weights=CONCEPT_WEIGHT_GRID,
    center_primary=True,
):
    """Select (alpha, beta, w) for convex-anchored hybrid blend strictly on dev videos."""
    if isinstance(ref_logits, dict) and any(
        isinstance(v, dict) for v in ref_logits.values()
    ):
        ref_map = ref_logits
    else:
        ref_map = {"ref": ref_logits}

    e2e_center = (
        compute_e2e_midpoint(primary_logits, abnormal, dev_indices) if center_primary else 0.0
    )

    best_ref = next(iter(ref_map))
    best_alpha, best_w, best_key = float(alphas[0]), 0.0, (-1.0, -1e9)
    curve = []
    for ref_name, ref_dict in ref_map.items():
        for alpha in alphas:
            a = float(alpha)
            for beta in betas:
                b = float(beta)
                for weight in weights:
                    w = float(weight)
                    blended = {
                        int(i): compute_hybrid_logits(
                            ref_dict[int(i)],
                            primary_logits[int(i)],
                            margins[int(i)],
                            alpha=a,
                            beta=b,
                            weight=w,
                            e2e_center=e2e_center,
                        )
                        for i in dev_indices
                    }
                    ap, cal = dev_calibration_objective(blended, abnormal, dev_indices)
                    curve.append({
                        "ref": ref_name, "alpha": a, "beta": b, "weight": w,
                        "dev_video_ap": ap, "dev_cal_score": cal,
                    })
                    key = (round(cal, 5), round(ap, 6))
                    if key > best_key:
                        best_key = key
                        best_ref, best_alpha, best_w = ref_name, a, w
    if len(ref_map) == 1:
        return best_alpha, best_w, curve
    return best_ref, best_alpha, best_w, e2e_center, curve


class LocalDilatedBlock(nn.Module):
    """Multi-scale symmetric 1D dilated convolutions without long-range block leakage."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.convs = nn.ModuleList(
            nn.Conv1d(dim, dim, kernel_size=3, padding=d, dilation=d, groups=4)
            for d in DILATIONS
        )
        self.proj = nn.Linear(dim * len(DILATIONS), dim)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.norm(x).transpose(0, 1).unsqueeze(0)
        branches = [self.act(conv(h).squeeze(0).transpose(0, 1)) for conv in self.convs]
        return x + self.proj(torch.cat(branches, dim=-1))


class LocalWindowAttention(nn.Module):
    """O(T * block_size) non-overlapping local-window self-attention."""

    def __init__(self, dim, heads=4, block_size=32):
        super().__init__()
        self.heads = heads
        self.block_size = block_size
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        t, d = x.shape
        b = self.block_size
        pad = (b - (t % b)) % b
        h = self.norm(x)
        if pad:
            h = F.pad(h, (0, 0, 0, pad))
        n_blk = h.shape[0] // b
        hd = d // self.heads
        qkv = self.qkv(h).reshape(n_blk, b, 3, self.heads, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        mask = torch.ones((n_blk, 1, 1, b), dtype=torch.bool, device=x.device)
        if pad:
            mask[-1, :, :, b - pad :] = False
        attn = (q @ k.transpose(-2, -1)) * (hd ** -0.5)
        attn = attn.masked_fill(~mask, -1e4).softmax(dim=-1)
        ctx = (attn @ v).transpose(1, 2).reshape(n_blk * b, d)[:t]
        return x + self.out(ctx)


class GlobalContextBlock(nn.Module):
    """O(T * n_slots) whole-video summary attention connecting distant temporal windows."""

    def __init__(self, dim, heads=4, n_slots=16):
        super().__init__()
        self.heads = heads
        self.n_slots = n_slots
        self.norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, dim * 2)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        t, d = x.shape
        h = self.norm(x)
        s = min(self.n_slots, t)
        ht = h.transpose(0, 1).unsqueeze(0)
        tokens = (
            0.5 * (F.adaptive_avg_pool1d(ht, s) + F.adaptive_max_pool1d(ht, s))
        ).squeeze(0).transpose(0, 1)
        hd = d // self.heads
        q = self.q_proj(h).reshape(t, self.heads, hd).transpose(0, 1)
        kv = self.kv_proj(tokens).reshape(s, 2, self.heads, hd).permute(1, 2, 0, 3)
        k, v = kv[0], kv[1]
        attn = ((q @ k.transpose(-2, -1)) * (hd ** -0.5)).softmax(dim=-1)
        ctx = (attn @ v).transpose(0, 1).reshape(t, d)
        return x + self.out(ctx)


class AVCrossBlock(nn.Module):
    """Snippet-level gated Audio<->Visual fusion."""

    def __init__(self, dim):
        super().__init__()
        self.v_norm = nn.LayerNorm(dim)
        self.a_norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.fuse = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, visual, audio):
        v, a = self.v_norm(visual), self.a_norm(audio)
        joint = torch.cat([v, a], dim=-1)
        return visual + self.gate(joint) * self.fuse(joint)


class DepthwiseSeparableDilatedBlock(nn.Module):
    """Lightweight depthwise-separable multi-dilation 1D block to prevent video-level overfit."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.dw_convs = nn.ModuleList(
            nn.Conv1d(dim, dim, kernel_size=3, padding=d, dilation=d, groups=dim)
            for d in DILATIONS
        )
        self.pw_proj = nn.Linear(dim * len(DILATIONS), dim)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.norm(x).transpose(0, 1).unsqueeze(0)
        branches = [self.act(conv(h).squeeze(0).transpose(0, 1)) for conv in self.dw_convs]
        return x + self.pw_proj(torch.cat(branches, dim=-1))


class VisualCrossBlock(nn.Module):
    """Zero-init gated CLIP<->I3D cross fusion preserving vc + vi identity at step 0."""

    def __init__(self, dim):
        super().__init__()
        self.i3d_tcn = DepthwiseSeparableDilatedBlock(dim)
        self.c_norm = nn.LayerNorm(dim)
        self.i_norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.fuse = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, vc, vi):
        vi_m = self.i3d_tcn(vi)
        joint = torch.cat([self.c_norm(vc), self.i_norm(vi_m)], dim=-1)
        return vc + vi + self.out_proj(self.gate(joint) * self.fuse(joint))


class TemporalDeltaBlock(nn.Module):
    """Kinetic/acoustic change-point branch separating active events from static aftermath."""

    def __init__(self, dim, use_audio=True):
        super().__init__()
        self.use_audio = bool(use_audio)
        self.vis_norm = nn.LayerNorm(dim * 2)
        in_dim = dim * 2
        if self.use_audio:
            self.aud_norm = nn.LayerNorm(dim * 2)
            in_dim += dim * 2
        self.mlp = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    @staticmethod
    def _temporal_diffs(x):
        if len(x) <= 1:
            zeros = torch.zeros_like(x)
            return zeros, zeros, torch.zeros(len(x), device=x.device, dtype=x.dtype)
        diff_step = x[1:] - x[:-1]
        dv_prev = torch.cat([torch.zeros_like(x[:1]), diff_step], dim=0)
        dv_next = torch.cat([diff_step, torch.zeros_like(x[:1])], dim=0)
        with torch.no_grad():
            d_prev_raw = (dv_prev.pow(2).mean(dim=-1) + 1e-12).sqrt()
            d_next_raw = (dv_next.pow(2).mean(dim=-1) + 1e-12).sqrt()
            d_prev = torch.cat([d_next_raw[:1], d_prev_raw[1:]], dim=0)
            d_next = torch.cat([d_next_raw[:-1], d_prev_raw[-1:]], dim=0)
            # Suppress isolated 1-sided movie shot cuts while keeping bursts & sustained action.
            cut_gate = (2.0 * torch.minimum(d_prev, d_next)) / (d_prev + d_next + 1e-4)
            step_mag = 0.5 * (d_prev + d_next)
        xt = x.transpose(0, 1).unsqueeze(0)
        sym_mean = F.avg_pool1d(F.pad(xt, (2, 2), mode="replicate"), kernel_size=5, stride=1)
        local_dev = x - sym_mean.squeeze(0).transpose(0, 1)
        gate_col = cut_gate.unsqueeze(-1)
        dev_mag = (local_dev.pow(2).mean(dim=-1) + 1e-12).sqrt()
        mag = cut_gate * torch.maximum(step_mag, dev_mag)
        return gate_col * dv_prev, gate_col * local_dev, mag

    def forward(self, v, vi, a=None):
        dvi, devi, mag = self._temporal_diffs(vi)
        parts = [self.vis_norm(torch.cat([dvi, devi], dim=-1))]
        if self.use_audio and a is not None:
            dva, deva, amag = self._temporal_diffs(a)
            parts.append(self.aud_norm(torch.cat([dva, deva], dim=-1)))
            mag = 0.5 * (mag + amag)
        delta_vec = self.mlp(torch.cat(parts, dim=-1))
        return v + delta_vec, mag


class DualMemoryUnit(nn.Module):
    """Normal & Abnormal learnable prototype banks for within-video separation (UR-DMU style)."""

    def __init__(self, dim=256, n_proto=64):
        super().__init__()
        self.mem_norm = nn.Parameter(torch.randn(n_proto, dim) * (dim ** -0.5))
        self.mem_abn = nn.Parameter(torch.randn(n_proto, dim) * (dim ** -0.5))
        self.scale = dim ** 0.5

    def forward(self, features):
        fn = F.normalize(features, dim=-1, eps=1e-6)
        mn = F.normalize(self.mem_norm, dim=-1, eps=1e-6)
        ma = F.normalize(self.mem_abn, dim=-1, eps=1e-6)
        sim_norm = fn @ mn.T
        sim_abn = fn @ ma.T
        top3_abn = sim_abn.topk(min(3, sim_abn.shape[-1]), dim=-1).values.mean(dim=-1)
        top3_norm = sim_norm.topk(min(3, sim_norm.shape[-1]), dim=-1).values.mean(dim=-1)
        r_abn = (sim_abn * self.scale).softmax(dim=-1) @ ma
        r_norm = (sim_norm * self.scale).softmax(dim=-1) @ mn
        return {
            "top_abn": top3_abn,
            "top_norm": top3_norm,
            "margin": top3_abn - top3_norm,
            "r_abn": r_abn,
            "r_norm": r_norm,
        }


class V28TriModalModel(nn.Module):
    """Unified Tri-Modal Dual-Memory detector with Global-Local context & CLIP text alignment."""

    def __init__(
        self, use_audio=True, residual_mode=True, d_model=256, n_classes=7, class_text_emb=None
    ):
        super().__init__()
        self.use_audio = bool(use_audio)
        self.residual_mode = bool(residual_mode)
        self.d_model = int(d_model)
        self.n_classes = int(n_classes)

        self.clip_proj = nn.Sequential(nn.Linear(512, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.i3d_proj = nn.Sequential(nn.Linear(1024, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.vis_cross = VisualCrossBlock(d_model)
        self.vis_tcn = LocalDilatedBlock(d_model)
        self.vis_attn = LocalWindowAttention(d_model, heads=4, block_size=32)
        self.vis_global = GlobalContextBlock(d_model, heads=4, n_slots=16)

        if self.use_audio:
            self.aud_proj = nn.Sequential(nn.Linear(128, d_model), nn.LayerNorm(d_model), nn.GELU())
            self.aud_tcn = LocalDilatedBlock(d_model)
            self.av_cross = AVCrossBlock(d_model)

        self.delta_block = TemporalDeltaBlock(d_model, use_audio=self.use_audio)
        self.memory = DualMemoryUnit(d_model, n_proto=64)
        self.fusion_norm = nn.LayerNorm(d_model * 3)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        if self.residual_mode:
            # Smooth asymmetric residual (-4.0, +3.0) centered cleanly at 0 at init.
            self.delta_head = nn.Sequential(nn.LayerNorm(d_model + 1), nn.Linear(d_model + 1, 1))
            nn.init.zeros_(self.delta_head[-1].weight)
            nn.init.zeros_(self.delta_head[-1].bias)
            self.register_buffer("class_text_emb", None)
        else:
            self.bin_head = nn.Linear(d_model, 1)
            self.cls_head = nn.Linear(d_model, n_classes)
            self.text_proj = nn.Linear(d_model, 512)
            self.logit_scale = nn.Parameter(torch.tensor(float(np.log(12.0)), dtype=torch.float32))
            if class_text_emb is not None:
                emb = F.normalize(
                    torch.as_tensor(class_text_emb, dtype=torch.float32), dim=-1, eps=1e-6
                )
                self.register_buffer("class_text_emb", emb)
            else:
                self.register_buffer("class_text_emb", None)

    @staticmethod
    def _norm_feat(raw, width):
        return F.normalize(raw.to(torch.float16).float(), dim=-1, eps=1e-6) * (width ** 0.5)

    def encode_features(self, clip, i3d, audio=None):
        """Encode CLIP + I3D (+ Audio) into global-local, kinetic-delta & memory features."""
        vc = self.clip_proj(self._norm_feat(clip, 512))
        vi = self.i3d_proj(self._norm_feat(i3d, 1024))
        v = self.vis_global(self.vis_attn(self.vis_tcn(self.vis_cross(vc, vi))))
        a = None
        if self.use_audio:
            if audio is None:
                raise ValueError("use_audio=True requires aligned VGGish audio tensor")
            if len(audio) != len(clip):
                raise ValueError(f"Audio steps ({len(audio)}) != CLIP steps ({len(clip)})")
            if self.training and torch.rand(()) < 0.10:
                a = torch.zeros_like(v)
            else:
                a = self.aud_tcn(self.aud_proj(self._norm_feat(audio, 128)))
            v = self.av_cross(v, a)
        v, delta_mag = self.delta_block(v, vi, a=a)
        mem = self.memory(v)
        joint = self.fusion_norm(torch.cat([v, mem["r_abn"] - mem["r_norm"], mem["r_abn"]], dim=-1))
        feat = v + self.fusion_mlp(joint)
        mem["feat"] = feat
        mem["delta_mag"] = delta_mag
        return feat, mem

    def forward(self, clip, i3d, audio=None, base_logits=None):
        """Return snippet binary anomaly logits, auxiliary class logits, and memory outputs."""
        if len(i3d) != len(clip):
            raise ValueError(f"CLIP steps ({len(clip)}) != I3D steps ({len(i3d)})")
        feat, mem = self.encode_features(clip, i3d, audio=audio)
        if self.residual_mode:
            if base_logits is None:
                raise ValueError("residual_mode=True requires base_logits (V7 A-branch logits)")
            base = base_logits.float().reshape(-1)
            inp = torch.cat([feat, (base / 6.0).unsqueeze(-1)], dim=-1)
            raw = self.delta_head(inp).squeeze(-1)
            delta = torch.where(raw < 0, 4.0 * torch.tanh(raw / 4.0), 3.0 * torch.tanh(raw / 3.0))
            logits = base + delta
            cls_logits = None
        else:
            cls_logits = self.cls_head(feat)
            if self.class_text_emb is not None:
                txt_feat = F.normalize(self.text_proj(feat), dim=-1, eps=1e-6)
                clip_raw = F.normalize(clip.float(), dim=-1, eps=1e-6)
                t_emb = self.class_text_emb.to(feat.device)
                scale = self.logit_scale.exp().clamp(1.0, 50.0)
                cls_logits = cls_logits + scale * (
                    0.7 * (txt_feat @ t_emb.T) + 0.3 * (clip_raw @ t_emb.T)
                )
            bin_res = self.bin_head(feat).squeeze(-1)
            a_margin = cls_logits[:, 1:].logsumexp(dim=-1) - cls_logits[:, 0]
            logits = 0.5 * (a_margin + bin_res)
        return logits, cls_logits, mem


def compute_v28_loss(
    outputs,
    is_abnormal_batch,
    class_targets=None,
    base_logits_batch=None,
    residual_mode=None,
    pseudo_targets_batch=None,
    pseudo_weights_batch=None,
):
    """MIL top-k + anchored residual + shielded confidence-gated BG + optional Stage-2 pseudo BCE."""
    device = outputs[0][0].device
    if residual_mode is None:
        residual_mode = outputs[0][1] is None
    top_logits, bin_targets, abn_class_preds, abn_class_targets = [], [], [], []
    norm_penalties, bg_penalties, mem_losses, smooth_losses = [], [], [], []
    delta_penalties, logit_regs, within_rank_losses = [], [], []
    pseudo_losses, feat_contrast_losses = [], []

    for idx, (logits, cls_logits, mem) in enumerate(outputs):
        y = float(is_abnormal_batch[idx])
        t = len(logits)
        k = 1 + t // 16
        topk_vals, topk_idx = logits.topk(k)
        top_logits.append(topk_vals.mean())
        bin_targets.append(y)

        probs = logits.sigmoid()
        if t > 1:
            if not residual_mode and "feat" in mem:
                fn = F.normalize(mem["feat"], dim=-1, eps=1e-6)
                edge_w = torch.exp(-(fn[1:] - fn[:-1]).pow(2).sum(dim=-1) / 0.5).detach()
                smooth_losses.append((edge_w * (probs[1:] - probs[:-1]).pow(2)).mean())
            else:
                smooth_losses.append((probs[1:] - probs[:-1]).pow(2).mean())

        if residual_mode and base_logits_batch is not None:
            delta = logits - base_logits_batch[idx].float().reshape(-1)
            delta_penalties.append(delta.pow(2).mean())
        elif not residual_mode:
            logit_regs.append(logits.pow(2).mean())

        if pseudo_targets_batch is not None and pseudo_weights_batch is not None:
            pt = pseudo_targets_batch[idx].float().reshape(-1)
            pw = pseudo_weights_batch[idx].float().reshape(-1)
            if pw.sum() > 0:
                pbce = F.binary_cross_entropy_with_logits(logits, pt, reduction="none")
                pseudo_losses.append((pw * pbce).sum() / pw.sum().clamp_min(1.0))
                if y >= 0.5 and "feat" in mem:
                    fg_m = (pw > 0) & (pt > 0.5)
                    bg_m = (pw > 0) & (pt < 0.5)
                    if fg_m.any() and bg_m.any():
                        fn = F.normalize(mem["feat"], dim=-1, eps=1e-6)
                        f_fg = F.normalize(fn[fg_m].mean(dim=0), dim=-1, eps=1e-6)
                        f_bg = F.normalize(fn[bg_m].mean(dim=0), dim=-1, eps=1e-6)
                        feat_contrast_losses.append(F.relu((f_fg * f_bg).sum() - 0.25))

        if y < 0.5:
            kh = max(1, t // 2)
            norm_penalties.append(
                F.binary_cross_entropy_with_logits(
                    logits.topk(kh).values, torch.zeros(kh, device=device)
                )
            )
            mem_losses.append(
                F.relu(0.3 - mem["top_norm"]).mean()
                + F.relu(mem["top_abn"] + 0.1).mean()
            )
        else:
            top_abn = mem["top_abn"][topk_idx].mean()
            top_norm = mem["top_norm"][topk_idx].mean()
            mem_losses.append(F.relu(0.3 - top_abn) + F.relu(top_norm + 0.05))
            if cls_logits is not None and class_targets is not None:
                abn_class_preds.append(cls_logits.topk(k, dim=0).values.mean(dim=0))
                abn_class_targets.append(class_targets[idx])
            # Adaptive peak-margin + DualMemory shielding (avoids crushing >25% dense YouTube FG).
            k_shield = min(t, max(k, 1 + t // 4))
            if t >= 12 and k < t:
                _, shield_idx = logits.topk(k_shield)
                topk_mask = torch.zeros(t, dtype=torch.bool, device=device)
                topk_mask[topk_idx] = True
                top25 = torch.zeros(t, dtype=torch.bool, device=device)
                top25[shield_idx] = True
                peak_ref = topk_vals.mean().detach()
                norm_aff_all = (mem["top_norm"] - mem["top_abn"]).detach()
                shield = (
                    topk_mask
                    | (top25 & (norm_aff_all <= 0.30))
                    | ((logits.detach() >= peak_ref - 1.5) & (norm_aff_all <= 0.30))
                    | (norm_aff_all <= 0.10)
                )
                cand = ~shield
                if cand.any():
                    bg_logits = logits[cand]
                    norm_affinity = norm_aff_all[cand]
                    conf_bg = ((norm_affinity - 0.18) / 0.32).clamp(0.0, 1.0)
                    if "delta_mag" in mem:
                        dmag = mem["delta_mag"]
                        med_d = dmag.median().detach().clamp_min(1e-4)
                        rel_d = (dmag[cand] / med_d).detach()
                        conf_bg = conf_bg * (1.35 - 0.35 * rel_d).clamp(0.35, 1.0)
                    bg_bce = F.binary_cross_entropy_with_logits(
                        bg_logits, torch.zeros_like(bg_logits), reduction="none"
                    )
                    # Divide by total candidate count (NEVER / w_sum!) so small weights vanish.
                    bg_penalties.append((conf_bg * bg_bce).mean())
                    if conf_bg.sum() > 1e-3:
                        active = conf_bg.mean()
                        bg_mean = (conf_bg * bg_logits).sum() / conf_bg.sum().clamp_min(1.0)
                        rank_gap = F.softplus(2.0 - (topk_vals.mean() - bg_mean))
                        bg_penalties.append(0.3 * active * rank_gap)
                    # Dual-memory-guarded within-video ranking ONLY for E2E (not residual).
                    if not residual_mode:
                        bg_mask = norm_affinity > 0.18
                        if bg_mask.any():
                            sel_bg = bg_logits[bg_mask]
                            kb = max(1, min(len(sel_bg), max(1, len(sel_bg) // 2)))
                            bot_vals = (-sel_bg).topk(kb).values.neg()
                            within_rank_losses.append(
                                F.softplus(3.0 - (topk_vals.mean() - bot_vals.mean()))
                            )

    loss = F.binary_cross_entropy_with_logits(
        torch.stack(top_logits), torch.tensor(bin_targets, dtype=torch.float32, device=device)
    )
    if cls_logits_present(outputs) and abn_class_preds:
        norm_cls = [
            out[1].topk(1 + len(out[1]) // 16, dim=0).values.mean(0)
            for idx, out in enumerate(outputs)
            if is_abnormal_batch[idx] < 0.5
        ]
        all_cls_p = abn_class_preds + norm_cls
        all_cls_t = abn_class_targets + [
            class_targets[idx] for idx, _ in enumerate(outputs) if is_abnormal_batch[idx] < 0.5
        ]
        loss = loss + 0.5 * F.binary_cross_entropy_with_logits(
            torch.stack(all_cls_p), torch.stack(all_cls_t).to(device)
        )
    if norm_penalties:
        norm_w = 0.25 if residual_mode else 0.40
        loss = loss + norm_w * torch.stack(norm_penalties).mean()
    if bg_penalties:
        loss = loss + 0.25 * torch.stack(bg_penalties).mean()
    if mem_losses:
        loss = loss + 0.25 * torch.stack(mem_losses).mean()
    if smooth_losses:
        loss = loss + 0.05 * torch.stack(smooth_losses).mean()
    if delta_penalties:
        loss = loss + 0.08 * torch.stack(delta_penalties).mean()
    if within_rank_losses:
        loss = loss + 0.20 * torch.stack(within_rank_losses).mean()
    if pseudo_losses:
        loss = loss + 0.50 * torch.stack(pseudo_losses).mean()
    if feat_contrast_losses:
        loss = loss + 0.25 * torch.stack(feat_contrast_losses).mean()
    if logit_regs:
        loss = loss + 0.001 * torch.stack(logit_regs).mean()
    return loss


def cls_logits_present(outputs):
    return outputs[0][1] is not None


class DynamicHybridGate(nn.Module):
    """Compact uncertainty-aware gate g(t) in [min_alpha, max_alpha] with convex blend."""

    def __init__(self, in_dim=6, min_alpha=0.15, max_alpha=0.55):
        super().__init__()
        self.in_dim = int(in_dim)
        self.min_alpha = float(min_alpha)
        self.max_alpha = float(max_alpha)
        self.linear = nn.Linear(self.in_dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.constant_(self.linear.bias, 0.0)
        self.register_buffer("feat_mean", torch.zeros(self.in_dim))
        self.register_buffer("feat_std", torch.ones(self.in_dim))

    @staticmethod
    def build_features(ref_1d, e2e_centered_1d, margin_1d, cls_logits_1d=None):
        t_len = float(len(ref_1d))
        log_t = torch.full_like(ref_1d, float(np.log1p(t_len) / 8.0))
        if cls_logits_1d is not None:
            cls_probs = F.softmax(cls_logits_1d, dim=-1)
            max_ent = float(np.log(max(2, cls_probs.shape[-1])))
            cls_ent = -(cls_probs * cls_probs.clamp_min(1e-6).log()).sum(dim=-1) / max_ent
        else:
            cls_ent = torch.ones_like(ref_1d)
        return torch.stack(
            [
                ref_1d / 6.0,
                e2e_centered_1d / 6.0,
                margin_1d,
                log_t,
                (ref_1d - e2e_centered_1d).abs() / 6.0,
                cls_ent,
            ],
            dim=-1,
        )

    def forward(self, ref_1d, e2e_centered_1d, margin_1d, cls_logits_1d=None):
        feats = self.build_features(ref_1d, e2e_centered_1d, margin_1d, cls_logits_1d)
        norm_feats = (feats - self.feat_mean.to(feats.device)) / self.feat_std.to(
            feats.device
        ).clamp_min(1e-4)
        span = self.max_alpha - self.min_alpha
        gate = self.min_alpha + span * torch.sigmoid(self.linear(norm_feats)).squeeze(-1)
        # Convex-anchored blend keeps logits out of float32 sigmoid saturation.
        return (1.0 - 0.5 * gate) * ref_1d + gate * e2e_centered_1d, gate


def build_clean_pseudo_targets(
    res_logits_dict,
    e2e_logits_dict,
    e2e_mem_margins_dict,
    abnormal,
    indices,
    delta_mag_dict=None,
):
    """Build Stage-2 pseudo-labels with adaptive peak shielding for dense & sparse videos."""
    targets, weights = {}, {}
    for idx in indices:
        i = int(idx)
        z_res = np.asarray(res_logits_dict[i], dtype=np.float64)
        z_e2e = np.asarray(e2e_logits_dict[i], dtype=np.float64)
        mem_m = np.asarray(e2e_mem_margins_dict[i], dtype=np.float64)
        t = len(z_e2e)
        if abnormal[i] < 0.5:
            targets[i] = np.zeros(t, dtype=np.float32)
            weights[i] = np.ones(t, dtype=np.float32)
            continue
        p_res = _sigmoid_np(z_res)
        p_e2e = _sigmoid_np(z_e2e)
        y_t = np.zeros(t, dtype=np.float32)
        w_t = np.zeros(t, dtype=np.float32)
        k = 1 + t // 16
        k_shield = min(t, max(k, 1 + t // 4))
        peak_z = float(np.sort(z_e2e)[-k:].mean())

        # Clean FG: res & E2E consensus backed by DualMemory, plus top-k E2E peaks.
        fg_mask = (p_res >= 0.85) & (p_e2e >= 0.50) & (mem_m >= -0.10)
        fg_mask[np.argsort(z_e2e)[-k:]] = True
        shield = fg_mask.copy()
        shield[np.argsort(z_e2e)[-k_shield:]] = True
        shield |= (z_e2e >= peak_z - 1.5) & (mem_m >= -0.25)

        # Clean BG: outside adaptive shield, low raw E2E prob, and DualMemory Normal affinity.
        bg_mask = (~shield) & (p_e2e <= 0.30) & (mem_m <= -0.10)
        y_t[fg_mask] = 1.0
        w_t[fg_mask | bg_mask] = 1.0

        # Soft-weight (0.25) static aftermath candidates without hard-zeroing prolonged events.
        if delta_mag_dict is not None and i in delta_mag_dict:
            dmag = np.asarray(delta_mag_dict[i], dtype=np.float64)
            med_d = float(np.median(dmag))
            max_z = float(np.max(z_e2e))
            aftermath = (~shield) & (~fg_mask) & (~bg_mask) & (z_e2e - max_z <= -2.5) & (dmag < med_d)
            y_t[aftermath] = 0.0
            w_t[aftermath] = 0.25

        targets[i] = y_t
        weights[i] = w_t
    return targets, weights


def smooth_1d_per_video(arr, offsets, k=3):
    """Apply symmetric edge-padded moving average strictly within each video boundary."""
    if k <= 1:
        return np.asarray(arr, dtype=np.float32).copy()
    out = np.empty(len(arr), dtype=np.float32)
    pad = k // 2
    ker = np.ones(k, dtype=np.float64) / float(k)
    for i in range(len(offsets) - 1):
        s, e = int(offsets[i]), int(offsets[i + 1])
        seg = np.asarray(arr[s:e], dtype=np.float64)
        if len(seg) >= k:
            out[s:e] = np.convolve(np.pad(seg, pad, mode="edge"), ker, mode="valid").astype(
                np.float32
            )
        else:
            out[s:e] = seg.astype(np.float32)
    return out


def fit_dynamic_hybrid_gate(
    ref_logits,
    primary_logits,
    margins,
    abnormal,
    dev_indices,
    cls_logits_dict=None,
    epochs=60,
    lr=0.04,
    min_alpha=0.15,
    max_alpha=0.55,
    seed=234,
):
    """Fit compact DynamicHybridGate using bounded logit-space contrast & dev midpoint."""
    torch.manual_seed(int(seed))
    e2e_center = compute_e2e_midpoint(primary_logits, abnormal, dev_indices)
    gate_model = DynamicHybridGate(in_dim=6, min_alpha=min_alpha, max_alpha=max_alpha)

    items = []
    all_feats = []
    for idx in dev_indices:
        i = int(idx)
        r = torch.as_tensor(ref_logits[i], dtype=torch.float32)
        e = torch.as_tensor(primary_logits[i], dtype=torch.float32) - e2e_center
        m = torch.as_tensor(margins[i], dtype=torch.float32)
        c = (
            torch.as_tensor(cls_logits_dict[i], dtype=torch.float32)
            if cls_logits_dict is not None and i in cls_logits_dict
            else None
        )
        y = float(abnormal[i])
        all_feats.append(gate_model.build_features(r, e, m, c))
        items.append((r, e, m, c, y))

    cat_feats = torch.cat(all_feats, dim=0)
    gate_model.feat_mean.copy_(cat_feats.mean(dim=0))
    gate_model.feat_std.copy_(cat_feats.std(dim=0).clamp_min(1e-4))
    opt = torch.optim.AdamW(gate_model.parameters(), lr=lr, weight_decay=0.10)

    for _ in range(int(epochs)):
        opt.zero_grad()
        top_logits, ys, norm_fps, logit_contrasts = [], [], [], []
        for r, e, m, c, y in items:
            blended, _ = gate_model(r, e, m, c)
            t = len(blended)
            k = 1 + t // 16
            top_k_mean = blended.topk(k).values.mean()
            top_logits.append(top_k_mean)
            ys.append(y)
            if y < 0.5:
                norm_fps.append(blended.sigmoid().mean())
            elif t >= 8:
                kb = max(1, t // 4)
                # Anchor bottom candidates by E2E ranking with bounded tanh separation.
                bot_idx = torch.argsort(e)[:kb]
                logit_contrasts.append(torch.tanh((top_k_mean - blended[bot_idx].mean()) / 6.0))
        t_top = torch.stack(top_logits)
        t_y = torch.tensor(ys, dtype=torch.float32)
        loss = F.binary_cross_entropy_with_logits(t_top, t_y)
        abn_top = t_top[t_y > 0.5]
        norm_top = t_top[t_y < 0.5]
        if len(abn_top) > 0 and len(norm_top) > 0:
            pair_diff = abn_top[:, None] - norm_top[None, :]
            loss = loss + 0.5 * F.softplus(2.5 - pair_diff).mean()
        if norm_fps:
            loss = loss + 0.12 * torch.stack(norm_fps).mean()
        if logit_contrasts:
            loss = loss - 0.35 * torch.stack(logit_contrasts).mean()
        loss.backward()
        opt.step()

    gate_model.eval()
    return gate_model, e2e_center


def predict_dynamic_hybrid_gate(
    gate_model, ref_arr, e2e_arr, margin_arr, offsets, e2e_center, cls_arr=None
):
    """Run DynamicHybridGate strictly per-video so video length features remain accurate."""
    out = np.empty(len(ref_arr), dtype=np.float32)
    gates = np.empty(len(ref_arr), dtype=np.float32)
    gate_model.eval()
    with torch.no_grad():
        for i in range(len(offsets) - 1):
            s, e = int(offsets[i]), int(offsets[i + 1])
            r_t = torch.as_tensor(ref_arr[s:e], dtype=torch.float32)
            e_t = torch.as_tensor(e2e_arr[s:e] - e2e_center, dtype=torch.float32)
            m_t = torch.as_tensor(margin_arr[s:e], dtype=torch.float32)
            c_t = (
                torch.as_tensor(cls_arr[s:e], dtype=torch.float32)
                if cls_arr is not None
                else None
            )
            z_t, g_t = gate_model(r_t, e_t, m_t, c_t)
            out[s:e] = z_t.numpy().astype(np.float32)
            gates[s:e] = g_t.numpy().astype(np.float32)
    return out, gates
