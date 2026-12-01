"""CPU unit and end-to-end tests for V32 Lossless V0 Inference Caching (Bước 1)."""

import csv as _csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import types as _types
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, softmax
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
V32_DIR = ROOT / "versions/_dev/v32"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_f821(code_text, label):
    proc = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--ignore-noqa", "--select", "F821", "-"],
        input=code_text,
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, f"{label} F821 failed:\n{proc.stdout}{proc.stderr}"


class _MockGCN(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_f, out_f) * 0.05)
        self.res = (
            nn.Identity()
            if in_f == out_f
            else nn.Conv1d(in_f, out_f, kernel_size=5, padding=2)
        )

    def forward(self, x, adj):
        out = adj.matmul(x.matmul(self.weight))
        if isinstance(self.res, nn.Conv1d):
            return out + self.res(x.transpose(1, 2)).transpose(1, 2)
        return out + self.res(x)


class _MockBlock(nn.Module):
    def __init__(self, width, heads, attn_mask):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, heads)
        self.ln_1 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(width, width * 2)),
            ("gelu", nn.GELU()),
            ("c_proj", nn.Linear(width * 2, width)),
        ]))
        self.ln_2 = nn.LayerNorm(width)
        self.attn_mask = attn_mask

    def forward(self, inp):
        x, pmask = inp
        mask = self.attn_mask.to(device=x.device) if self.attn_mask is not None else None
        x = x + self.attn(self.ln_1(x), self.ln_1(x), self.ln_1(x), need_weights=False, attn_mask=mask)[0]
        x = x + self.mlp(self.ln_2(x))
        return (x, pmask)


class _CountingMockCLIPVAD(nn.Module):
    """CPU-compatible CLIPVAD matching upstream module names and counting text/disAdj calls."""

    def __init__(
        self,
        num_class=7,
        embed_dim=32,
        visual_length=32,
        visual_width=32,
        visual_head=1,
        visual_layers=1,
        attn_window=8,
        prompt_prefix=4,
        prompt_postfix=4,
        device="cpu",
    ):
        super().__init__()
        self.num_class = num_class
        self.visual_length = visual_length
        self.visual_width = visual_width
        self.embed_dim = embed_dim
        self.attn_window = attn_window
        self.prompt_prefix = prompt_prefix
        self.prompt_postfix = prompt_postfix
        self.device = device
        self.text_encode_calls = 0
        self.disadj_calls = 0

        mask = torch.full((visual_length, visual_length), float("-inf"))
        for i in range(0, visual_length, attn_window):
            mask[i : min(visual_length, i + attn_window), i : min(visual_length, i + attn_window)] = 0.0
        self.temporal = nn.Module()
        self.temporal.resblocks = nn.Sequential(
            *[_MockBlock(visual_width, visual_head, mask.clone()) for _ in range(visual_layers)]
        )
        half = visual_width // 2
        self.gc1 = _MockGCN(visual_width, half)
        self.gc2 = _MockGCN(half, half)
        self.gc3 = _MockGCN(visual_width, half)
        self.gc4 = _MockGCN(half, half)
        self.linear = nn.Linear(visual_width, visual_width)
        self.gelu = nn.GELU()
        self.mlp1 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 2)),
            ("gelu", nn.GELU()),
            ("c_proj", nn.Linear(visual_width * 2, visual_width)),
        ]))
        self.mlp2 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 2)),
            ("gelu", nn.GELU()),
            ("c_proj", nn.Linear(visual_width * 2, visual_width)),
        ]))
        self.classifier = nn.Linear(visual_width, 1)
        self.frame_position_embeddings = nn.Embedding(visual_length, visual_width)
        self.text_prompt_embeddings = nn.Embedding(77, embed_dim)
        self.clipmodel = nn.Sequential(nn.Linear(embed_dim, embed_dim, bias=False))
        for p in self.clipmodel.parameters():
            p.requires_grad = False

    def encode_textprompt(self, text):
        self.text_encode_calls += 1
        dev = self.text_prompt_embeddings.weight.device
        idx = torch.arange(len(text), device=dev) % 77
        return self.clipmodel(self.text_prompt_embeddings(idx))

    def adj4(self, x, lengths):
        xn = F.normalize(x, dim=-1, eps=1e-6)
        sim = torch.bmm(xn, xn.transpose(1, 2))
        out = torch.zeros_like(sim)
        for i in range(x.shape[0]):
            ln = int(lengths[i])
            out[i, :ln, :ln] = F.softmax(F.threshold(sim[i, :ln, :ln], 0.7, 0.0), dim=-1)
        return out

    def _dis_adj(self, bsz, t_max, dev):
        self.disadj_calls += 1
        idx = torch.arange(t_max, device=dev, dtype=torch.float32)
        dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
        denom = torch.exp(torch.tensor(1.0, device=dev, dtype=torch.float32))
        return torch.exp(-dist / denom).unsqueeze(0).repeat(bsz, 1, 1)

    def encode_video(self, images, padding_mask, lengths):
        del padding_mask
        bsz, t_max, _ = images.shape
        dev = images.device
        pos = self.frame_position_embeddings(
            torch.arange(t_max, device=dev).unsqueeze(0).expand(bsz, -1)
        ).permute(1, 0, 2)
        x, _ = self.temporal.resblocks((images.to(torch.float).permute(1, 0, 2) + pos, None))
        x = x.permute(1, 0, 2)
        adj = self.adj4(x, lengths)
        dis = self._dis_adj(bsz, t_max, dev)
        x1 = self.gelu(self.gc2(self.gelu(self.gc1(x, adj)), adj))
        x2 = self.gelu(self.gc4(self.gelu(self.gc3(x, dis)), dis))
        return self.linear(torch.cat((x1, x2), dim=2))

    def forward(self, visual, padding_mask, text, lengths):
        v = self.encode_video(visual, padding_mask, lengths)
        logits1 = self.classifier(v + self.mlp2(v))
        text_ori = self.encode_textprompt(text)
        vis_attn = logits1.permute(0, 2, 1) @ v
        vis_attn = vis_attn / vis_attn.norm(dim=-1, keepdim=True)
        tf = text_ori.unsqueeze(0).expand(v.shape[0], len(text), -1) + vis_attn.expand(-1, len(text), -1)
        tf = tf + self.mlp1(tf)
        vn = v / v.norm(dim=-1, keepdim=True)
        tn = tf / tf.norm(dim=-1, keepdim=True)
        logits2 = (vn @ tn.type(vn.dtype).permute(0, 2, 1)) / 0.07
        return text_ori, logits1, logits2


def test_v32_notebook_matches_builder_compiles_and_passes_f821():
    nb = json.loads((ROOT / "versions/V32.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 4

    payload = "".join(nb["cells"][2]["source"])
    scope = {}
    exec(payload, scope)
    assert scope["SOURCES"]["lossless_cache.py"] == (V32_DIR / "lossless_cache.py").read_text(
        encoding="utf-8"
    )
    assert scope["SOURCES"]["pipeline_profiler.py"] == (
        ROOT / "versions/_dev/common/clip_vad/pipeline_profiler.py"
    ).read_text(encoding="utf-8")
    assert scope["SOURCES"]["replay.py"] == (ROOT / "versions/_dev/v24/replay.py").read_text(
        encoding="utf-8"
    )

    cfg = {}
    exec("".join(nb["cells"][1]["source"]), cfg)
    assert cfg["DATASETS"] == ("ucf", "xd")
    assert cfg["RUN_MODE"] == "smoke"
    assert cfg["V32_CONFIG"]["modes"] == ("v0_uncached", "v0_cache_text", "v0_cache_text_disadj")
    assert cfg["V32_CONFIG"]["target_latency_reduction_pct"] == 50.0
    assert "TRAIN_ROOTS" not in cfg

    code = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"V32:cell{idx}", "exec")
    _check_f821(code, "V32.ipynb")

    v32_header = "\n".join([
        "from pathlib import Path",
        "INPUT = Path('/kaggle/input')",
        "WORK = Path('/kaggle/working')",
        "CLIP_WEIGHTS = None",
        "LATENCY_WARMUP = 1",
        "LATENCY_REPEATS = 1",
        "SMOKE_ONLY = True",
        "SRC_REPO = Path('/tmp/src')",
        "OUTPUT = Path('/tmp/out')",
        "OUT_ROOT = Path('/tmp/out_root')",
        "PREFIX = 'ucf'",
        "DATA_ROOT = None",
        "FEATURE_ZIP = None",
        "V0_PATH = Path('/tmp/v0.pth')",
        "V0_SHA256 = 'abc'",
        "V0_RUN_JSON = Path('/tmp/run.json')",
        "RUN_MODE = 'smoke'",
        "SEED = 234",
        "V32_CONFIG = {'modes': ('v0_uncached', 'v0_cache_text', 'v0_cache_text_disadj'), "
        "'logit_tol': 1e-5, 'target_latency_reduction_pct': 50.0, "
        "'profile_latency_videos': 4, 'trace_error_videos': 4}",
    ])
    _check_f821(v32_header + "\n\n" + scope["V32_RUNNER"], "V32_RUNNER")

    # Verify UCF_RUNNER and XD_RUNNER pass F821 with the exact keys injected by V32's DRIVER.
    driver_src = "".join(nb["cells"][3]["source"])
    assert '"FEATURE_ZIP": FEATURE_ZIPS["ucf"]' in driver_src
    v0_ucf_header = "\n".join([
        "from pathlib import Path",
        "INPUT = Path('/kaggle/input')",
        "WORK = Path('/kaggle/working')",
        "SRC_REPO = Path('/tmp/src')",
        "CLIP_WEIGHTS = None",
        "LATENCY_WARMUP = 1",
        "LATENCY_REPEATS = 1",
        "SMOKE_ONLY = True",
        "DATA_ROOT = None",
        "FEATURE_ZIP = None",
        "CHECKPOINT = Path('/tmp/v0.pth')",
        "OUTPUT = Path('/tmp/out')",
        "VARIANT = 'v0'",
        "HEAD_PATH = None",
        "STRENGTH = 0.0",
        "USE_TEMPORAL = False",
    ])
    v0_xd_header = v0_ucf_header + "\nREFERENCE_MANIFEST = None\nREQUIRE_PACK_MANIFEST = True\nRUN_MODE = 'full'"
    _check_f821(v0_ucf_header + "\n\n" + scope["UCF_RUNNER"], "UCF_RUNNER")
    _check_f821(v0_xd_header + "\n\n" + scope["XD_RUNNER"], "XD_RUNNER")


def test_v32_lossless_cache_exact_parity_call_counts_and_train_invalidation():
    lc = _load_module("v32_lc_unit", V32_DIR / "lossless_cache.py")
    torch.manual_seed(42)
    prompts = ["normal", "fighting", "shooting", "riot", "abuse", "car accident", "explosion"]
    base = _CountingMockCLIPVAD(num_class=7, embed_dim=32, visual_length=32, visual_width=32)
    wrapper = lc.LosslessCachedVadCLIP(base)
    wrapper.eval()

    x = torch.randn(3, 32, 32)
    lens = torch.tensor([1, 17, 32], dtype=torch.long)

    with torch.inference_mode():
        # 1. Uncached baseline calls both text encoder and disAdj every forward.
        info_u = wrapper.configure_mode("v0_uncached")
        assert info_u["total_cache_bytes"] == 0 and info_u["total_cache_build_ms"] == 0.0
        base.text_encode_calls = 0
        base.disadj_calls = 0
        t_u, l1_u, l2_u = wrapper(x, None, prompts, lens)
        assert base.text_encode_calls == 1 and base.disadj_calls == 1

        # 2. Text-only cache calls text encoder ONCE during setup and ZERO times across 3 forwards.
        base.text_encode_calls = 0
        base.disadj_calls = 0
        info_t = wrapper.configure_mode("v0_cache_text", prompt_text=prompts)
        assert base.text_encode_calls == 1 and base.disadj_calls == 0
        assert info_t["text_cache_bytes"] == 7 * 32 * 4 and info_t["disadj_cache_bytes"] == 0
        for _ in range(3):
            t_t, l1_t, l2_t = wrapper(x, None, prompts, lens)
        assert base.text_encode_calls == 1 and base.disadj_calls == 3
        assert torch.allclose(t_u, t_t, atol=1e-6)
        assert torch.allclose(l1_u, l1_t, atol=1e-6)
        assert torch.allclose(l2_u, l2_t, atol=1e-5)

        # 3. Text + disAdj cache calls each ONCE during setup and ZERO times across 3 forwards.
        base.text_encode_calls = 0
        base.disadj_calls = 0
        info_td = wrapper.configure_mode(
            "v0_cache_text_disadj", prompt_text=prompts, seq_len=32, device=torch.device("cpu")
        )
        assert base.text_encode_calls == 1 and base.disadj_calls == 1
        assert info_td["text_cache_bytes"] == 7 * 32 * 4
        assert info_td["disadj_cache_bytes"] == 32 * 32 * 4
        for _ in range(3):
            t_td, l1_td, l2_td = wrapper(x, None, prompts, lens)
        assert base.text_encode_calls == 1 and base.disadj_calls == 1
        assert torch.allclose(t_u, t_td, atol=1e-6)
        assert torch.allclose(l1_u, l1_td, atol=1e-6)
        assert torch.allclose(l2_u, l2_td, atol=1e-5)

        # 4. forward_profiled matches forward() identically.
        prof = wrapper.forward_profiled(x, prompts, lens, use_text_cache=True, return_snapshots=True)
        assert torch.allclose(prof["logits1"], l1_u, atol=1e-6)
        assert torch.allclose(prof["logits2"], l2_u, atol=1e-5)
        assert base.text_encode_calls == 1 and base.disadj_calls == 1

    # 5. Switching to .train() auto-clears all caches and refuses caching in train mode.
    wrapper.train()
    assert not wrapper.use_text_cache and not wrapper.use_disadj_cache
    assert wrapper._cached_text_ori is None and wrapper._cached_disadj_base is None
    try:
        wrapper.cache_text_features(prompts)
        raise AssertionError("Expected RuntimeError when caching text in train mode")
    except RuntimeError:
        pass
    t_tr, l1_tr, l2_tr = wrapper(x, None, prompts, lens)
    (l1_tr.mean() + l2_tr.mean() + t_tr.mean()).backward()
    assert base.text_prompt_embeddings.weight.grad is not None
    assert base.text_prompt_embeddings.weight.grad.abs().sum() > 0


def test_v32_verify_branch_parity_exact_and_perturbation():
    lc = _load_module("v32_lc_par", V32_DIR / "lossless_cache.py")
    rng = np.random.default_rng(7)
    ref_c = rng.standard_normal(40).astype(np.float32)
    ref_a = rng.standard_normal((40, 7)).astype(np.float32)
    gt = np.zeros(40 * 16, dtype=np.int64)
    gt[64:160] = 1

    par_ok = lc.verify_branch_parity(ref_c, ref_a, ref_c.copy(), ref_a.copy(), gt=gt, tol_logits=1e-5)
    assert par_ok["within_tolerance"] is True
    assert par_ok["exact_bit_equal_C"] is True and par_ok["exact_bit_equal_A"] is True
    assert par_ok["exact_rank_equal_C"] is True and par_ok["exact_rank_equal_A"] is True
    assert par_ok["spearman_C"] == 1.0 and par_ok["spearman_A"] == 1.0
    assert par_ok["top1pct_overlap_C"] == 1.0 and par_ok["top1pct_overlap_A"] == 1.0
    assert par_ok["C_roc_auc_diff_pp"] == 0.0 and par_ok["A_ap_diff_pp"] == 0.0

    # Smoke mode (gt=None) still checks raw logits & rank parity cleanly.
    par_smoke = lc.verify_branch_parity(ref_c, ref_a, ref_c.copy(), ref_a.copy(), gt=None)
    assert par_smoke["within_tolerance"] is True and par_smoke["C_roc_auc_diff_pp"] is None

    # Perturbation beyond tolerance must fail within_tolerance.
    bad_c = ref_c.copy()
    bad_c[0] += 1e-2
    par_bad = lc.verify_branch_parity(ref_c, ref_a, bad_c, ref_a.copy(), gt=gt, tol_logits=1e-5)
    assert par_bad["within_tolerance"] is False and par_bad["max_abs_diff_C_logits"] > 1e-3


def test_v32_end_to_end_run_pipeline_ucf_and_xd_full_and_smoke(tmp_path):
    """Execute real V32_RUNNER.run_pipeline() on synthetic UCF & XD in full and smoke modes."""
    nb = json.loads((ROOT / "versions/V32.ipynb").read_text(encoding="utf-8"))
    nb_scope = {}
    exec("".join(nb["cells"][2]["source"]), nb_scope)
    v32_runner_src = nb_scope["V32_RUNNER"]
    replay_mod = _load_module("v24_replay_v32_e2e", ROOT / "versions/_dev/v24/replay.py")

    rng = np.random.default_rng(321)
    shared_input = tmp_path / "kaggle_input"
    shared_input.mkdir()

    src_repo = tmp_path / "src_repo"
    (src_repo / "src" / "clip").mkdir(parents=True)
    (src_repo / "src" / "utils").mkdir(parents=True)
    (src_repo / "list").mkdir(parents=True)
    (src_repo / "src" / "clip" / "clip.py").write_text("# mock clip\n", encoding="utf-8")
    (src_repo / "src" / "utils" / "tools.py").write_text(
        "import torch\n"
        "def get_batch_mask(lengths, maxlen):\n"
        "    return torch.arange(maxlen).unsqueeze(0) >= lengths.unsqueeze(1)\n",
        encoding="utf-8",
    )
    (src_repo / "src" / "model.py").write_text(
        """
from collections import OrderedDict
import torch
from torch import nn
from torch.nn import functional as F

class _GCN(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_f, out_f) * 0.02)
        self.res = nn.Identity() if in_f == out_f else nn.Conv1d(in_f, out_f, kernel_size=5, padding=2)
    def forward(self, x, adj):
        o = adj.matmul(x.matmul(self.weight))
        return o + (self.res(x.transpose(1, 2)).transpose(1, 2) if isinstance(self.res, nn.Conv1d) else self.res(x))

class _Blk(nn.Module):
    def __init__(self, w, h, mask):
        super().__init__()
        self.attn = nn.MultiheadAttention(w, h)
        self.ln_1 = nn.LayerNorm(w)
        self.mlp = nn.Sequential(OrderedDict([("c_fc", nn.Linear(w, w)), ("gelu", nn.GELU()), ("c_proj", nn.Linear(w, w))]))
        self.ln_2 = nn.LayerNorm(w)
        self.attn_mask = mask
    def forward(self, inp):
        x, pm = inp
        m = self.attn_mask.to(device=x.device)
        x = x + self.attn(self.ln_1(x), self.ln_1(x), self.ln_1(x), need_weights=False, attn_mask=m)[0]
        x = x + self.mlp(self.ln_2(x))
        return (x, pm)

class CLIPVAD(nn.Module):
    def __init__(self, num_class, embed_dim, visual_length, visual_width, visual_head,
                 visual_layers, attn_window, prompt_prefix, prompt_postfix, device):
        super().__init__()
        self.num_class = num_class
        self.visual_length = visual_length
        self.visual_width = visual_width
        self.embed_dim = embed_dim
        self.device = device
        mask = torch.full((visual_length, visual_length), float("-inf"))
        for i in range(0, visual_length, attn_window):
            mask[i:min(visual_length, i + attn_window), i:min(visual_length, i + attn_window)] = 0.0
        self.temporal = nn.Module()
        self.temporal.resblocks = nn.Sequential(*[_Blk(visual_width, visual_head, mask.clone()) for _ in range(visual_layers)])
        half = visual_width // 2
        self.gc1 = _GCN(visual_width, half)
        self.gc2 = _GCN(half, half)
        self.gc3 = _GCN(visual_width, half)
        self.gc4 = _GCN(half, half)
        self.linear = nn.Linear(visual_width, visual_width)
        self.gelu = nn.GELU()
        self.mlp1 = nn.Sequential(OrderedDict([("c_fc", nn.Linear(visual_width, visual_width)), ("gelu", nn.GELU()), ("c_proj", nn.Linear(visual_width, visual_width))]))
        self.mlp2 = nn.Sequential(OrderedDict([("c_fc", nn.Linear(visual_width, visual_width)), ("gelu", nn.GELU()), ("c_proj", nn.Linear(visual_width, visual_width))]))
        self.classifier = nn.Linear(visual_width, 1)
        self.frame_position_embeddings = nn.Embedding(visual_length, visual_width)
        self.text_prompt_embeddings = nn.Embedding(77, embed_dim)
        self.clipmodel = nn.Sequential(nn.Linear(embed_dim, embed_dim, bias=False))
        for p in self.clipmodel.parameters():
            p.requires_grad = False
    def encode_textprompt(self, text):
        dev = self.text_prompt_embeddings.weight.device
        idx = torch.arange(len(text), device=dev) % 77
        return self.clipmodel(self.text_prompt_embeddings(idx))
    def adj4(self, x, lengths):
        xn = F.normalize(x, dim=-1, eps=1e-6)
        sim = torch.bmm(xn, xn.transpose(1, 2))
        adj = torch.zeros_like(sim)
        for i in range(x.shape[0]):
            ln = int(lengths[i])
            adj[i, :ln, :ln] = F.softmax(F.threshold(sim[i, :ln, :ln], 0.7, 0.0), dim=-1)
        return adj
    def _dis_adj(self, bsz, t_max, dev):
        idx = torch.arange(t_max, device=dev, dtype=torch.float32)
        denom = torch.exp(torch.tensor(1.0, device=dev, dtype=torch.float32))
        return torch.exp(-(idx.unsqueeze(1) - idx.unsqueeze(0)).abs() / denom).unsqueeze(0).repeat(bsz, 1, 1)
    def encode_video(self, images, padding_mask, lengths):
        bsz, t_max, _ = images.shape
        dev = images.device
        pos = self.frame_position_embeddings(torch.arange(t_max, device=dev).unsqueeze(0).expand(bsz, -1)).permute(1, 0, 2)
        x, _ = self.temporal.resblocks((images.to(torch.float).permute(1, 0, 2) + pos, None))
        x = x.permute(1, 0, 2)
        adj = self.adj4(x, lengths)
        dis = self._dis_adj(bsz, t_max, dev)
        return self.linear(torch.cat((self.gelu(self.gc2(self.gelu(self.gc1(x, adj)), adj)),
                                      self.gelu(self.gc4(self.gelu(self.gc3(x, dis)), dis))), dim=2))
    def forward(self, visual, padding_mask, text, lengths):
        bsz = visual.shape[0]
        v = self.encode_video(visual, padding_mask, lengths)
        logits1 = self.classifier(v + self.mlp2(v))
        text_ori = self.encode_textprompt(text)
        va = logits1.permute(0, 2, 1) @ v
        va = va / va.norm(dim=-1, keepdim=True)
        tf = text_ori.unsqueeze(0).expand(bsz, len(text), -1) + va.expand(-1, len(text), -1)
        tf = tf + self.mlp1(tf)
        vn = v / v.norm(dim=-1, keepdim=True)
        tn = tf / tf.norm(dim=-1, keepdim=True)
        logits2 = (vn @ tn.type(vn.dtype).permute(0, 2, 1)) / 0.07
        return text_ori, logits1, logits2
""",
        encoding="utf-8",
    )

    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    for name, source in nb_scope["SOURCES"].items():
        (scripts_dir / name).write_text(source, encoding="utf-8")

    class _CudaProxy:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def set_device(_d):
            return None

        @staticmethod
        def manual_seed_all(_s):
            return None

        @staticmethod
        def empty_cache():
            return None

    class _TorchCPUProxy:
        cuda = _CudaProxy()

        @staticmethod
        def device(arg):
            return torch.device("cpu") if str(arg).startswith("cuda") else torch.device(arg)

        def __getattr__(self, name):
            return getattr(torch, name)

    sys.path.insert(0, str(scripts_dir))
    try:
        import lossless_cache as lc_mod
        import pipeline_profiler as pp_mod

        orig_specs = {k: dict(v) for k, v in lc_mod.DATASET_SPECS.items()}
        for k in ("ucf", "xd"):
            lc_mod.DATASET_SPECS[k]["visual_length"] = 32
            lc_mod.DATASET_SPECS[k]["attn_window"] = 8

        try:
            mock_model_mod = _load_module("mock_v32_clipvad", src_repo / "src" / "model.py")
            for ds, te_csv, gt_fn, crop_te, normal_lbl, abn_lbls in (
                ("ucf", "ucf_test.csv", "gt_ucf.npy", 5, "Normal", ["Abuse", "Robbery"]),
                ("xd", "xd_test.csv", "gt.npy", 0, "A", ["B1", "B2"]),
            ):
                (src_repo / "src" / f"{ds}_option.py").write_text(
                    f"import argparse\nparser = argparse.ArgumentParser()\n"
                    f"parser.add_argument('--test-list', default='{te_csv}')\n",
                    encoding="utf-8",
                )
                te_dir = shared_input / f"{ds}_test_clips"
                te_dir.mkdir()
                te_rows, v0_videos, gt_parts, clips = [], [], [], []
                for vid_i in range(4):
                    lbl = normal_lbl if vid_i < 2 else abn_lbls[vid_i - 2]
                    stem = f"v={ds}_te_{vid_i:02d}" if (ds == "xd" and vid_i % 2 == 0) else f"Movie_{ds}_{vid_i:02d}"
                    steps = 40 if vid_i == 3 else 18
                    fn = f"{stem}__{crop_te}.npy"
                    arr = rng.standard_normal((steps, 512)).astype(np.float16)
                    np.save(te_dir / fn, arr)
                    sha = hashlib.sha256((te_dir / fn).read_bytes()).hexdigest()
                    te_rows.append({"path": f"{ds}_test_clips/{fn}", "label": lbl})
                    v0_videos.append({
                        "id": stem,
                        "official_path": f"{ds}_test_clips/{fn}",
                        "feature_name": fn,
                        "feature_sha256": sha,
                        "steps": steps,
                        "label": lbl,
                    })
                    clips.append(arr.astype(np.float32))
                    gt_v = np.zeros(steps * 16, dtype=np.int64)
                    if lbl != normal_lbl:
                        gt_v[32:96] = 1
                    gt_parts.append(gt_v)
                with (src_repo / "list" / te_csv).open("w", newline="", encoding="utf-8") as fh:
                    w = _csv.DictWriter(fh, fieldnames=["path", "label"])
                    w.writeheader()
                    w.writerows(te_rows)
                gt_all = np.concatenate(gt_parts)
                np.save(src_repo / "list" / gt_fn, gt_all)

                sp = lc_mod.get_dataset_spec(ds)
                v0_inst = mock_model_mod.CLIPVAD(
                    len(sp["classes"]),
                    sp["visual_width"],
                    sp["visual_length"],
                    sp["visual_width"],
                    sp["visual_head"],
                    sp["visual_layers"],
                    sp["attn_window"],
                    sp["prompt_prefix"],
                    sp["prompt_postfix"],
                    torch.device("cpu"),
                )
                v0_inst.eval()
                v0_ckpt_p = tmp_path / f"v0_{ds}.pth"
                torch.save(v0_inst.state_dict(), v0_ckpt_p)
                v0_ckpt_sha = hashlib.sha256(v0_ckpt_p.read_bytes()).hexdigest()

                # Generate canonical upstream v0 predictions.npz for upstream parity verification.
                v0_dir = tmp_path / f"v0_ref_{ds}"
                v0_dir.mkdir()
                v0_run_json = v0_dir / "run.json"
                v0_run_json.write_text(json.dumps({"videos": v0_videos}), encoding="utf-8")
                prompts = list(sp["label_map"].values())
                rc_ref, ra_ref = [], []
                with torch.inference_mode():
                    for c_arr in clips:
                        cw, ln = lc_mod.split_windows_np(c_arr, sp["visual_length"])
                        _, l1, l2 = v0_inst(torch.from_numpy(cw), None, prompts, torch.from_numpy(ln))
                        rc_ref.append(l1.reshape(-1)[: len(c_arr)].numpy().astype(np.float32))
                        ra_ref.append(l2.reshape(-1, l2.shape[-1])[: len(c_arr)].numpy().astype(np.float32))
                np.savez_compressed(
                    v0_dir / "predictions.npz",
                    C_logits=np.concatenate(rc_ref),
                    A_logits=np.concatenate(ra_ref),
                )

                for run_mode in ("smoke", "full"):
                    out_root = tmp_path / f"out_{ds}_{run_mode}"
                    bench_out = out_root / "cache_benchmark"
                    ns = {
                        "__name__": f"v32_runner_{ds}_{run_mode}",
                        "INPUT": shared_input,
                        "WORK": tmp_path / "work",
                        "CLIP_WEIGHTS": None,
                        "LATENCY_WARMUP": 0,
                        "LATENCY_REPEATS": 2,
                        "SMOKE_ONLY": run_mode == "smoke",
                        "SRC_REPO": src_repo,
                        "OUTPUT": bench_out,
                        "OUT_ROOT": out_root,
                        "PREFIX": ds,
                        "DATA_ROOT": shared_input / f"{ds}_test_clips",
                        "FEATURE_ZIP": None,
                        "V0_PATH": v0_ckpt_p,
                        "V0_SHA256": v0_ckpt_sha,
                        "V0_RUN_JSON": v0_run_json,
                        "RUN_MODE": run_mode,
                        "SEED": 234,
                        "V32_CONFIG": {
                            "modes": ("v0_uncached", "v0_cache_text", "v0_cache_text_disadj"),
                            "logit_tol": 1e-5,
                            "target_latency_reduction_pct": 50.0,
                            "profile_latency_videos": 4,
                            "trace_error_videos": 4,
                        },
                    }
                    exec(compile(v32_runner_src, f"v32_{ds}_{run_mode}", "exec"), ns)
                    ns["torch"] = _TorchCPUProxy()
                    ns["_ensure_clip_weights"] = lambda: None
                    ns["subprocess"] = _types.SimpleNamespace(run=lambda *a, **kw: None)
                    ns["run_pipeline"]()

                    bsum = json.loads(
                        (bench_out / "cache_benchmark_summary.json").read_text(encoding="utf-8")
                    )
                    assert (bench_out / "cache_benchmark_table.csv").is_file()
                    assert set(bsum["reports"].keys()) == {
                        "v0_uncached",
                        "v0_cache_text",
                        "v0_cache_text_disadj",
                    }
                    for mode_name, par in bsum["parity_vs_v0_uncached"].items():
                        assert par["within_tolerance"] is True, f"{ds}/{mode_name}: {par}"
                        assert par["spearman_C"] > 0.999999
                        assert par["spearman_A"] > 0.999999
                    assert (
                        out_root / "diagnostics" / "v0_uncached" / "stage_latency_breakdown.csv"
                    ).is_file()
                    assert (
                        out_root / "diagnostics" / "v0_cache_text_disadj" / "stage_latency_summary.json"
                    ).is_file()

                    if run_mode == "full":
                        assert bsum["upstream_v0_parity"]["within_tolerance"] is True
                        assert bsum["traced_videos"] == 2
                        # Verify collect_latency() and collect_reports() work alongside canonical v0.
                        import benchmark_reporting as br_mod
                        import latency_inference as li_mod

                        v0_lat_dir = out_root / "v0" / "full"
                        v0_lat_dir.mkdir(parents=True, exist_ok=True)
                        ref_lat_path = out_root / "v0_uncached" / "full" / "run_v32" / "latency_summary.json"
                        v0_lat_obj = json.loads(ref_lat_path.read_text(encoding="utf-8"))
                        v0_lat_obj["variant"] = "v0"
                        (v0_lat_dir / "latency_summary.json").write_text(
                            json.dumps(v0_lat_obj, indent=2), encoding="utf-8"
                        )
                        ref_run_path = out_root / "v0_uncached" / "full" / "run_v32" / "run.json"
                        v0_run_obj = json.loads(ref_run_path.read_text(encoding="utf-8"))
                        v0_run_obj["variant"] = "v0"
                        (v0_lat_dir / "run.json").write_text(
                            json.dumps(v0_run_obj, indent=2), encoding="utf-8"
                        )
                        collected_lat = li_mod.collect_latency(out_root)
                        assert len(collected_lat) == 4
                        assert (out_root / "latency_comparison.csv").is_file()
                        br_mod.collect_reports(out_root)
                        assert (out_root / "benchmark_summary.csv").is_file()

                        for vname, rel in bsum["reports"].items():
                            rpath = out_root / rel
                            rep = json.loads(rpath.read_text(encoding="utf-8"))
                            data, _ = replay_mod.load_predictions(
                                rpath.with_name("predictions.npz"), ds, vname
                            )
                            v_diag = out_root / "diagnostics" / vname
                            res = replay_mod.analyze(data, ds, v_diag)
                            lat_s = json.loads(
                                (v_diag / "stage_latency_summary.json").read_text(encoding="utf-8")
                            )
                            attr_r = pp_mod.load_attribution_csv(
                                v_diag / "stage_error_attribution.csv"
                            )
                            pp_mod.generate_characteristic_report(
                                data, ds, vname, v_diag,
                                stage_latency_summary=lat_s, attr_rows=attr_r, maxlen=32,
                            )
                            assert (v_diag / "characteristic_summary.csv").is_file()
                            assert (v_diag / "stage_evidence.csv").is_file()
                            assert (v_diag / "ERROR_ANALYSIS.md").is_file()
                            if ds == "ucf":
                                np.testing.assert_allclose(
                                    res["roc_auc"],
                                    rep["metrics"]["classification"]["roc_auc"],
                                    atol=1e-10,
                                )
                            else:
                                np.testing.assert_allclose(
                                    res["ap"],
                                    rep["metrics"]["branch_2"]["frame_ap"],
                                    atol=1e-10,
                                )
                            np.testing.assert_allclose(expit(data["C_logits"]), data["scores"][:, 0], atol=2e-6)
                            np.testing.assert_allclose(
                                1.0 - softmax(data["A_logits"], axis=-1)[:, 0],
                                data["scores"][:, 1],
                                atol=2e-6,
                            )
        finally:
            lc_mod.DATASET_SPECS.update(orig_specs)
    finally:
        if str(scripts_dir) in sys.path:
            sys.path.remove(str(scripts_dir))
        for k in (
            "lossless_cache",
            "pipeline_profiler",
            "benchmark_reporting",
            "latency_inference",
        ):
            sys.modules.pop(k, None)
