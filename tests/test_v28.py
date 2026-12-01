"""Tests for V28 XD-Violence Tri-Modal (CLIP + I3D + VGGish Audio) & Dual-Memory WSVAD."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from scipy.special import expit, softmax
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
V28_DIR = ROOT / "versions/_dev/v28"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_v28_notebook_matches_builder_compiles_and_passes_f821():
    nb = json.loads((ROOT / "versions/V28.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 4

    payload = "".join(nb["cells"][2]["source"])
    scope = {}
    exec(payload, scope)
    assert scope["SOURCES"]["tri_inputs.py"] == (V28_DIR / "tri_inputs.py").read_text(
        encoding="utf-8"
    )
    assert scope["SOURCES"]["trimodal_vad.py"] == (V28_DIR / "trimodal_vad.py").read_text(
        encoding="utf-8"
    )
    assert scope["SOURCES"]["replay.py"] == (
        ROOT / "versions/_dev/v24/replay.py"
    ).read_text(encoding="utf-8")

    cfg = {}
    exec("".join(nb["cells"][1]["source"]), cfg)
    assert cfg["DATASETS"] == ("xd",)
    assert cfg["RUN_MODE"] == "smoke"
    assert set(cfg["TRAIN_MANIFESTS"]) == {"xd"}

    code = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"V28:cell{idx}", "exec")
    proc = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--ignore-noqa", "--select", "F821", "-"],
        input=code,
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_tri_inputs_discovers_i3d_and_vggish_zip_and_dirs(tmp_path):
    ti = _load_module("v28_ti", V28_DIR / "tri_inputs.py")
    assert ti.canonical_xd_stem("a/b/v=abc_x23_0_x3D_1_label_A__0.npy") == "v=abc#0=1_label_a"
    assert (
        ti.canonical_xd_stem("vggish-features/train/v=abc#0=1_label_A__vggish.npy")
        == "v=abc#0=1_label_a"
    )

    # Bogus 512-dim CLIP folders must be ignored by both 1024-dim I3D and 128-dim Audio stores.
    bogus = tmp_path / "clip/RGB"
    bogus.mkdir(parents=True)
    np.save(bogus / "x__0.npy", np.ones((5, 512), dtype=np.float32))

    i3d_tr = tmp_path / "xd_i3d/RGB"
    i3d_te = tmp_path / "xd_i3d/RGBTest"
    i3d_tr.mkdir(parents=True)
    i3d_te.mkdir(parents=True)
    np.save(i3d_tr / "v=vid1_x23_0_label_B2-0-0__0.npy", np.ones((8, 1024), dtype=np.float32))
    np.save(i3d_te / "v=t1_label_A__0.npy", np.ones((6, 1024), dtype=np.float32))

    aud_tmp = tmp_path / "aud_src"
    aud_tmp.mkdir()
    np.save(aud_tmp / "tr.npy", np.ones((7, 128), dtype=np.float32) * 2.0)
    np.save(aud_tmp / "te.npy", np.ones((6, 128), dtype=np.float32) * 3.0)
    with ZipFile(tmp_path / "vggish-features.zip", "w") as zf:
        zf.write(aud_tmp / "tr.npy", "vggish-features/train/v=vid1#0_label_B2-0-0__vggish.npy")
        zf.write(aud_tmp / "te.npy", "vggish-features/test/v=t1_label_A__vggish.npy")

    i3d_store = ti.I3DStore(tmp_path)
    aud_store = ti.AudioStore(tmp_path)
    try:
        a_tr = i3d_store.load_aligned("train", "v=vid1#0_label_b2-0-0", 8)
        v_tr = aud_store.load_aligned("train", "v=vid1#0_label_B2-0-0__0.npy", 8)
        assert a_tr.shape == (8, 1024) and a_tr.dtype == np.float16
        assert v_tr.shape == (8, 128) and v_tr.dtype == np.float16
        np.testing.assert_allclose(v_tr[-1], v_tr[-2])  # padded from 7 -> 8 steps

        with pytest.raises(ValueError, match="more than 4"):
            ti.align_feature_to_clip(np.ones((2, 128), dtype=np.float32), 8, 128, "bad")
    finally:
        i3d_store.close()
        aud_store.close()


def test_trimodal_model_zero_init_uncapped_range_and_dual_gradients():
    tm = _load_module("v28_tm", V28_DIR / "trimodal_vad.py")
    torch.manual_seed(1)
    # Use arbitrary length T=45 (not multiple of block_size=32) to test mask padding.
    clip = torch.randn(45, 512, dtype=torch.float32)
    i3d = torch.randn(45, 1024, dtype=torch.float32)
    aud = torch.randn(45, 128, dtype=torch.float32)
    base = torch.full((45,), 3.0, dtype=torch.float32)

    # 1. Residual mode: exact V7 identity at init, then all streams + memory update over 2 steps.
    res_m = tm.V28TriModalModel(use_audio=True, residual_mode=True)
    res_m.eval()
    with torch.no_grad():
        z0, cls0, _ = res_m(clip, i3d, audio=aud, base_logits=base)
        assert cls0 is None
        torch.testing.assert_close(z0, base, atol=0, rtol=0)

    res_m.train()
    opt = torch.optim.AdamW(res_m.parameters(), lr=1e-2)
    init_c = res_m.clip_proj[0].weight.detach().clone()
    init_i = res_m.i3d_proj[0].weight.detach().clone()
    init_g = res_m.vis_global.q_proj.weight.detach().clone()
    init_a = res_m.aud_proj[0].weight.detach().clone()
    init_mn = res_m.memory.mem_norm.detach().clone()
    init_ma = res_m.memory.mem_abn.detach().clone()

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out_abn = res_m(clip, i3d, audio=aud, base_logits=base)
        out_nrm = res_m(clip * 0.5, i3d * 0.5, audio=aud * 0.5, base_logits=base - 7.0)
        loss = tm.compute_v28_loss(
            [out_nrm, out_abn], [0, 1], base_logits_batch=[base - 7.0, base], residual_mode=True
        )
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    assert not torch.equal(res_m.clip_proj[0].weight, init_c)
    assert not torch.equal(res_m.i3d_proj[0].weight, init_i)
    assert not torch.equal(res_m.vis_global.q_proj.weight, init_g)
    assert not torch.equal(res_m.aud_proj[0].weight, init_a)
    assert not torch.equal(res_m.memory.mem_norm, init_mn)
    assert not torch.equal(res_m.memory.mem_abn, init_ma)

    # Verify uncapped residual capability (> 0.25 logit shift when weights move).
    with torch.no_grad():
        res_m.delta_head[-1].weight.zero_()
        res_m.delta_head[-1].bias.fill_(-5.0)
        z_sup, _, _ = res_m(clip, i3d, audio=aud, base_logits=base)
        assert float((base - z_sup).min()) > 3.0

    # Verify anti-w_sum bug: uniform low norm_affinity (<= 0.18) induces ZERO bg penalty.
    flat_logits = torch.full((32,), 2.0, requires_grad=True)
    mem_equal = {
        "top_abn": torch.full((32,), 0.4),
        "top_norm": torch.full((32,), 0.4),  # norm_affinity == 0.0 <= 0.18
    }
    mem_conf_bg = {
        "top_abn": torch.cat([torch.full((8,), 0.6), torch.zeros(24)]),
        "top_norm": torch.cat([torch.zeros(8), torch.full((24,), 0.6)]),  # affinity == +0.6
    }
    norm_dummy = (torch.full((32,), -2.0), None, mem_equal)
    l_no_bg = tm.compute_v28_loss(
        [norm_dummy, (flat_logits, None, mem_equal)], [0, 1],
        base_logits_batch=[torch.full((32,), -2.0), torch.full((32,), 2.0)], residual_mode=True,
    )
    l_with_bg = tm.compute_v28_loss(
        [norm_dummy, (flat_logits, None, mem_conf_bg)], [0, 1],
        base_logits_batch=[torch.full((32,), -2.0), torch.full((32,), 2.0)], residual_mode=True,
    )
    assert float((l_with_bg - l_no_bg).detach()) > 0.1

    # 2. Standalone E2E mode with frozen CLIP class text embeddings: verify alignment & grads.
    cls_emb = torch.randn(7, 512, dtype=torch.float32)
    e2e = tm.V28TriModalModel(use_audio=True, residual_mode=False, class_text_emb=cls_emb)
    e2e.train()
    targets = torch.tensor([[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0]], dtype=torch.float32)
    init_tp = e2e.text_proj.weight.detach().clone()
    opt_e2e = torch.optim.AdamW(e2e.parameters(), lr=1e-2)
    out0 = e2e(clip, i3d, audio=aud)
    out1 = e2e(-clip, i3d, audio=-aud)
    assert out0[1].shape == (45, 7)
    loss_e2e = tm.compute_v28_loss([out0, out1], [0, 1], targets, residual_mode=False)
    assert torch.isfinite(loss_e2e)
    loss_e2e.backward()
    opt_e2e.step()
    assert not torch.equal(e2e.text_proj.weight, init_tp)


def test_dev_selection_and_replay_compare_nine_variants(tmp_path):
    tm = _load_module("v28_tm2", V28_DIR / "trimodal_vad.py")
    logits_p = {0: np.full(8, -10.0), 1: np.full(8, -12.0)}
    logits_v7 = {0: np.array([2.0] * 8), 1: np.array([-2.0] * 8)}
    logits_res = {0: np.array([1.0] * 8), 1: np.array([-1.0] * 8)}
    margins = {0: np.array([0.2] * 8), 1: np.array([-0.2] * 8)}
    abn = np.array([1, 0], dtype=np.int64)
    w, _ = tm.select_concept_weight(logits_res, margins, abn, np.array([0, 1]))
    b_name, a_h, w_h, ctr, _ = tm.select_hybrid_params(
        logits_p, {"v7": logits_v7, "res_off": logits_res}, margins, abn, np.array([0, 1])
    )
    assert w >= 0.0 and b_name in {"v7", "res_off"} and 0.0 <= a_h <= 1.0 and w_h >= 0.0
    assert np.isfinite(ctr)

    nb = json.loads((ROOT / "versions/V28.ipynb").read_text(encoding="utf-8"))
    scope = {}
    exec("".join(nb["cells"][2]["source"]), scope)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name, src in scope["SOURCES"].items():
        (scripts / name).write_text(src, encoding="utf-8")
    sys.path.insert(0, str(scripts))
    try:
        ns = {"INPUT": tmp_path, "BOOTSTRAP_REPLICATES": 10, "SEED": 9, "json": json, "Path": Path}
        exec("".join(nb["cells"][3]["source"]).split("RESULT_ZIP = run_both()")[0], ns)
        analysis = _load_module("v28_analysis", scripts / "analysis.py")

        rng = np.random.default_rng(7)
        gt = np.repeat(np.array([i % 2 for i in range(800) for _ in range(2)]), 16).astype(np.int64)
        offsets = np.arange(0, 1601, 2, dtype=np.int64)
        off_p = np.asarray([f"vid_{i:04d}__0.npy" for i in range(800)])
        v_lbl = np.asarray(["A" if i % 2 == 0 else "B1-0-0" for i in range(800)])
        cols = np.asarray(["branch_1", "branch_2"])

        v7_c = rng.normal(size=1600).astype(np.float32)
        base_a = rng.normal(size=(1600, 7)).astype(np.float32)
        base_a[:, 0] = np.where(gt[::16] == 1, -2.0, 2.0)
        p_v0 = np.column_stack([expit(v7_c), 1.0 - softmax(base_a, axis=-1)[:, 0]]).astype(
            np.float32
        )
        ap0 = float(average_precision_score(gt, np.repeat(p_v0[:, 1], 16)))
        ns["V0_REFERENCE"]["xd"]["frame_ap"] = ap0

        paths = {}
        for vname in ns["VARIANTS"]:
            rdir = tmp_path / "out" / vname / "full" / "run_0"
            rdir.mkdir(parents=True)
            c_use = rng.normal(size=1600).astype(np.float32) if vname.startswith("e2e_") else v7_c
            scores = np.column_stack([expit(c_use), 1.0 - softmax(base_a, axis=-1)[:, 0]]).astype(
                np.float32
            )
            np.savez_compressed(
                rdir / "predictions.npz",
                official_path=off_p, video_label=v_lbl, snippet_offsets=offsets,
                score_columns=cols, scores=scores, frame_gt=gt,
                C_logits=c_use, A_logits=base_a,
            )
            rf = rdir / "run.json"
            rf.write_text(json.dumps({
                "variant": vname,
                "metrics": {"branch_2": {"frame_ap": ap0, "roc_auc": float(
                    roc_auc_score(gt, np.repeat(scores[:, 1], 16))
                )}},
            }), encoding="utf-8")
            paths[vname] = rf

        rows, metrics = ns["compare_variants"]("xd", paths, analysis)
        assert len(rows) == len(ns["PAIRS"])
        assert set(metrics) == set(ns["VARIANTS"])
    finally:
        sys.path.remove(str(scripts))


def test_evaluate_and_save_float32_matches_replay_exact(tmp_path):
    nb = json.loads((ROOT / "versions/V28.ipynb").read_text(encoding="utf-8"))
    scope = {}
    exec("".join(nb["cells"][2]["source"]), scope)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name, src in scope["SOURCES"].items():
        (scripts / name).write_text(src, encoding="utf-8")
    (scripts / "latency_inference.py").write_text(
        "class InferenceLatency:\n"
        "    def __init__(self, *a): pass\n"
        "    def measure(self, fn, *a): return fn()\n"
        "    def save(self, *a): return {'mean_ms_per_video': 1.0}\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(scripts))
    try:
        ns = {
            "INPUT": tmp_path, "WORK": tmp_path, "SMOKE_ONLY": False,
            "RUN_MODE": "full", "OUTPUT": tmp_path,
        }
        exec(scope["V28_RUNNER"].split('if __name__ == "__main__":')[0], ns)
        replay = _load_module("v28_replay_chk", scripts / "replay.py")

        # Create saturated logits (near +19) where float64 AP diverges from float32 AP.
        gt = np.array([1] * 32 + [0] * 32, dtype=np.int64)
        rows_meta = [
            {"official_path": "a__0.npy", "label": "B1-0-0", "steps": 2},
            {"official_path": "b__0.npy", "label": "A", "steps": 2},
        ]
        test_feats = [
            (np.zeros((2, 512), np.float16), np.zeros((2, 1024), np.float16),
             np.zeros((2, 128), np.float16))
            for _ in range(2)
        ]
        v7_c = np.zeros(4, dtype=np.float32)
        v7_a = np.zeros((4, 7), dtype=np.float32)
        pre_z = np.array([19.0, 18.5, -18.5, -19.0], dtype=np.float32)

        rfile, _ = ns["evaluate_and_save"](
            "hybrid_official3954", None, (rows_meta, test_feats), v7_c, v7_a,
            gt, tmp_path / "out", torch.device("cpu"), 0, 1, "test", "0" * 64,
            precomputed_logits=pre_z,
        )
        logged = json.loads(rfile.read_text(encoding="utf-8"))["metrics"]["branch_2"]["frame_ap"]
        data, _ = replay.load_predictions(rfile.with_name("predictions.npz"), "xd", "v28")
        rep = replay.analyze(data, "xd", tmp_path / "diag")
        assert abs(rep["ap"] - logged) <= 1e-12
    finally:
        sys.path.remove(str(scripts))


def test_multicrop_stage2_clean_pseudo_and_per_video_gate(tmp_path):
    ti = _load_module("v28_ti_mc", V28_DIR / "tri_inputs.py")
    tm = _load_module("v28_tm_mc", V28_DIR / "trimodal_vad.py")

    clip_dir = tmp_path / "clip_part"
    i3d_tr = tmp_path / "i3d/RGB"
    i3d_te = tmp_path / "i3d/RGBTest"
    te_clip = tmp_path / "clip_test"
    for d in (clip_dir, i3d_tr, i3d_te, te_clip):
        d.mkdir(parents=True)

    vid = "v=abc#0_label_B2-0-0"
    rows = []
    for c in range(10):
        fn = f"{vid}__{c}.npy"
        rows.append({"path": f"XDTrainClipFeatures/{fn}", "label": "B2-0-0"})
        np.save(clip_dir / ti.kaggle_safe_name(fn), np.ones((12, 512), np.float32) * (c + 1))
    for c in range(5):
        np.save(i3d_tr / f"{vid}__{c}.npy", np.ones((12, 1024), np.float32) * (c + 1))
    np.save(i3d_te / "t1_label_A__0.npy", np.ones((8, 1024), np.float32))
    np.save(te_clip / "t1_label_A__0.npy", np.ones((8, 512), np.float32))
    np.save(te_clip / "t1_label_A__1.npy", np.ones((8, 512), np.float32))

    pack = ti.MultiCropCLIPPack(tmp_path, "unused", rows)
    i3d_s = ti.I3DStore(tmp_path / "i3d")
    try:
        assert pack.num_crops == 10
        assert float(pack.array(pack.features[ti.canonical_xd_stem(f"{vid}__0.npy")], 7)[0, 0]) == 8.0
        assert float(i3d_s.load_aligned("train", vid, 12, crop_idx=7)[0, 0]) == 3.0
        te_crops = ti.discover_test_clip_crops([{"official_path": "t1_label_A__0.npy"}], tmp_path)
        assert sorted(te_crops["t1_label_a"].keys()) == [0, 1]
    finally:
        i3d_s.close()
        pack.close()

    pt, pw = tm.build_clean_pseudo_targets(
        {0: np.full(16, -2.0), 1: np.full(16, 3.0)},
        {0: np.full(16, -3.0), 1: np.array([4.0] * 4 + [-4.0] * 9 + [-0.2, -0.2, -0.2])},
        {0: np.full(16, -0.4), 1: np.array([0.4] * 4 + [-0.4] * 9 + [0.05, 0.05, 0.05])},
        np.array([0, 1]),
        [0, 1],
        delta_mag_dict={0: np.ones(16), 1: np.array([2.0] * 4 + [1.0] * 9 + [0.1, 0.1, 0.1])},
    )
    assert pt[1][:4].sum() == 4.0 and pt[1][4:13].sum() == 0.0
    assert np.isclose(pw[1][-3:].sum(), 0.5)  # 2 unshielded aftermath snippets soft-weighted at 0.25

    cls_dev = {
        0: np.tile(np.array([3.0, -1, -1, -1, -1, -1, -1]), (16, 1)),
        1: np.tile(np.array([-1.0, 0, 3.0, 0, 0, 0, 0]), (16, 1)),
    }
    gm, ctr = tm.fit_dynamic_hybrid_gate(
        {0: np.full(16, -3.0), 1: np.array([3.0] * 4 + [-1.0] * 12)},
        {0: np.full(16, -4.0), 1: np.array([4.0] * 4 + [-3.0] * 12)},
        {0: np.zeros(16), 1: np.zeros(16)},
        np.array([0, 1]),
        [0, 1],
        cls_logits_dict=cls_dev,
        epochs=6,
    )
    cls_te = np.concatenate([cls_dev[0], cls_dev[1]], axis=0)
    z_out, g_out = tm.predict_dynamic_hybrid_gate(
        gm, np.zeros(32), np.ones(32), np.zeros(32), np.array([0, 16, 32]), ctr, cls_arr=cls_te
    )
    z_sm = tm.smooth_1d_per_video(z_out, np.array([0, 16, 32]), k=3)
    assert z_sm.shape == (32,) and np.all(g_out >= 0.15) and np.all(g_out <= 0.70)

    # Verify VisualCrossBlock & TemporalDeltaBlock update & strict=False ZIP checkpoint load.
    m_full = tm.V28TriModalModel(use_audio=True, residual_mode=False)
    init_vc = m_full.vis_cross.out_proj.weight.detach().clone()
    init_db = m_full.delta_block.mlp[-1].weight.detach().clone()
    opt_f = torch.optim.AdamW(m_full.parameters(), lr=1e-2)
    for _ in range(2):
        opt_f.zero_grad()
        o0 = m_full(torch.randn(16, 512), torch.randn(16, 1024), torch.randn(16, 128))
        o1 = m_full(torch.randn(16, 512), torch.randn(16, 1024), torch.randn(16, 128))
        assert torch.isfinite(o1[2]["delta_mag"]).all()
        tm.compute_v28_loss([o0, o1], [0, 1], residual_mode=False).backward()
        opt_f.step()
    assert not torch.equal(m_full.vis_cross.out_proj.weight, init_vc)
    assert not torch.equal(m_full.delta_block.mlp[-1].weight, init_db)


def test_step1_shot_cut_delta_dense_fg_shielding_and_anti_saturation_hybrid():
    tm = _load_module("v28_tm_step1", V28_DIR / "trimodal_vad.py")

    # 1. TemporalDeltaBlock suppresses static-to-static movie shot cuts while keeping bursts/action.
    db = tm.TemporalDeltaBlock(dim=16, use_audio=False)
    shot_a = torch.zeros(16)
    shot_b = torch.full((16,), 4.0)
    cut_seq = torch.stack([shot_a] * 6 + [shot_b] * 6, dim=0)
    _, _, mag_cut = db._temporal_diffs(cut_seq)
    assert float(mag_cut.max()) < 0.05

    flash_seq = torch.stack([shot_a] * 5 + [shot_b] + [shot_a] * 6, dim=0)
    _, _, mag_flash = db._temporal_diffs(flash_seq)
    assert float(mag_flash[5]) > 1.0

    action_seq = torch.stack([shot_a + 0.5 * t for t in range(12)], dim=0)
    _, _, mag_act = db._temporal_diffs(action_seq)
    assert float(mag_act[2:10].min()) > 0.2

    # 2. Adaptive peak-margin shielding protects dense 60% YouTube-like FG (> 25% hard cap).
    dense_logits = torch.cat([torch.full((24,), 3.5), torch.full((16,), 2.0)])  # 60% FG!
    mem_dense = {
        "top_abn": torch.cat([torch.full((24,), 0.45), torch.zeros(16)]),
        "top_norm": torch.cat([torch.full((24,), 0.70), torch.full((16,), 0.65)]),
        "delta_mag": torch.cat([torch.full((24,), 2.0), torch.full((16,), 0.1)]),
    }
    norm_ref = (torch.full((40,), -3.0), None, {
        "top_abn": torch.zeros(40), "top_norm": torch.full((40,), 0.6),
        "delta_mag": torch.ones(40),
    })
    fg_only_logits = dense_logits.clone().detach().requires_grad_(True)
    loss_dense = tm.compute_v28_loss(
        [norm_ref, (fg_only_logits, None, mem_dense)],
        [0, 1],
        base_logits_batch=[torch.full((40,), -3.0), dense_logits],
        residual_mode=True,
    )
    loss_dense.backward()
    # Interior shielded FG (10..22) has zero BG push; index 23 only has tiny smoothness coupling.
    assert float(fg_only_logits.grad[10:23].abs().max()) < 1e-6
    assert float(fg_only_logits.grad[23].abs()) < 1e-5
    assert float(fg_only_logits.grad[24:].min()) > 0.0  # BG pushed down cleanly

    # Stage-2 pseudo targets also shield 60% prolonged FG even if res_off disagrees (z_res=0.4).
    pt, pw = tm.build_clean_pseudo_targets(
        {0: np.full(40, -3.0), 1: np.full(40, 0.4)},
        {0: np.full(40, -4.0), 1: np.concatenate([np.full(24, 3.5), np.full(16, -0.5)])},
        {0: np.full(40, -0.5), 1: np.concatenate([np.full(24, 0.05), np.full(16, -0.05)])},
        np.array([0, 1]),
        [0, 1],
        delta_mag_dict={0: np.ones(40), 1: np.concatenate([np.full(24, 2.0), np.full(16, 0.1)])},
    )
    # Top-k peak ties get (y=1, w=1); remaining 10..23 are shielded (w=0), never falsely y=0.
    assert np.all(pt[1][10:24][pw[1][10:24] > 0] == 1.0)
    assert np.all(pt[1][24:] == 0.0) and np.all(pw[1][24:] > 0.0)

    # 3. Bounded dev_calibration_objective does NOT reward logit blow-up into saturation.
    logits_base = {0: np.full(16, -3.0), 1: np.array([3.5] * 4 + [-2.5] * 12)}
    logits_inflated = {0: logits_base[0] * 4.0, 1: logits_base[1] * 4.0}
    abn = np.array([0, 1], dtype=np.int64)
    ap_b, cal_b = tm.dev_calibration_objective(logits_base, abn, [0, 1])
    ap_i, cal_i = tm.dev_calibration_objective(logits_inflated, abn, [0, 1])
    assert abs(ap_b - ap_i) < 1e-12 and cal_b > cal_i

    # 4. Asymmetric suppression pulls down negative e2e_centered without touching FG.
    e2e_mid = tm.compute_e2e_midpoint(
        {0: np.full(8, -5.0), 1: np.array([4.0, 4.0, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0])},
        abn,
        [0, 1],
    )
    assert abs(e2e_mid - (-0.5)) < 1e-9
    z_hyb = tm.compute_hybrid_logits(
        np.array([5.0, 3.0]), np.array([4.0, -3.5]), None,
        alpha=0.5, beta=0.5, weight=0.0, e2e_center=e2e_mid,
    )
    # FG at +4.0 (+4.5 above mid) boosted cleanly; Abn-BG at -3.5 (-3.0 below mid) pulled down!
    assert z_hyb[0] > 5.0 and z_hyb[1] < 0.0

    # 5. Compact DynamicHybridGate uses 6 uncertainty-aware features and convex blend.
    gm = tm.DynamicHybridGate()
    assert gm.in_dim == 6
    cls_sample = torch.tensor([[3.0, -1, -1, -1, -1, -1, -1]] * 8)
    z_g, g_vals = gm(torch.full((8,), 2.0), torch.full((8,), -2.0), torch.zeros(8), cls_sample)
    assert z_g.shape == (8,) and torch.all(g_vals >= 0.15) and torch.all(g_vals <= 0.55)

    # 6. Regression: repeated padding frames, zero audio dropout, and T=1 yield finite gradients.
    for res_mode in (True, False):
        m_reg = tm.V28TriModalModel(use_audio=True, residual_mode=res_mode)
        m_reg.train()
        opt_reg = torch.optim.AdamW(m_reg.parameters(), lr=3e-4)
        c_rep = torch.randn(20, 512)
        i_rep = torch.randn(20, 1024)
        i_rep[-3:] = i_rep[-4]
        a_zero = torch.zeros(20, 128)
        base_rep = torch.zeros(20) if res_mode else None
        cls_t = (
            None
            if res_mode
            else torch.tensor([[0, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
        )
        for _ in range(3):
            opt_reg.zero_grad()
            o0 = m_reg(c_rep, i_rep, a_zero, base_logits=base_rep)
            o1 = m_reg(
                torch.ones(1, 512),
                torch.ones(1, 1024),
                torch.zeros(1, 128),
                base_logits=torch.zeros(1) if res_mode else None,
            )
            loss_reg = tm.compute_v28_loss(
                [o0, o1],
                [1, 0],
                class_targets=cls_t,
                base_logits_batch=[base_rep, torch.zeros(1)] if res_mode else None,
                residual_mode=res_mode,
            )
            assert torch.isfinite(loss_reg)
            loss_reg.backward()
            assert all(
                torch.isfinite(p.grad).all()
                for p in m_reg.parameters()
                if p.grad is not None
            )
            opt_reg.step()
