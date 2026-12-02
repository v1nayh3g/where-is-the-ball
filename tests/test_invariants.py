"""Fast CPU invariant tests (< 5 s) guarding against silent regressions across v1/v2/v3 experiments.

Run from the repository root:
    pytest tests/test_invariants.py -v
"""
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import exp  # noqa: E402


def _make_model(kind):
    exp.CFG.update(no_lstm=1, refiner=0, floor=0.0, ct_noise=0)
    m = exp.Tracker(kind).eval()
    return m


def test_causal_no_future_leak():
    """Modifying frames > t must have zero effect on predictions at frames <= t."""
    torch.manual_seed(0)
    B, T, H, W = 1, 6, 72, 128
    x1 = torch.randn(B, T, 3, H, W)
    x2 = x1.clone()
    x2[:, 4:] = torch.randn(B, T - 4, 3, H, W) * 5.0

    with torch.no_grad():
        m_hint = _make_model("hint")
        o1, _ = m_hint.hint_forward(x1, gt=None, p=0.0)
        o2, _ = m_hint.hint_forward(x2, gt=None, p=0.0)
        assert torch.allclose(o1[:, :4], o2[:, :4], atol=1e-6), "Hint-SS leaked future frame!"

        m_tn = _make_model("tracknet")
        c1, _, f1 = m_tn.features(x1)
        c2, _, f2 = m_tn.features(x2)
        t1 = m_tn(c1, f1)
        t2 = m_tn(c2, f2)
        assert torch.allclose(t1[:, :4], t2[:, :4], atol=1e-6), "TrackNet-style leaked future frame!"


def test_hint_channel_zero_init():
    """The 10th input channel (hint) must be zero-initialized so training starts unbiased."""
    m = _make_model("hint")
    w = m.enc.stem[0].weight.detach()
    assert w.shape[1] == 10, f"Expected 10 input channels (3xRGB + 1 hint), got {w.shape[1]}"
    assert torch.all(w[:, 9] == 0), "10th (hint) channel weights are not zero-initialized!"


def test_scheduled_sampling_decay():
    """Linear scheduled sampling decays 1 -> 0 over the first 75% of steps and stays at 0."""
    exp.CFG["floor"] = 0.0
    exp.CFG["sched"] = "lin"
    assert abs(exp.tf_ratio("hint", 0, 3000) - 1.0) < 1e-6
    assert abs(exp.tf_ratio("hint", 1125, 3000) - 0.5) < 1e-6
    assert abs(exp.tf_ratio("hint", 2250, 3000) - 0.0) < 1e-6
    assert abs(exp.tf_ratio("hint", 2999, 3000) - 0.0) < 1e-6

    exp.CFG["floor"] = 1.0
    assert abs(exp.tf_ratio("hint", 2999, 3000) - 1.0) < 1e-6
    exp.CFG["floor"] = 0.0


def test_v1_results_schema_and_headline_numbers():
    """Frozen v1 JSONs have all 14 conditions, 21 test clips, disjoint game splits, and exact headline means."""
    final_dir = os.path.join(ROOT, "results", "v1_tennis", "final")
    files = sorted(glob.glob(os.path.join(final_dir, "*.json")))
    assert len(files) == 27, f"Expected 27 v1 final result JSONs, found {len(files)}"

    expected_conds = {f"{k}_{v}" for k, v in exp.TEST_CONDITIONS}
    by_model = {}
    for path in files:
        d = json.load(open(path))
        assert set(d["test"].keys()) == expected_conds, f"Condition mismatch in {path}"
        for c, stats in d["test"].items():
            assert len(stats["per_clip"]) == 21, f"Expected 21 test clips in {path}:{c}"
        if "split" in d:
            tr = {g for g, s in d["split"].items() if s == "train"}
            va = {g for g, s in d["split"].items() if s == "val"}
            te = {g for g, s in d["split"].items() if s == "test"}
            assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
            assert len(tr) == 7 and len(va) == 1 and len(te) == 2
        tag = d.get("tag", os.path.splitext(os.path.basename(path))[0])
        m = tag.rsplit("_s", 1)[0]
        by_model.setdefault(m, []).append(d["test"])

    def avg_clean_and_14(m):
        runs = by_model[m]
        assert len(runs) == 3
        clean = np.mean([r["clean_0"]["mean_px"] for r in runs])
        avg14 = np.mean([np.mean([v["mean_px"] for v in r.values()]) for r in runs])
        return clean, avg14

    c_hint, a_hint = avg_clean_and_14("hintNL")
    c_tnv2, a_tnv2 = avg_clean_and_14("tracknetv2")
    assert abs(c_hint - 49.4) < 0.1 and abs(a_hint - 117.1) < 0.1
    assert abs(c_tnv2 - 46.2) < 0.1 and abs(a_tnv2 - 151.9) < 0.1


def test_weights_manifest_complete():
    """weights_manifest.json covers all 12 released v1 checkpoints with valid SHA-256 digests."""
    manifest = json.load(open(os.path.join(ROOT, "weights_manifest.json")))
    expected = {f"{m}_s{s}.pt" for m in ("hintNL", "hintNLTF", "hintNLCT", "tracknet") for s in range(3)}
    assert set(manifest["files"].keys()) == expected
    for fn, meta in manifest["files"].items():
        assert len(meta["sha256"]) == 64
        assert meta["bytes"] > 10_000_000
        assert "github" in meta["urls"] and "hf" in meta["urls"]
