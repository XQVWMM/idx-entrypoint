import numpy as np
import pandas as pd

from preprocess.config import OUT, SPEC


def test_folds_are_purged_and_embargoed():
    d, raw, gap = np.load(OUT / "features.npz"), np.load(OUT / "labels_raw.npz"), SPEC["split"]["embargo"]
    seen = []
    for k in range(1, SPEC["split"]["folds"] + 1):
        f, den = np.load(OUT / f"split_fold{k}.npz"), np.load(OUT / f"labels_denoised_fold{k}.npz")
        (a, b), (c, e), (g, h) = f["train"], f["val"], f["test"]
        assert a < b < c < e < g < h
        for lab in (raw, den):
            t1, ok = lab["t1"], np.isfinite(lab["y"])
            assert c - t1[a:b][ok[a:b]].max() >= gap and g - t1[c:e][ok[c:e]].max() >= gap
        assert np.isnan(den["y"][g:]).all()
        corrected = np.load(OUT / f"labels_lag_corrected_fold{k}.npz")
        ok = np.isfinite(corrected["y"])
        assert ok[a:b].sum() > 0.99 * np.isfinite(raw["y"][a:b]).sum() and not ok[b:].any() and c - corrected["t1"][a:b][ok[a:b]].max() >= gap
        seen += range(g, h)
    assert len(seen) == len(set(seen)) == SPEC["split"]["folds"] * SPEC["split"]["test"]
    assert str(d["dates"][seen[-1]]) == SPEC["data"]["end"]
    assert not (np.isfinite(raw["y"]) & ~d["eligible"]).any()


def test_entry_class_is_usable_in_every_fold():
    """Proporsi entry di train 15-50% dan >= 200 sampel entry di validasi."""
    q = pd.read_csv(OUT / "label_distribution.csv")
    assert q[q.split == "train"].p_upper.between(0.15, 0.50).all()
    assert (q[q.split == "val"].n_entry >= 200).all()
