"""Same-size assay panels on the competition folds. Requires the official inputs."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import q2_eval

def design(reference, partial, matched):
    assert reference.shape == partial.shape == (231,) and reference.sum() == 70
    # The follow-up keeps exactly the original subset of partially observed
    # assays. Every beer then has the same number of measurements as in p00.
    rng = np.random.default_rng(20261228 if matched else 20261227)
    fixed = np.flatnonzero(reference & partial) if matched else np.array([], dtype=int)
    pool = np.flatnonzero(~partial) if matched else np.arange(231)
    panels = [np.flatnonzero(reference)]
    for _ in range(99):
        chosen = rng.choice(pool, 70 - len(fixed), replace=False)
        panels.append(np.sort(np.r_[fixed, chosen]))
    assert len(np.unique(panels, axis=0)) == 100
    return np.array(panels)


def fit(rep, matched, out):
    data = q2_eval.prepare()
    missing = np.isnan(data["X"])
    panels = design(~data["blocks"]["blk_calibrated70"], missing.any(0), matched)
    if matched:
        counts = missing[:, panels].sum(axis=2)
        assert (counts == counts[:, :1]).all()
    masks = np.ones((len(panels), 231), dtype=bool)
    masks[np.arange(len(panels))[:, None], panels] = False
    out.mkdir(parents=True, exist_ok=True)
    if rep == 0:
        np.savetxt(out / "panels.csv", panels, delimiter=",", fmt="%d")
    folds = data["folds"][f"rep{rep}"].to_numpy()
    for fold in range(5):
        tr, te = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        model = q2_eval.fit_model(data, tr, corr="fold", seed=1000 * rep + fold, te=te, augment=1)
        samples = np.where(masks[:, None, :], np.nan, data["X"][te][None, :, :])
        # predict groups by the actual missingness mask. Calibration for each
        # group uses only the training fold, even if queries are concatenated.
        result = model.predict(samples.reshape(-1, 231))
        scores = result["pfault"][:, 0].reshape(len(panels), len(te)).astype("float32")
        reference = model.predict(samples[0])["pfault"][:, 0].astype("float32")
        np.testing.assert_allclose(scores[0], reference, atol=2e-6, rtol=0)
        tab = pd.DataFrame(scores.T, columns=[f"p{k:02d}" for k in range(100)])
        tab.insert(0, "item", te)
        tab.insert(0, "fold", fold)
        tab.insert(0, "repeat", rep)
        tab.to_csv(out / f"r{rep}f{fold}.csv", index=False, float_format="%.10g", lineterminator="\n")
        print(f"repeat {rep} fold {fold}: {scores.size} scores", flush=True)


def combine(out):
    files = [out / f"r{r}f{f}.csv" for r in range(3) for f in range(5)]
    pd.concat([pd.read_csv(f) for f in files]).to_csv(
        out / "panel_scores.csv", index=False, float_format="%.10g", lineterminator="\n")


if __name__ == "__main__":
    for matched in (False, True):
        out = ROOT / "q2" / ("matched_fit" if matched else "panel_fit")
        for rep in range(3):
            fit(rep, matched, out)
        combine(out)
