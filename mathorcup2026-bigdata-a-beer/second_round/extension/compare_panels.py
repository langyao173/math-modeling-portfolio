"""Compare the fixed calibration panel with 99 random common panels of the same size."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "extension"
OUT = ROOT / "results/extension"


def compare(folder, matched=False):
    design = np.loadtxt(folder / "panels.csv", delimiter=",", dtype=int)
    assert design.shape == (100, 70) and np.all(np.diff(design, axis=1) > 0)
    assert np.all((design >= 0) & (design < 231))
    meta = pd.read_csv(ROOT / "data/derived/chemical_metadata.csv")
    np.testing.assert_array_equal(meta.index_file1, np.arange(231))
    ref = np.flatnonzero(meta.calibrated_sheet_available)
    np.testing.assert_array_equal(design[0], ref)
    missing = meta.missing_n.to_numpy()
    fixed = ref[missing[ref] > 0] if matched else np.array([], dtype=int)
    pool = np.flatnonzero(missing == 0) if matched else np.arange(231)
    rng = np.random.default_rng(20261228 if matched else 20261227)
    for panel in design[1:]:
        draw = rng.choice(pool, 70 - len(fixed), replace=False)
        np.testing.assert_array_equal(np.sort(np.concatenate([fixed, draw])), panel)
    missing_n = missing[design].sum(1)
    assert not matched or (missing_n == missing_n[0]).all()

    keys = ["repeat", "fold", "item"]
    inputs = pd.read_csv(folder / "panel_scores.csv")
    labels = pd.read_csv(INPUT / "risks_rerun.csv")[keys + ["event", "blk_calibrated70"]]
    df = inputs.merge(labels, on=keys, validate="1:1", how="outer")
    assert len(df) == 750 and df.notna().all().all()
    cols = [f"p{k:02d}" for k in range(100)]
    assert ((df[cols] >= 0) & (df[cols] <= 1)).all().all()
    print("Mean absolute difference from the separate fixed-panel rerun:",
          np.abs(df.p00 - df.blk_calibrated70).mean())
    batches = []
    for (rep, fold), batch in df.groupby(["repeat", "fold"]):
        assert len(batch) == 50
        scores = batch.sort_values("item")[cols].to_numpy()
        events = batch.sort_values("item").event.to_numpy()
        # Stable ordering preserves ascending item index at a score tie.
        order = np.argsort(-scores, axis=0, kind="stable")
        for k in (5, 10, 15, 20, 25):
            hits = events[order[:k]].sum(0)
            threshold = np.take_along_axis(scores, order[k-1:k], axis=0)
            above, ties = scores > threshold, scores == threshold
            free = k - above.sum(0)
            fixed = (above * events[:, None]).sum(0)
            positives = (ties * events[:, None]).sum(0)
            lo = fixed + np.maximum(0, free - (ties.sum(0) - positives))
            hi = fixed + np.minimum(free, positives)
            assert np.all((lo <= hits) & (hits <= hi))
            batches.append(pd.DataFrame(dict(repeat=rep, fold=fold, panel=cols, slots=k,
                                             hits=hits, tie_min=lo, tie_max=hi)))
    raw = pd.concat(batches)
    block = raw.groupby(["panel", "repeat", "slots"])[["hits", "tie_min", "tie_max"]].sum().reset_index()
    block["unavailable"] = block.panel.str[1:].astype(int).map(dict(enumerate(missing_n)))
    table = block.pivot(index=["repeat", "slots"], columns="panel", values="hits")
    assert table.shape == (15, 100) and table.notna().all().all()
    means = table.groupby("slots").mean()
    summary = []
    for slots, row in means.iterrows():
        control = row.drop("p00")
        bounds = block[block.slots == slots].groupby("panel")[["tie_min", "tie_max"]].mean()
        low, high = bounds.loc["p00"]
        others = bounds.drop("p00")
        summary.append(dict(slots=slots, reference=row.p00, mean=control.mean(),
                            ref_min=low, ref_max=high,
                            lower_even_with_ties=int((others.tie_max < low).sum()),
                            higher_even_with_ties=int((others.tie_min > high).sum()),
                            p10=control.quantile(.1), median=control.median(), p90=control.quantile(.9),
                            worse=int((control < row.p00).sum()), tied=int((control == row.p00).sum()),
                            better=int((control > row.p00).sum())))
    return raw, block, pd.DataFrame(summary)


if __name__ == "__main__":
    import sys
    # Rebuild from saved scores or from a local training run, without replacing the archive.
    local = len(sys.argv) == 2 and sys.argv[1] == "--local"
    if not local and len(sys.argv) != 1:
        raise SystemExit("Usage: python extension/compare_panels.py [--local]")
    for matched, prefix in [(False, ""), (True, "matched_")]:
        subdir = "matched_fit" if matched else "panel_fit"
        source = ROOT / "q2" / subdir if local else (INPUT / "matched" if matched else INPUT)
        destination = source if local else OUT
        tables = compare(source, matched)
        for df, name in zip(tables, ["panel_batches", "panel_repeats", "panel_summary"]):
            df.to_csv(destination / f"{prefix}{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
        print(tables[-1].round(3).to_string(index=False))
