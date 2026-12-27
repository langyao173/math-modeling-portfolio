"""Reduce the archived outer-fold predictions to a decision replay, without chemical measurements."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import q2_eval


def export(pred_dir, target):
    data = q2_eval.prepare()
    tables = []
    for rep in range(3):
        for fold in range(5):
            with np.load(pred_dir / f"main_r{rep}f{fold}.npz") as arrays:
                test = arrays["te"]
                np.testing.assert_array_equal(np.sort(test), np.flatnonzero(data["folds"][f"rep{rep}"].values == fold))
                table = pd.DataFrame(dict(repeat=rep, fold=fold, item=test,
                                          event=data["E"][test, 0].astype(int)))
                for key in arrays.files:
                    if key.endswith("|pfault"):
                        table[key.split("|")[0]] = arrays[key][:, 0].astype(float)
                tables.append(table)
    pd.concat(tables).sort_values(["repeat", "fold", "item"]).to_csv(
        target, index=False, float_format="%.10g", lineterminator="\n")


if __name__ == "__main__":
    export(ROOT / "q2/pred", ROOT / "q2/risks_local.csv")
