from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_residue_importance_csv(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
