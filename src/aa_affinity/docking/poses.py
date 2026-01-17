from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd


def select_top_k_poses(pose_table: pd.DataFrame, k: int) -> pd.DataFrame:
    if pose_table.empty:
        return pose_table
    k = max(1, min(int(k), len(pose_table)))
    return pose_table.nsmallest(k, "lightdock_score").copy()


def pose_path_for_id(pose_table: pd.DataFrame, pose_id: str) -> Path:
    row = pose_table.loc[pose_table["pose_id"] == pose_id].iloc[0]
    return Path(row["pose_pdb_path"])
