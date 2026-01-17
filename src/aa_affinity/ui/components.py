from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


def render_disclaimer() -> None:
    st.caption(
        "This tool generates docked complex poses using LightDock and predicts a learned affinity proxy conditioned on those poses. "
        "Results are intended for exploratory research and hypothesis generation and do not replace experimental validation. "
        "Prediction uncertainty reflects docking pose variability and model limitations."
    )


def ui_error_box(message: str) -> None:
    st.error(message)
    with st.expander("Technical notes"):
        st.write("If available, check the latest run folder under ./runs/ and inspect run.log.")


def render_summary_metrics(pose_table: pd.DataFrame) -> None:
    st.subheader("Affinity proxy summary (Top-K ensemble)")

    if "pred_log10KD" not in pose_table.columns or pose_table["pred_log10KD"].isna().all():
        st.warning("No predictions available in pose table.")
        return

    # Use available top-K predictions (non-null)
    vals = pose_table["pred_log10KD"].dropna().astype(float).values
    mean = float(np.mean(vals)) if vals.size else float("nan")
    std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    q25 = float(np.quantile(vals, 0.25)) if vals.size else float("nan")
    q75 = float(np.quantile(vals, 0.75)) if vals.size else float("nan")
    iqr = float(q75 - q25) if vals.size else float("nan")

    kd_nM = 1e9 * (10 ** mean) if np.isfinite(mean) else float("nan")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("pred_log10KD (mean)", f"{mean:.3f}")
    c2.metric("Uncertainty (std)", f"{std:.3f}")
    c3.metric("Uncertainty (IQR)", f"{iqr:.3f}")
    c4.metric("Derived KD (nM)", f"{kd_nM:,.2f}" if np.isfinite(kd_nM) else "—")


def render_pose_table(pose_table: pd.DataFrame, selected_pose_id: str) -> str:
    st.subheader("Pose ranking (select pose)")

    display_cols = ["rank", "pose_id", "lightdock_score", "pred_log10KD"]
    df = pose_table.copy()
    for c in display_cols:
        if c not in df.columns:
            df[c] = np.nan

    df = df[display_cols].sort_values("rank", ascending=True)

    left, right = st.columns([2, 1])
    with left:
        st.dataframe(df, use_container_width=True, hide_index=True)
    with right:
        pose_ids = df["pose_id"].astype(str).tolist()
        if selected_pose_id not in pose_ids and pose_ids:
            selected_pose_id = pose_ids[0]
        new_sel = st.selectbox("Selected pose", options=pose_ids, index=pose_ids.index(selected_pose_id) if pose_ids else 0)
        return new_sel


def render_residue_tables(importance_df: pd.DataFrame, selected_pose_id: str) -> None:
    st.subheader("Residue importance tables")

    if importance_df.empty:
        st.warning("Residue importance table is empty.")
        return

    # Filter to selected pose if available; else use ensemble
    pose_df = importance_df.loc[importance_df["pose_id"].astype(str) == str(selected_pose_id)].copy()
    if pose_df.empty:
        pose_df = importance_df.loc[importance_df["pose_id"].astype(str) == "ensemble"].copy()

    rec = pose_df.loc[pose_df["partner"] == "receptor"].copy()
    lig = pose_df.loc[pose_df["partner"] == "ligand"].copy()

    rec_top = rec.sort_values("importance", ascending=False).head(20)
    lig_top = lig.sort_values("importance", ascending=False).head(20)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Receptor (Top-20)**")
        st.dataframe(rec_top[["chain", "resi", "aa", "importance"]], use_container_width=True, hide_index=True)
    with c2:
        st.markdown("**Ligand (Top-20)**")
        st.dataframe(lig_top[["chain", "resi", "aa", "importance"]], use_container_width=True, hide_index=True)

    with st.expander("Show full residue importance table"):
        st.dataframe(pose_df, use_container_width=True, hide_index=True)


def render_downloads(
    report_path: Path,
    residue_csv_path: Path,
    docked_pose_path: Path,
    colored_pose_path: Path,
) -> None:
    st.subheader("Downloads")

    cols = st.columns(4)
    items = [
        ("report.json", report_path),
        ("residue_importance.csv", residue_csv_path),
        ("docked_pose.pdb", docked_pose_path),
        ("colored_pose.pdb", colored_pose_path),
    ]
    for i, (label, path) in enumerate(items):
        with cols[i]:
            if path.exists():
                st.download_button(
                    label=f"Download {label}",
                    data=path.read_bytes(),
                    file_name=label,
                    mime="application/octet-stream",
                    use_container_width=True,
                )
            else:
                st.button(f"{label} unavailable", disabled=True, use_container_width=True)
