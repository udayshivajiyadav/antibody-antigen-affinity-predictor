from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from aa_affinity.config import AppConfig, load_config
from aa_affinity.docking.lightdock_runner import LightDockError, check_lightdock_available
from aa_affinity.exports.csv_export import write_residue_importance_csv
from aa_affinity.exports.pdb_export import write_colored_pose_pdb, write_docked_pose_pdb
from aa_affinity.exports.report import write_report_json
from aa_affinity.interpret.importance import compute_residue_importance_fallback
from aa_affinity.logging import configure_logging, get_logger
from aa_affinity.model.fallback_proxy import (
    compute_fallback_proxy_log10kd_for_pose,
    ensemble_uncertainty_stats,
)
from aa_affinity.pdb.chains import enumerate_chains, select_largest_chain_id
from aa_affinity.pdb.clean import clean_structure_to_pdb_bytes
from aa_affinity.pdb.parse import parse_pdb_bytes, validate_pdb_bytes
from aa_affinity.ui.components import (
    render_disclaimer,
    render_downloads,
    render_pose_table,
    render_residue_tables,
    render_summary_metrics,
    ui_error_box,
)
from aa_affinity.ui.viewer import render_3dmol_viewer
from aa_affinity.utils.files import ensure_run_workspace, write_bytes
from aa_affinity.utils.hashing import compute_run_id, canonical_params_json, tool_versions


st.set_page_config(
    page_title="Antibody–Antigen Affinity Predictor",
    layout="wide",
)

configure_logging()
logger = get_logger()


@dataclass
class RunArtifacts:
    run_id: str
    run_dir: Path
    pose_table: pd.DataFrame
    selected_pose_id: str
    report_path: Path
    residue_csv_path: Path
    docked_pose_path: Path
    colored_pose_path: Path
    receptor_chain: str
    ligand_chain: str
    proxy_type: str  # "fallback_proxy" or "ml_model"


def _run_pipeline(
    receptor_bytes: bytes,
    ligand_bytes: bytes,
    cfg: AppConfig,
    receptor_chain: str,
    ligand_chain: str,
    n_poses: int,
    top_k: int,
    seed: int,
    contact_cutoff_A: float,
) -> RunArtifacts:
    params = {
        "receptor_chain": receptor_chain,
        "ligand_chain": ligand_chain,
        "n_poses": int(n_poses),
        "top_k": int(top_k),
        "seed": int(seed),
        "contact_cutoff_A": float(contact_cutoff_A),
        "remove_hetero": bool(cfg.app.remove_hetero),
        "remove_waters": bool(cfg.app.remove_waters),
        "steps": int(cfg.docking.steps),
        "proxy": cfg.proxy.model_dump(),
        "model": cfg.model.model_dump(),
    }

    run_id = compute_run_id(receptor_bytes, ligand_bytes, canonical_params_json(params))
    run_dir = ensure_run_workspace(cfg.repro.runs_dir, run_id)

    configure_logging(run_dir / "run.log")
    logger.info(f"Run started: run_id={run_id} run_dir={run_dir}")

    # Validate early
    validate_pdb_bytes(receptor_bytes, name="receptor.pdb")
    validate_pdb_bytes(ligand_bytes, name="ligand.pdb")

    # Clean and chain-select
    receptor_struct = parse_pdb_bytes(receptor_bytes, name="receptor.pdb")
    ligand_struct = parse_pdb_bytes(ligand_bytes, name="ligand.pdb")

    receptor_clean = clean_structure_to_pdb_bytes(
        receptor_struct, remove_hetero=cfg.app.remove_hetero, remove_waters=cfg.app.remove_waters, chain_id=receptor_chain
    )
    ligand_clean = clean_structure_to_pdb_bytes(
        ligand_struct, remove_hetero=cfg.app.remove_hetero, remove_waters=cfg.app.remove_waters, chain_id=ligand_chain
    )

    receptor_path = run_dir / "receptor.cleaned.pdb"
    ligand_path = run_dir / "ligand.cleaned.pdb"
    write_bytes(receptor_path, receptor_clean)
    write_bytes(ligand_path, ligand_clean)

    # Docking (must use LightDock; fail gracefully at UI level)
    from aa_affinity.docking.lightdock_runner import run_lightdock

    docking_out = run_lightdock(
        receptor_pdb_path=receptor_path,
        ligand_pdb_path=ligand_path,
        out_dir=run_dir / "lightdock",
        n_poses=n_poses,
        seed=seed,
        steps=cfg.docking.steps,
    )

    pose_table = docking_out.pose_table.copy()
    if pose_table.empty:
        raise LightDockError("LightDock produced no detectable poses/rankings. Check run.log for details.")

    # Select top-K
    top_k = max(1, min(int(top_k), len(pose_table)))
    top_pose_rows = pose_table.nsmallest(top_k, "lightdock_score").copy()

    # Compute per-pose proxy + per-pose residue importance (fallback path)
    per_pose_preds = []
    all_importance_rows = []

    for _, row in top_pose_rows.iterrows():
        pose_id = str(row["pose_id"])
        pose_pdb_path = Path(row["pose_pdb_path"])
        pred_log10kd, details = compute_fallback_proxy_log10kd_for_pose(
            pose_pdb_path=pose_pdb_path,
            receptor_chain=receptor_chain,
            ligand_chain=ligand_chain,
            contact_cutoff_A=contact_cutoff_A,
            proxy_cfg=cfg.proxy,
        )
        per_pose_preds.append({"pose_id": pose_id, "pred_log10KD": float(pred_log10kd), **details})

        imp_rec, imp_lig = compute_residue_importance_fallback(
            pose_pdb_path=pose_pdb_path,
            receptor_chain=receptor_chain,
            ligand_chain=ligand_chain,
            contact_cutoff_A=contact_cutoff_A,
            decay_A=cfg.proxy.decay_A,
        )
        imp_rec["partner"] = "receptor"
        imp_lig["partner"] = "ligand"
        imp_rec["pose_id"] = pose_id
        imp_lig["pose_id"] = pose_id
        all_importance_rows.append(imp_rec)
        all_importance_rows.append(imp_lig)

    pred_df = pd.DataFrame(per_pose_preds)
    pose_table = pose_table.merge(pred_df[["pose_id", "pred_log10KD"]], on="pose_id", how="left")

    ens = ensemble_uncertainty_stats(pred_df["pred_log10KD"].astype(float).values)

    # Default selected pose = best docking score
    selected_pose_id = str(pose_table.sort_values("lightdock_score").iloc[0]["pose_id"])
    selected_pose_path = Path(pose_table.loc[pose_table["pose_id"] == selected_pose_id, "pose_pdb_path"].iloc[0])

    # Aggregate importance across top-K (mean importance per residue)
    imp_full = pd.concat(all_importance_rows, ignore_index=True)
    imp_full["aggregated"] = False

    imp_agg = (
        imp_full.groupby(["partner", "chain", "resi", "aa"], as_index=False)["importance"]
        .mean()
        .assign(pose_id="ensemble", aggregated=True)
    )
    imp_export = pd.concat([imp_full, imp_agg], ignore_index=True)

    # Exports
    docked_pose_path = run_dir / "docked_pose.pdb"
    colored_pose_path = run_dir / "colored_pose.pdb"
    residue_csv_path = run_dir / "residue_importance.csv"
    report_path = run_dir / "report.json"

    # Write selected pose and colored PDB using selected pose's importance table
    write_docked_pose_pdb(selected_pose_path, docked_pose_path)

    selected_imp = imp_full.loc[imp_full["pose_id"] == selected_pose_id].copy()
    write_colored_pose_pdb(
        pose_pdb_path=selected_pose_path,
        out_path=colored_pose_path,
        importance_df=selected_imp,
        receptor_chain=receptor_chain,
        ligand_chain=ligand_chain,
    )

    write_residue_importance_csv(imp_export, residue_csv_path)

    report = {
        "run_id": run_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {
            "receptor_sha256": compute_run_id(receptor_bytes, b"", ""),
            "ligand_sha256": compute_run_id(ligand_bytes, b"", ""),
        },
        "parameters": params,
        "versions": tool_versions(),
        "docking": {
            "tool": "lightdock_cli",
            "n_poses": int(n_poses),
            "top_k": int(top_k),
            "seed": int(seed),
            "pose_table": pose_table.to_dict(orient="records"),
        },
        "affinity": {
            "metric": "pred_log10KD",
            "proxy_type": "fallback_proxy",
            "ensemble": ens,
            "per_pose": pred_df.to_dict(orient="records"),
            "selected_pose_id": selected_pose_id,
        },
        "exports": {
            "report_json": str(report_path.name),
            "residue_importance_csv": str(residue_csv_path.name),
            "docked_pose_pdb": str(docked_pose_path.name),
            "colored_pose_pdb": str(colored_pose_path.name),
        },
        "notes": {
            "fallback_proxy": "Interface contact-based proxy used because no ML checkpoint was loaded.",
        },
    }
    write_report_json(report, report_path)

    logger.info("Run completed successfully.")
    return RunArtifacts(
        run_id=run_id,
        run_dir=run_dir,
        pose_table=pose_table,
        selected_pose_id=selected_pose_id,
        report_path=report_path,
        residue_csv_path=residue_csv_path,
        docked_pose_path=docked_pose_path,
        colored_pose_path=colored_pose_path,
        receptor_chain=receptor_chain,
        ligand_chain=ligand_chain,
        proxy_type="fallback_proxy",
    )


def main() -> None:
    cfg = load_config(Path("config/defaults.yaml"))

    st.title("Antibody–Antigen Binding Affinity Predictor")
    render_disclaimer()

    # ---- Inputs (strict ordering) ----
    col1, col2 = st.columns(2)
    with col1:
        receptor_file = st.file_uploader("Receptor PDB", type=["pdb"], key="receptor_upl")
    with col2:
        ligand_file = st.file_uploader("Ligand PDB", type=["pdb"], key="ligand_upl")

    advanced = st.expander("Advanced", expanded=False)
    with advanced:
        # Parse for chain enumeration (best-effort)
        receptor_bytes = receptor_file.getvalue() if receptor_file else None
        ligand_bytes = ligand_file.getvalue() if ligand_file else None

        receptor_chain_default = "A"
        ligand_chain_default = "B"
        receptor_chains = []
        ligand_chains = []

        if receptor_bytes:
            try:
                rs = parse_pdb_bytes(receptor_bytes, "receptor.pdb")
                receptor_chains = enumerate_chains(rs)
                receptor_chain_default = select_largest_chain_id(rs) or receptor_chain_default
            except Exception:
                receptor_chains = []
        if ligand_bytes:
            try:
                ls = parse_pdb_bytes(ligand_bytes, "ligand.pdb")
                ligand_chains = enumerate_chains(ls)
                ligand_chain_default = select_largest_chain_id(ls) or ligand_chain_default
            except Exception:
                ligand_chains = []

        receptor_chain = st.selectbox(
            "Receptor chain selection (default: largest chain)",
            options=receptor_chains or [receptor_chain_default],
            index=0 if (receptor_chains and receptor_chain_default == receptor_chains[0]) else 0,
        )
        ligand_chain = st.selectbox(
            "Ligand chain selection (default: largest chain)",
            options=ligand_chains or [ligand_chain_default],
            index=0 if (ligand_chains and ligand_chain_default == ligand_chains[0]) else 0,
        )

        n_poses = st.number_input("N poses (default 100)", min_value=10, max_value=2000, value=int(cfg.docking.n_poses), step=10)
        top_k = st.number_input("Top-K poses (default 5)", min_value=1, max_value=100, value=int(cfg.docking.top_k), step=1)
        seed = st.number_input("Random seed (default fixed)", min_value=0, max_value=2_147_483_647, value=int(cfg.docking.random_seed), step=1)
        contact_cutoff_A = st.number_input("Distance cutoff for contact graph (default 10 Å)", min_value=4.0, max_value=20.0, value=float(cfg.features.contact_cutoff_A), step=0.5)

    run_clicked = st.button("Run", type="primary", use_container_width=True)

    # ---- Progress indicator/status area (strict ordering) ----
    status_placeholder = st.empty()
    progress_placeholder = st.empty()

    # ---- Run handling ----
    if run_clicked:
        if receptor_file is None or ligand_file is None:
            ui_error_box("Please upload both receptor and ligand PDB files before running.")
            return

        receptor_bytes = receptor_file.getvalue()
        ligand_bytes = ligand_file.getvalue()

        try:
            ok, msg = check_lightdock_available()
            if not ok:
                ui_error_box(
                    "LightDock does not appear to be installed or available on PATH.\n\n"
                    "Verification:\n"
                    "  python scripts/check_lightdock_install.py\n\n"
                    f"Details: {msg}"
                )
                return
        except Exception as e:
            ui_error_box(f"Failed during LightDock pre-flight check: {e}")
            return

        # Background job (thread) + UI progress states (no ETA promises)
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(
            _run_pipeline,
            receptor_bytes,
            ligand_bytes,
            cfg,
            receptor_chain,
            ligand_chain,
            int(n_poses),
            int(top_k),
            int(seed),
            float(contact_cutoff_A),
        )

        with status_placeholder:
            st.info("Running pipeline (validation → LightDock → top-K → proxy → importance → exports).")

        prog = progress_placeholder.progress(0, text="Starting…")
        t0 = time.time()
        # Coarse progress loop (LightDock dominates; we avoid ETA claims)
        while not future.done():
            elapsed = time.time() - t0
            # Progress is heuristic only; it is not an ETA.
            p = min(0.90, 0.05 + (elapsed / 60.0) * 0.25)
            prog.progress(p, text="Running LightDock / computing features…")
            time.sleep(0.5)

        try:
            artifacts: RunArtifacts = future.result()
        except LightDockError as e:
            ui_error_box(
                "LightDock failed. The app did not crash, but docking could not be completed.\n\n"
                "Actionable steps:\n"
                "1) Run: python scripts/check_lightdock_install.py\n"
                "2) Confirm LightDock CLI commands are on PATH\n"
                "3) Re-try with simpler PDBs (single chain, no missing atoms)\n\n"
                f"Error: {e}"
            )
            return
        except Exception as e:
            ui_error_box(
                "Run failed with an unexpected error.\n\n"
                "Open the technical logs in the run folder if it exists.\n\n"
                f"Error: {e}"
            )
            return
        finally:
            executor.shutdown(wait=False)

        prog.progress(1.0, text="Completed.")
        status_placeholder.success(f"Completed. Run folder: {artifacts.run_dir}")

        st.session_state["artifacts"] = artifacts
        st.session_state["selected_pose_id"] = artifacts.selected_pose_id
        st.session_state["receptor_chain"] = receptor_chain
        st.session_state["ligand_chain"] = ligand_chain

    # ---- Results (strict ordering) ----
    artifacts: Optional[RunArtifacts] = st.session_state.get("artifacts")
    if not artifacts:
        return

    pose_table = artifacts.pose_table.copy()
    selected_pose_id = st.session_state.get("selected_pose_id", artifacts.selected_pose_id)

    # Required toggles (viewer controls)
    toggles = st.container()
    with toggles:
        tcol1, tcol2, tcol3 = st.columns(3)
        show_ligand = tcol1.toggle("Show/hide ligand", value=True)
        show_interface = tcol2.toggle("Show interface residues", value=True)
        color_by_importance = tcol3.toggle("Color by importance (selected pose)", value=True)

    # 3D Viewer (top of results)
    selected_pose_path = Path(pose_table.loc[pose_table["pose_id"] == selected_pose_id, "pose_pdb_path"].iloc[0])
    if color_by_importance and artifacts.colored_pose_path.exists():
        viewer_pdb_bytes = artifacts.colored_pose_path.read_bytes()
        viewer_mode = "bfactor_importance"
    else:
        viewer_pdb_bytes = selected_pose_path.read_bytes()
        viewer_mode = "plain"

    receptor_chain_for_view = st.session_state.get("receptor_chain", getattr(artifacts, "receptor_chain", "A"))
    ligand_chain_for_view = st.session_state.get("ligand_chain", getattr(artifacts, "ligand_chain", "B"))

    render_3dmol_viewer(
        pdb_bytes=viewer_pdb_bytes,
        receptor_chain=receptor_chain_for_view,
        ligand_chain=ligand_chain_for_view,
        show_ligand=show_ligand,
        show_interface=show_interface,
        mode=viewer_mode,
    )

    # Affinity proxy summary (mean + uncertainty)
    render_summary_metrics(pose_table)

    # Pose ranking table (select pose)
    new_selected = render_pose_table(pose_table, selected_pose_id)
    if new_selected != selected_pose_id:
        st.session_state["selected_pose_id"] = new_selected
        st.rerun()

    # Residue importance tables
    residue_csv = artifacts.residue_csv_path
    if residue_csv.exists():
        imp_df = pd.read_csv(residue_csv)
        render_residue_tables(imp_df, selected_pose_id=st.session_state["selected_pose_id"])
    else:
        st.warning("Residue importance CSV not found for this run.")

    # Downloads section
    render_downloads(
        report_path=artifacts.report_path,
        residue_csv_path=artifacts.residue_csv_path,
        docked_pose_path=artifacts.docked_pose_path,
        colored_pose_path=artifacts.colored_pose_path,
    )


if __name__ == "__main__":
    main()
