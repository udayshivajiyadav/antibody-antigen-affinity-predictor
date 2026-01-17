from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from aa_affinity.logging import get_logger
from aa_affinity.utils.files import safe_mkdir

logger = get_logger()


class LightDockError(RuntimeError):
    pass


def _which(cmd: str) -> Optional[str]:
    return shutil.which(cmd)


def _pick_cmd(candidates: List[str]) -> Optional[str]:
    for c in candidates:
        p = _which(c)
        if p:
            return p
    return None


def check_lightdock_available() -> Tuple[bool, str]:
    """
    Detect common LightDock entrypoints. For LightDock3 workflows we need:
      - lightdock3_setup.py
      - lightdock3.py
      - lgd_generate_conformations.py  (to produce actual docked complex PDBs)
    """
    setup_candidates = ["lightdock3_setup.py", "lightdock_setup.py", "lightdock_setup"]
    dock_candidates = ["lightdock3.py", "lightdock", "lightdock.py"]
    gen_candidates = ["lgd_generate_conformations.py"]
    rank_candidates = ["lgd_rank.py"]  # optional

    setup_cmd = _pick_cmd(setup_candidates)
    dock_cmd = _pick_cmd(dock_candidates)
    gen_cmd = _pick_cmd(gen_candidates)
    rank_cmd = _pick_cmd(rank_candidates)

    missing = []
    if not setup_cmd:
        missing.append(f"setup({setup_candidates})")
    if not dock_cmd:
        missing.append(f"dock({dock_candidates})")
    if not gen_cmd:
        missing.append(f"generate({gen_candidates})")

    if missing:
        return False, f"Missing required LightDock commands: {', '.join(missing)}"

    return True, f"Found: setup={setup_cmd}, dock={dock_cmd}, generate={gen_cmd}, rank={rank_cmd}"


@dataclass
class DockingOutput:
    pose_table: pd.DataFrame
    setup_json: Optional[Path] = None
    out_dir: Optional[Path] = None


def _run(cmd: List[str], cwd: Path) -> subprocess.CompletedProcess:
    logger.info(f"Running command: {' '.join(cmd)} (cwd={cwd})")
    try:
        cp = subprocess.run(
            cmd,
            cwd=str(cwd),
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except FileNotFoundError as e:
        raise LightDockError(f"Command not found: {cmd[0]}") from e

    if cp.stdout:
        logger.info(cp.stdout[-2000:])
    if cp.stderr:
        logger.info(cp.stderr[-2000:])

    if cp.returncode != 0:
        raise LightDockError(
            f"Command failed (code={cp.returncode}): {' '.join(cmd)}\n"
            f"Stderr:\n{cp.stderr[-2000:]}"
        )
    return cp


def _find_setup_json(out_dir: Path) -> Optional[Path]:
    jsons = sorted(out_dir.glob("*.json"))
    return jsons[0] if jsons else None


def _read_setup_params(setup_json: Path) -> dict:
    try:
        return json.loads(setup_json.read_text())
    except Exception:
        return {}


def _find_swarm_dirs(out_dir: Path) -> List[Path]:
    swarms = [p for p in out_dir.glob("swarm_*") if p.is_dir()]

    def key(p: Path) -> int:
        m = re.search(r"swarm_(\d+)", p.name)
        return int(m.group(1)) if m else 10**9

    return sorted(swarms, key=key)


def _find_last_gso_file(swarm_dir: Path) -> Optional[Path]:
    gso_files = [p for p in swarm_dir.glob("gso_*.out") if p.is_file()]
    if not gso_files:
        return None

    def step_num(p: Path) -> int:
        m = re.search(r"gso_(\d+)\.out", p.name)
        return int(m.group(1)) if m else -1

    return sorted(gso_files, key=step_num)[-1]


def _looks_like_swarm_points(pdb_path: Path, max_lines: int = 200) -> bool:
    """
    Filter out LightDock swarm/glowworm point clouds (residue name SWR, chain Z, etc.).
    """
    try:
        atom_lines = []
        for line in pdb_path.read_text(errors="ignore").splitlines():
            if line.startswith("ATOM"):
                atom_lines.append(line)
                if len(atom_lines) >= max_lines:
                    break
        if not atom_lines:
            return True

        resnames = [ln[17:20].strip().upper() for ln in atom_lines if len(ln) >= 20]
        if not resnames:
            return True

        bad = {"SWR", "GWO", "GLW"}
        bad_frac = sum(r in bad for r in resnames) / max(1, len(resnames))
        return bad_frac > 0.8
    except Exception:
        return True


def _collect_complex_pdbs(out_dir: Path) -> List[Path]:
    patterns = [
        "swarm_*/conf_*.pdb",
        "swarm_*/conformation_*.pdb",
        "swarm_*/*.pdb",
    ]
    pdbs: List[Path] = []
    for pat in patterns:
        pdbs.extend([p for p in out_dir.glob(pat) if p.is_file()])

    filtered = []
    for p in pdbs:
        if _looks_like_swarm_points(p):
            continue
        filtered.append(p)

    uniq: List[Path] = []
    seen = set()
    for p in filtered:
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        uniq.append(p)
    return uniq


def _parse_rank_by_scoring(out_dir: Path) -> Optional[pd.DataFrame]:
    """
    Parse rank_by_scoring.list if present; otherwise return None.
    """
    rank_file = next((p for p in out_dir.glob("rank_by_scoring.list") if p.is_file()), None)
    if not rank_file:
        return None

    rows = []
    for line in rank_file.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            score = float(parts[-1])
        except ValueError:
            continue
        pose_id = "_".join(parts[:-1])
        rows.append((pose_id, score))

    if not rows:
        return None

    df = pd.DataFrame(rows, columns=["pose_id", "lightdock_score"]).sort_values("lightdock_score", ascending=True)
    df["rank"] = range(1, len(df) + 1)
    return df.reset_index(drop=True)


def run_lightdock(
    receptor_pdb_path: Path,
    ligand_pdb_path: Path,
    out_dir: Path,
    n_poses: int,
    seed: int,
    steps: int = 200,
) -> DockingOutput:
    """
    LightDock3 runner that:
      1) runs setup with --noh and --noxt (to avoid DFIRE OXT/hydrogen failures)
      2) runs docking
      3) generates conformations from gso_*.out
      4) collects docked complex PDBs
    """
    receptor_pdb_path = receptor_pdb_path.resolve()
    ligand_pdb_path = ligand_pdb_path.resolve()
    out_dir = out_dir.resolve()

    # Important: wipe LightDock out_dir for deterministic reruns (avoids "already exists" setup failures)
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    safe_mkdir(out_dir)

    ok, msg = check_lightdock_available()
    if not ok:
        raise LightDockError(msg)

    setup_cmd = _pick_cmd(["lightdock3_setup.py", "lightdock_setup.py", "lightdock_setup"])
    dock_cmd = _pick_cmd(["lightdock3.py", "lightdock", "lightdock.py"])
    gen_cmd = _pick_cmd(["lgd_generate_conformations.py"])
    rank_cmd = _pick_cmd(["lgd_rank.py"])  # optional

    if not setup_cmd or not dock_cmd or not gen_cmd:
        raise LightDockError(f"LightDock commands not found/complete. Details: {msg}")
    
    # Always start from a clean LightDock workspace.
    # LightDock setup will fail if its generated files already exist.
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    safe_mkdir(out_dir)


    # 1) Setup
    # Your LightDock build supports --noh and --noxt (seen in help); it does NOT support --scoring.
    setup_args = [
        setup_cmd,
        str(receptor_pdb_path),
        str(ligand_pdb_path),
        "--noh",
        "--noxt",
    ]
    _run(setup_args, cwd=out_dir)

    setup_json = _find_setup_json(out_dir)
    if setup_json is None:
        raise LightDockError("Could not find setup.json in LightDock output directory after setup.")
    setup_json = setup_json.resolve()
    setup_params = _read_setup_params(setup_json)

    # Use glowworms from setup.json when possible; otherwise fall back to n_poses
    glowworms = int(setup_params.get("glowworms") or n_poses)
    glowworms = max(1, min(glowworms, int(n_poses)))

    # 2) Docking
    # LightDock3 standard usage: lightdock3.py setup.json <steps>
    dock_attempts = [
        [dock_cmd, str(setup_json), str(int(steps))],
        [dock_cmd, str(setup_json), "-steps", str(int(steps))],
        [dock_cmd, str(setup_json)],
    ]

    last_err: Optional[Exception] = None
    for cmd in dock_attempts:
        try:
            _run(cmd, cwd=out_dir)
            last_err = None
            break
        except LightDockError as e:
            last_err = e
            continue

    if last_err is not None:
        raise LightDockError(f"LightDock docking failed. Last error:\n{last_err}")

    # 3) Generate conformations (actual complex PDBs)
    swarm_dirs = _find_swarm_dirs(out_dir)
    if not swarm_dirs:
        raise LightDockError("No swarm_* directories found after docking. Check LightDock output/logs.")

    generated_any = False
    for sdir in swarm_dirs:
        gso_last = _find_last_gso_file(sdir)
        if gso_last is None:
            continue

        # Important: run inside the swarm dir and pass gso file by name
        _run(
            [gen_cmd, str(receptor_pdb_path), str(ligand_pdb_path), str(gso_last.name), str(int(glowworms))],
            cwd=sdir,
        )
        generated_any = True

    if not generated_any:
        raise LightDockError("Could not generate conformations: no gso_*.out files found in swarm directories.")

    # 4) Optional ranking
    if rank_cmd:
        try:
            # Many LightDock versions use: lgd_rank.py <n_swarms> <steps>
            n_swarms = int(setup_params.get("swarms") or len(swarm_dirs) or 1)
            _run([rank_cmd, str(int(n_swarms)), str(int(steps))], cwd=out_dir)
        except Exception as e:
            logger.info(f"Ranking step failed (continuing without ranking): {e}")

    # 5) Collect docked complex PDBs
    pdbs = _collect_complex_pdbs(out_dir)
    if not pdbs:
        raise LightDockError(
            "No docked complex PDBs found after generating conformations. "
            "Inspect swarm_*/ for generated PDBs; naming may differ across versions."
        )

    pdbs_sorted = sorted(pdbs, key=lambda p: p.as_posix())
    ranking_df = _parse_rank_by_scoring(out_dir)

    if ranking_df is None:
        pose_ids = [f"pose_{i:04d}" for i in range(1, len(pdbs_sorted) + 1)]
        scores = [float(i) for i in range(1, len(pdbs_sorted) + 1)]
        pose_table = pd.DataFrame(
            {
                "rank": list(range(1, len(pdbs_sorted) + 1)),
                "pose_id": pose_ids,
                "lightdock_score": scores,
                "pose_pdb_path": [str(p.resolve()) for p in pdbs_sorted],
            }
        )
    else:
        n = min(len(ranking_df), len(pdbs_sorted))
        pose_table = ranking_df.iloc[:n].copy()
        pose_table["pose_pdb_path"] = [str(p.resolve()) for p in pdbs_sorted[:n]]
        pose_table = pose_table.sort_values("lightdock_score", ascending=True).reset_index(drop=True)
        pose_table["rank"] = range(1, len(pose_table) + 1)

    return DockingOutput(pose_table=pose_table, setup_json=setup_json, out_dir=out_dir)
