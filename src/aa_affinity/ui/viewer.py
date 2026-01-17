from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

try:
    import py3Dmol
except Exception:  # pragma: no cover
    py3Dmol = None


def render_3dmol_viewer(
    pdb_bytes: bytes,
    receptor_chain: str,
    ligand_chain: str,
    show_ligand: bool,
    show_interface: bool,
    mode: str = "plain",
) -> None:
    st.subheader("3D Viewer")

    if py3Dmol is None:
        st.warning("3D viewer dependencies are missing. Install py3Dmol to enable rendering.")
        return

    pdb_text = pdb_bytes.decode("utf-8", errors="ignore")

    view = py3Dmol.view(width=1200, height=520)
    view.addModel(pdb_text, "pdb")

    view.setStyle({"cartoon": {"color": "spectrum"}})

    view.setStyle({"chain": receptor_chain}, {"cartoon": {"opacity": 1.0}})
    if show_ligand:
        view.setStyle({"chain": ligand_chain}, {"cartoon": {"opacity": 1.0}})
    else:
        view.setStyle({"chain": ligand_chain}, {"cartoon": {"opacity": 0.0}})

    if mode == "bfactor_importance":
        view.setStyle(
            {},
            {"cartoon": {"colorscheme": {"prop": "b", "gradient": "roygb", "min": 0, "max": 100}}},
        )

    if show_interface:
        view.addStyle({"chain": receptor_chain}, {"stick": {"opacity": 0.15}})
        if show_ligand:
            view.addStyle({"chain": ligand_chain}, {"stick": {"opacity": 0.15}})

    view.zoomTo()
    components.html(view._make_html(), height=560, width=1250)
