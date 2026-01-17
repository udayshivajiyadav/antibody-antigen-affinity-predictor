from __future__ import annotations

import shutil
import sys


def main() -> int:
    candidates = [
    "lightdock3_setup.py",
    "lightdock3.py",
    "lightdock_setup.py",
    "lightdock_setup",
    "lightdock",
    "lightdock.py",
    ]
    found = {c: shutil.which(c) for c in candidates}
    ok = any(v is not None for v in found.values())

    print("LightDock CLI discovery:")
    for k, v in found.items():
        print(f"  {k:18s}: {v}")

    if not ok:
        print("\nERROR: No LightDock commands found on PATH.")
        print("Install LightDock and ensure its CLI entrypoints are available in your shell environment.")
        return 1

    # Stronger check: we want at least setup + dock
    if (found["lightdock_setup.py"] or found["lightdock_setup"]) and (found["lightdock"] or found["lightdock.py"]):
        print("\nOK: Setup and docking commands appear available.")
        return 0

    print("\nWARNING: Partial LightDock installation detected (missing setup or docking entrypoint).")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
