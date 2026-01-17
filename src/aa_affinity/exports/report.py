from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def write_report_json(report: Dict[str, Any], out_path: Path) -> None:
    out_path.write_text(json.dumps(report, indent=2, sort_keys=False))
