"""Run folders: manifest.json (what exactly was run), result.json, CSV tables, figures."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from ..monitoring.system import environment


def new_run(root: Path, name: str, title: str, config: dict, **extra) -> tuple[Path, dict]:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    folder = Path(root) / f"{stamp}-{name}"
    folder.mkdir(parents=True)
    manifest = {"id": folder.name, "kind": name, "title": title, "created": time.time(), "status": "running",
                "config": config, "environment": environment(), **extra}
    save(folder / "manifest.json", manifest)
    return folder, manifest


def save(path: Path, data) -> None:
    """All or nothing, because the dashboard reads these files while a run writes them."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, indent=1, default=str))
    part.replace(path)


def finish(folder: Path, manifest: dict, result: dict, tables: dict[str, list[dict]]) -> None:
    save(folder / "result.json", result)
    for name, rows in tables.items():
        if rows:
            with open(folder / f"{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                w.writeheader()
                w.writerows(rows)
    manifest.update(status="done", seconds=round(time.time() - manifest["created"], 1))
    save(folder / "manifest.json", manifest)
