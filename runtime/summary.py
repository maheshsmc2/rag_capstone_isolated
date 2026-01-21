import json
from pathlib import Path


RUNS_DIR = Path("runs")


def load_latest_summary():
    runs = sorted(RUNS_DIR.glob("*"), reverse=True)
    if not runs:
        return {"error": "no runs found"}

    summary_file = runs[0] / "summary.json"
    if not summary_file.exists():
        return {"error": "summary.json missing"}

    return json.loads(summary_file.read_text())
