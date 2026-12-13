"""
Evaluation dashboard endpoint — serves the most recent comparison-experiment
report (produced by `python -m app.evaluation.evaluator`, saved under
evaluation/reports/) so the frontend's evaluation dashboard screen has real
numbers to render instead of mock data.
"""
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/evaluation", tags=["evaluation"])

_REPORTS_DIR = Path(__file__).resolve().parents[3] / "evaluation" / "reports"


@router.get("/latest")
def latest_report():
    if not _REPORTS_DIR.exists():
        raise HTTPException(status_code=404, detail="No evaluation reports found yet. Run the evaluation harness first.")

    reports = sorted(_REPORTS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not reports:
        raise HTTPException(status_code=404, detail="No evaluation reports found yet. Run the evaluation harness first.")

    with open(reports[0]) as f:
        return json.load(f)
