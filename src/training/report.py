from __future__ import annotations

import json
from pathlib import Path


def generate_comparison_report(metrics: dict, output_dir: Path) -> None:
    """Write a markdown report comparing baseline, production and hybrid models.
    `metrics` is the dict returned by `train_from_csv` (contains
    `candidate_validation`, `validation`, `test`).
    The report is saved as `training_report.md` inside `output_dir / "reports"`.
    """
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "training_report.md"

    # Extract validation metrics per candidate
    candidate_metrics = metrics.get("candidate_validation", {})
    lines = ["# Моделі – порівняння метрик\n"]
    for name, vals in candidate_metrics.items():
        lines.append(f"## {name}\n")
        for key, value in vals.items():
            lines.append(f"- **{key}**: {value:.4f}\n")
        lines.append("\n")

    # Overall validation and test metrics
    for split in ("validation", "test"):
        split_metrics = metrics.get(split, {})
        if not split_metrics:
            continue
        lines.append(f"## {split.capitalize()} метрики\n")
        for key, value in split_metrics.items():
            lines.append(f"- **{key}**: {value:.4f}\n")
        lines.append("\n")

    report_path.write_text("".join(lines), encoding="utf-8")
