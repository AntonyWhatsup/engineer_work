from __future__ import annotations

from pathlib import Path


def generate_comparison_report(metrics: dict, output_dir: Path) -> None:
    """Write a markdown report comparing baseline, production and hybrid models.

    * ``metrics`` – dict returned by ``train_from_csv``. It contains:
        - ``candidate_validation`` – per‑candidate validation metrics
        - ``validation`` – overall validation metrics
        - ``test`` – overall test metrics
    * ``output_dir`` – directory where the report will be stored. The function creates a
      sub‑folder ``reports`` and writes ``training_report.md`` inside it.
    """
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "training_report.md"

    lines: list[str] = []
    lines.append("# Моделі – порівняння метрик\n")

    # === Candidate (baseline / production / hybrid) validation metrics ===
    candidate_metrics = metrics.get("candidate_validation", {})
    for name, vals in candidate_metrics.items():
        lines.append(f"## {name}\n")
        for key, value in vals.items():
            # Some values are scalars (float/int) while others may be lists/arrays.
            if isinstance(value, (int, float)):
                lines.append(f"- **{key}**: {value:.4f}\n")
            else:
                # Fallback to ``str`` – keeps the report readable without raising.
                lines.append(f"- **{key}**: {value}\n")
        lines.append("\n")

    # === Overall validation and test metrics ===
    for split in ("validation", "test"):
        split_metrics = metrics.get(split, {})
        if not split_metrics:
            continue
        lines.append(f"## {split.capitalize()} метрики\n")
        for key, value in split_metrics.items():
            if isinstance(value, (int, float)):
                lines.append(f"- **{key}**: {value:.4f}\n")
            else:
                lines.append(f"- **{key}**: {value}\n")
        lines.append("\n")

    report_path.write_text("".join(lines), encoding="utf-8")
