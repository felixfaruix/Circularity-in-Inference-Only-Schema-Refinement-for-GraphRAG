# Computes per iteration severity from matcher output only. See docs/main.md section 3.10.
from __future__ import annotations

import json
import statistics

import config


def severity_per_question(labeled_question: list[dict[str, object]]) -> dict[str, float | None]:
    """Return raw and reasoning path severity for one question."""
    total = len(labeled_question)
    missing = sum(1 for triple in labeled_question if not bool(triple.get("matched")))
    path_triples = [triple for triple in labeled_question if bool(triple.get("in_r_path"))]
    path_missing = sum(1 for triple in path_triples if not bool(triple.get("matched")))
    return {
        "raw": missing / total if total else None,
        "path": path_missing / len(path_triples) if path_triples else None,
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _summary(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean": statistics.fmean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "iqr_low": _percentile(values, 0.25),
        "iqr_high": _percentile(values, 0.75),
        "tail_p90": _percentile(values, 0.90),
        "tail_p95": _percentile(values, 0.95),
    }


def severity_report(labeled: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    """Return per question severity and one iteration aggregate summary."""
    per_question = {question_id: severity_per_question(triples) for question_id, triples in labeled.items()}
    raw_values = [float(item["raw"]) for item in per_question.values() if item["raw"] is not None]
    path_values = [float(item["path"]) for item in per_question.values() if item["path"] is not None]
    return {
        "per_question": per_question,
        "raw": _summary(raw_values),
        "path": _summary(path_values),
        "num_questions": len(per_question),
    }


def store_severity(report: dict[str, object], noise_floor: float | None, iteration_label: str) -> None:
    """Write the per iteration severity report with an externally measured R noise floor."""
    payload = {**report, "faithfulness_noise_floor": noise_floor}
    config.measurement_runs_dir.mkdir(parents=True, exist_ok=True)
    config.severity_report_path(iteration_label).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_severity(iteration_label: str) -> dict[str, object]:
    """Load one per iteration severity report."""
    return dict(json.loads(config.severity_report_path(iteration_label).read_text(encoding="utf-8")))
