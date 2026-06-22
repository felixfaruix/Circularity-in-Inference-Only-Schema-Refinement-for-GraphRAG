# Runs the post-hoc measurement pass over frozen loop snapshots. See docs/main.md sections 3.9 to 3.13.
from __future__ import annotations

import json

import config
from data.population import load_judged_population
from data.twowiki import load_records as load_twowiki_records
from measurement import faithfulness, states, transitions
from measurement.matching import authoritative_reference, load_matches, match_reference, store_matches
from measurement.severity import load_severity, severity_report, store_severity
from retrieval.hipporag import load_records as load_retrieval_records


def ensure_matches(iteration_label: str, reference_by_question: dict[str, list[dict[str, object]]], force: bool = False) -> dict[str, list[dict[str, object]]]:
    """Load existing matcher output or compute and store it when missing or forced."""
    if config.matcher_output_path(iteration_label).exists() and not force:
        return load_matches(iteration_label)
    labeled = match_reference(iteration_label, reference_by_question)
    store_matches(labeled, iteration_label)
    return labeled


def ensure_severity(iteration_label: str, labeled: dict[str, list[dict[str, object]]], noise_floor: float | None, force: bool = False) -> dict[str, object]:
    """Load existing severity output or compute and store it when missing or forced."""
    if config.severity_report_path(iteration_label).exists() and not force:
        return load_severity(iteration_label)
    report = severity_report(labeled)
    store_severity(report, noise_floor, iteration_label)
    return {**report, "faithfulness_noise_floor": noise_floor}


def classify_and_store(iteration_label: str, labeled: dict[str, list[dict[str, object]]], force: bool = False) -> dict[str, list[dict[str, object]]]:
    """Load existing states or classify and store them when missing or forced."""
    if config.states_path(iteration_label).exists() and not force:
        return states.load_states(iteration_label)
    retrieval_records = load_retrieval_records(iteration_label)
    classified = states.classify_snapshot(labeled, retrieval_records)
    states.store_states(classified, iteration_label)
    return classified


def question_texts() -> dict[str, str]:
    """Return question text keyed by judged population id."""
    records = load_twowiki_records(config.active_split_path)
    records_by_id = {record.id: record for record in records}
    return {question_id: records_by_id[question_id].question for question_id in load_judged_population()}


def run_measurement(force_rematch: bool = False, force_recompute: bool = False) -> dict[str, object]:
    """Run the post-hoc measurement pass over stored loop snapshots."""
    labels = transitions.snapshot_labels()
    reference = authoritative_reference()
    floor = faithfulness.noise_floor(reference)
    states_by_label = {}
    for label in labels:
        labeled = ensure_matches(label, reference, force=force_rematch or force_recompute)
        ensure_severity(label, labeled, floor, force=force_recompute)
        states_by_label[label] = classify_and_store(label, labeled, force=force_recompute)
    report = transitions.report(labels)
    transitions.store_report(report)
    return report
