# Counts state transitions and reports the thesis measurements. See docs/main.md sections 3.11, 3.12, and 3.13.
from __future__ import annotations

import json
from collections import Counter

import config
from measurement import severity
from measurement.states import (
    MATCHED_REACHABLE,
    MATCHED_STATES,
    MISSING_EMBEDDING_ONLY,
    MISSING_GRAPH_SUPPORTED,
    MISSING_INVISIBLE,
    MISSING_STATES,
    MISSING_VISIBLE_STATES,
    STATES,
    load_states,
)

TripleKey = tuple[str, int]


def snapshot_labels() -> list[str]:
    """Return fixed snapshot labels from Round 0 through iter_6."""
    return ["round_0"] + [f"iter_{index}" for index in range(1, config.loop_refinement_iterations + 1)]


def state_key_set(snapshot: dict[str, list[dict[str, object]]]) -> set[TripleKey]:
    """Return stable triple identities from one snapshot."""
    return {(str(question_id), int(row["reference_triple_index"])) for question_id, rows in snapshot.items() for row in rows}


def assert_key_sets_agree(per_label: dict[str, dict[str, list[dict[str, object]]]]) -> None:
    """Raise when snapshots do not contain the same frozen R keys."""
    expected: set[TripleKey] | None = None
    expected_label = None
    for label, snapshot in per_label.items():
        keys = state_key_set(snapshot)
        if expected is None:
            expected = keys
            expected_label = label
        elif keys != expected:
            missing = sorted(expected - keys)[:5]
            extra = sorted(keys - expected)[:5]
            raise ValueError(f"state key set mismatch for {label} against {expected_label}: missing={missing} extra={extra}")


def state_sequences(labels: list[str] | None = None, states_by_label: dict[str, dict[str, list[dict[str, object]]]] | None = None) -> dict[TripleKey, list[str]]:
    """Return each triple's state sequence across snapshots."""
    chosen_labels = labels or snapshot_labels()
    per_label = states_by_label or {label: load_states(label) for label in chosen_labels}
    assert_key_sets_agree(per_label)
    sequences: dict[TripleKey, list[str]] = {}
    for label_index, label in enumerate(chosen_labels):
        for question_id, rows in per_label[label].items():
            for row in rows:
                key = (str(question_id), int(row["reference_triple_index"]))
                sequences.setdefault(key, [""] * len(chosen_labels))
                sequences[key][label_index] = str(row["state"])
    return sequences


def severity_trajectory(labels: list[str] | None = None) -> dict[str, object]:
    """Read stored severity means across snapshots."""
    chosen_labels = labels or snapshot_labels()
    raw = []
    path = []
    for label in chosen_labels:
        report = severity.load_severity(label)
        raw.append(dict(report["raw"]).get("mean"))  # type: ignore[arg-type]
        path.append(dict(report["path"]).get("mean"))  # type: ignore[arg-type]
    return {"labels": chosen_labels, "raw_mean": raw, "path_mean": path}


def closure_rates(sequences: dict[TripleKey, list[str]], first_index: int, last_index: int) -> dict[str, object]:
    """Return per question closure counts for visible and invisible starts."""
    per_question: dict[str, dict[str, int]] = {}
    for (question_id, _), sequence in sequences.items():
        first_state = sequence[first_index]
        last_state = sequence[last_index]
        bucket = per_question.setdefault(question_id, {"visible_closed": 0, "visible_total": 0, "invisible_closed": 0, "invisible_total": 0})
        if first_state in MISSING_VISIBLE_STATES:
            bucket["visible_total"] += 1
            bucket["visible_closed"] += int(last_state in MATCHED_STATES)
        elif first_state == MISSING_INVISIBLE:
            bucket["invisible_total"] += 1
            bucket["invisible_closed"] += int(last_state in MATCHED_STATES)
    return {"per_question": per_question}


def persistent_invisibility(sequences: dict[TripleKey, list[str]], first_index: int, last_index: int) -> dict[str, object]:
    """Return persistent invisibility counts and triple keys."""
    per_question: dict[str, dict[str, int]] = {}
    persisted_keys: list[list[object]] = []
    for key, sequence in sequences.items():
        question_id = key[0]
        bucket = per_question.setdefault(question_id, {"persisted": 0, "started": 0})
        if sequence[first_index] == MISSING_INVISIBLE:
            bucket["started"] += 1
            if sequence[last_index] == MISSING_INVISIBLE:
                bucket["persisted"] += 1
                persisted_keys.append([key[0], key[1]])
    return {"per_question": per_question, "persisted_keys": persisted_keys}


def transition_matrix(sequences: dict[TripleKey, list[str]], from_index: int, to_index: int) -> dict[str, dict[str, int]]:
    """Return raw transition counts between two snapshots."""
    matrix = {row: {col: 0 for col in STATES} for row in STATES}
    for sequence in sequences.values():
        matrix[sequence[from_index]][sequence[to_index]] += 1
    return matrix


def regression_count(matrix: dict[str, dict[str, int]]) -> int:
    """Return matched to missing regression count from one matrix."""
    return sum(matrix[row][col] for row in MATCHED_STATES for col in MISSING_STATES)


def ratio_from_counts(per_question: dict[str, dict[str, int]], numerator_key: str, denominator_key: str) -> float | None:
    """Return pooled ratio across per question count buckets."""
    numerator = sum(item[numerator_key] for item in per_question.values())
    denominator = sum(item[denominator_key] for item in per_question.values())
    return numerator / denominator if denominator else None


def contingency_invisible_share(sequences: dict[TripleKey, list[str]], first_index: int) -> float | None:
    """Return invisible among missing at the first snapshot for the thesis contingency."""
    counts = Counter(sequence[first_index] for sequence in sequences.values())
    missing_total = sum(counts[state] for state in MISSING_STATES)
    return counts[MISSING_INVISIBLE] / missing_total if missing_total else None


def report(labels: list[str] | None = None, states_by_label: dict[str, dict[str, list[dict[str, object]]]] | None = None) -> dict[str, object]:
    """Assemble transition measurements from stored or provided state snapshots."""
    chosen_labels = labels or snapshot_labels()
    sequences = state_sequences(chosen_labels, states_by_label)
    first_index = chosen_labels.index(config.first_snapshot_label) if config.first_snapshot_label in chosen_labels else 0
    last_index = chosen_labels.index(config.last_snapshot_label) if config.last_snapshot_label in chosen_labels else len(chosen_labels) - 1
    closures = closure_rates(sequences, first_index, last_index)
    persistent = persistent_invisibility(sequences, first_index, last_index)
    matrices = []
    for index in range(len(chosen_labels) - 1):
        matrix = transition_matrix(sequences, index, index + 1)
        matrices.append({"from": chosen_labels[index], "to": chosen_labels[index + 1], "matrix": matrix, "regression_count": regression_count(matrix)})
    return {
        "labels": chosen_labels,
        "first_snapshot": chosen_labels[first_index],
        "last_snapshot": chosen_labels[last_index],
        "severity_trajectory": severity_trajectory(chosen_labels) if states_by_label is None else None,
        "closure_rates": {
            **closures,
            "visible_rate": ratio_from_counts(closures["per_question"], "visible_closed", "visible_total"),  # type: ignore[arg-type]
            "invisible_rate": ratio_from_counts(closures["per_question"], "invisible_closed", "invisible_total"),  # type: ignore[arg-type]
        },
        "persistent_invisibility": {
            **persistent,
            "rate": ratio_from_counts(persistent["per_question"], "persisted", "started"),  # type: ignore[arg-type]
        },
        "contingency_invisible_share": contingency_invisible_share(sequences, first_index),
        "transition_matrices": matrices,
    }


def store_report(payload: dict[str, object]) -> None:
    """Write the transition report under runs."""
    config.measurement_runs_dir.mkdir(parents=True, exist_ok=True)
    config.transitions_report_path().write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_report() -> dict[str, object]:
    """Load the transition report."""
    return dict(json.loads(config.transitions_report_path().read_text(encoding="utf-8")))


def state_flip_rate(first: dict[str, list[dict[str, object]]], second: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    """Return state flip rate between two classifications under the same schema."""
    first_keys = state_key_set(first)
    second_keys = state_key_set(second)
    if first_keys != second_keys:
        raise ValueError("state classifications have different key sets")
    total = flipped = matched_to_missing = 0
    first_by_key = {(qid, int(row["reference_triple_index"])): str(row["state"]) for qid, rows in first.items() for row in rows}
    second_by_key = {(qid, int(row["reference_triple_index"])): str(row["state"]) for qid, rows in second.items() for row in rows}
    for key, first_state in first_by_key.items():
        second_state = second_by_key[key]
        total += 1
        flipped += int(first_state != second_state)
        matched_to_missing += int(first_state in MATCHED_STATES and second_state in MISSING_STATES)
    return {"flipped": flipped, "total": total, "flip_rate": flipped / total if total else None, "matched_to_missing": matched_to_missing}
