# Classifies reference triples into the five thesis states. See docs/main.md sections 3.9 and 3.10.
from __future__ import annotations

import json

import config

MATCHED_REACHABLE = "matched_reachable"
MATCHED_UNREACHABLE = "matched_unreachable"
MISSING_GRAPH_SUPPORTED = "missing_graph_supported"
MISSING_EMBEDDING_ONLY = "missing_embedding_only"
MISSING_INVISIBLE = "missing_invisible"

STATES = (
    MATCHED_REACHABLE,
    MATCHED_UNREACHABLE,
    MISSING_GRAPH_SUPPORTED,
    MISSING_EMBEDDING_ONLY,
    MISSING_INVISIBLE,
)

MATCHED_STATES = (MATCHED_REACHABLE, MATCHED_UNREACHABLE)
MISSING_VISIBLE_STATES = (MISSING_GRAPH_SUPPORTED, MISSING_EMBEDDING_ONLY)
MISSING_STATES = (MISSING_GRAPH_SUPPORTED, MISSING_EMBEDDING_ONLY, MISSING_INVISIBLE)


def in_top_five(rank_map_for_run: dict[str, int], passage_id: str) -> bool:
    """Return whether one passage reaches the configured top five cutoff."""
    rank = rank_map_for_run.get(passage_id)
    return rank is not None and int(rank) < config.hipporag_top_k


def retrieval_labels(record: dict[str, object], passage_id: str) -> dict[str, bool]:
    """Return top five and routed flags for one source passage."""
    top_five = in_top_five(dict(record["run1_rank"]), passage_id)  # type: ignore[arg-type]
    top_five_run2 = in_top_five(dict(record["run2_rank"]), passage_id)  # type: ignore[arg-type]
    return {"top_five": top_five, "routed": top_five and not top_five_run2}


def classify_triple(matched: bool, top_five: bool, routed: bool) -> str:
    """Return one of the five states from edge, top five, and routed dimensions."""
    if matched:
        return MATCHED_REACHABLE if top_five and routed else MATCHED_UNREACHABLE
    if not top_five:
        return MISSING_INVISIBLE
    return MISSING_GRAPH_SUPPORTED if routed else MISSING_EMBEDDING_ONLY


def classify_snapshot(labeled: dict[str, list[dict[str, object]]], records: dict[str, dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    """Classify every matched/missing reference triple for one snapshot."""
    classified: dict[str, list[dict[str, object]]] = {}
    for question_id, triples in labeled.items():
        if question_id not in records:
            raise KeyError(f"missing retrieval record for question {question_id}")
        record = records[question_id]
        zero_triple = bool(record.get("zero_triple_stratum"))
        rows = []
        for triple in triples:
            passage_id = str(triple["source_passage_id"])
            labels = retrieval_labels(record, passage_id)
            state = classify_triple(bool(triple["matched"]), labels["top_five"], labels["routed"])
            rows.append(
                {
                    **triple,
                    "top_five": labels["top_five"],
                    "routed": labels["routed"],
                    "state": state,
                    "zero_triple_stratum": zero_triple,
                }
            )
        classified[str(question_id)] = rows
    return classified


def store_states(classified: dict[str, list[dict[str, object]]], iteration_label: str) -> None:
    """Write per snapshot states under runs."""
    config.measurement_runs_dir.mkdir(parents=True, exist_ok=True)
    config.states_path(iteration_label).write_text(json.dumps(classified, indent=2), encoding="utf-8")


def load_states(iteration_label: str) -> dict[str, list[dict[str, object]]]:
    """Load per snapshot states keyed by question id."""
    return {str(key): list(value) for key, value in json.loads(config.states_path(iteration_label).read_text(encoding="utf-8")).items()}
