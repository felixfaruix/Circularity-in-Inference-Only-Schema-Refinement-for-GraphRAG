# Runs the post-loop injection probe on rebuilt graph copies. See docs/main.md section 3.11.
from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import config
from data.corpus import corpus_docs, load_corpus
from extraction import extractor
from retrieval import hipporag


def inject_triple(triples_by_passage: dict[str, list[dict[str, str]]], reference_triple: dict[str, object]) -> dict[str, list[dict[str, str]]]:
    """Return a deep-copied extraction artifact with one reference triple appended."""
    injected = copy.deepcopy(triples_by_passage)
    passage_id = str(reference_triple["source_passage_id"])
    injected.setdefault(passage_id, []).append(
        {
            "subject": str(reference_triple["subject"]),
            "relation": str(reference_triple["relation"]),
            "object": str(reference_triple["object"]),
        }
    )
    return injected


def build_probe_graph(triples_by_passage: dict[str, list[dict[str, str]]], probe_label: str) -> Any:
    """Build a fresh HippoRAG graph copy from injected triples."""
    if not config.hipporag_llm_base_url or not config.hipporag_embedding_base_url:
        raise RuntimeError("Set HIPPORAG_LLM_BASE_URL and HIPPORAG_EMBEDDING_BASE_URL before building probe graph.")
    hipporag.install_vllm_import_shim()
    from hipporag import HippoRAG

    pool, _ = load_corpus()
    hippo = HippoRAG(
        save_dir=str(config.measurement_runs_dir / "probe_graphs" / probe_label),
        llm_model_name=config.hipporag_llm_model_id,
        llm_base_url=config.hipporag_llm_base_url,
        embedding_model_name=config.hipporag_embedding_model_id,
        embedding_base_url=config.hipporag_embedding_base_url,
    )
    hippo.global_config.force_index_from_scratch = True
    hippo.global_config.force_openie_from_scratch = True
    hippo.openie = hipporag.SchemaGuidedOpenIE(triples_by_passage)
    hippo.index(corpus_docs(pool))
    return hippo


def probe_one(
    reference_triple: dict[str, object],
    question: str,
    probe_label: str,
    base_extraction: dict[str, list[dict[str, str]]] | None = None,
    graph_builder: Callable[[dict[str, list[dict[str, str]]], str], Any] = build_probe_graph,
    ranker: Callable[[Any, str], list[str]] | None = None,
) -> bool:
    """Return whether injecting one reference triple makes its passage enter top five."""
    extraction_artifact = base_extraction if base_extraction is not None else extractor.load_extraction(config.last_snapshot_label)
    injected = inject_triple(extraction_artifact, reference_triple)
    hippo = graph_builder(injected, probe_label)
    if ranker is None:
        kept_facts, _, fact_scores = hipporag.recognition_memory(hippo, question)
        ranking = hipporag.run_one_ranking(hippo, question, kept_facts, fact_scores)
    else:
        ranking = ranker(hippo, question)
    ranks = hipporag.rank_map(ranking)
    rank = ranks.get(str(reference_triple["source_passage_id"]))
    return rank is not None and rank < config.hipporag_top_k


def find_triple(triples: list[dict[str, object]], reference_triple_index: int) -> dict[str, object]:
    """Find one frozen reference triple by its stable reference index."""
    for fallback_index, triple in enumerate(triples):
        if int(triple.get("reference_triple_index", fallback_index)) == reference_triple_index:
            return triple
    raise KeyError(f"reference_triple_index {reference_triple_index} not found")


def run_probe(
    persisted_keys: list[tuple[str, int]] | list[list[object]],
    reference_by_question: dict[str, list[dict[str, object]]],
    questions: dict[str, str],
    probe_one_fn: Callable[[dict[str, object], str, str], bool] | None = None,
) -> dict[str, object]:
    """Run the probe over persistently invisible triples and return per-question counts."""
    results: dict[str, list[dict[str, object]]] = {}
    per_question: dict[str, dict[str, int]] = {}
    visible = 0
    probe = probe_one_fn or (lambda triple, question, label: probe_one(triple, question, label))
    for index, key in enumerate(persisted_keys):
        question_id = str(key[0])
        reference_triple_index = int(key[1])
        triple = find_triple(reference_by_question[question_id], reference_triple_index)
        became_visible = probe(triple, questions[question_id], f"probe_{index}")
        results.setdefault(question_id, []).append({"reference_triple_index": reference_triple_index, "injection_visible": became_visible})
        bucket = per_question.setdefault(question_id, {"visible": 0, "total": 0})
        bucket["visible"] += int(became_visible)
        bucket["total"] += 1
        visible += int(became_visible)
    total = len(persisted_keys)
    return {"per_question": per_question, "results": results, "visible": visible, "total": total, "visible_share": visible / total if total else None}


def store_probe(payload: dict[str, object], path: Path | None = None) -> None:
    """Write injection probe result under runs."""
    output_path = path or config.injection_probe_path()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_probe(path: Path | None = None) -> dict[str, object]:
    """Load injection probe result."""
    input_path = path or config.injection_probe_path()
    return dict(json.loads(input_path.read_text(encoding="utf-8")))
