# Wires the fixed closed loop. See docs/main.md sections 3.2, 3.5, 3.7, 3.12, and 3.13.
from __future__ import annotations

import json
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Any, TypedDict

import config
from agents import coverage_critic, ontologist_validator, refiner
from data.corpus import load_corpus
from data.population import load_judged_population
from data.twowiki import load_records as load_twowiki_records
from evaluation.exact_match import score_answer
from extraction import extractor
from filters.sufficiency import judge_sufficiency, load_verdicts, store_verdicts
from generation.reader import read_answer
from langgraph.graph import StateGraph
from retrieval import hipporag as hipporag_substrate
from schema.linkml_schema import apply_edit, load_schema, serialize_schema, validate_schema


def stable_json_hash(payload: object) -> str:
    """Return a stable hash for cache metadata."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


@lru_cache(maxsize=4)
def question_texts_by_id(split_path: str) -> dict[str, str]:
    """Load question text once for repeated Refiner bundle construction."""
    return {record.id: record.question for record in load_twowiki_records(split_path)}


def file_sha256(path: str | Path) -> str | None:
    """Return a file hash when the file exists."""
    file_path = Path(path)
    if not file_path.exists():
        return None
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


class LoopState(TypedDict, total=False):
    """State for one fixed loop run. Only schema_path and iteration_index persist across phases."""

    iteration_index: int
    iteration_label: str
    schema_path: str
    question_ids: list[str]
    hippo: Any
    retrieval_records: dict[str, dict[str, object]]
    passages_by_question: dict[str, list[str]]
    passage_ids_by_question: dict[str, list[str]]
    reader_answers: dict[str, str]
    binary_verdicts: dict[str, bool]
    failed_question_ids: list[str]
    sufficiency_verdicts: dict[str, dict[str, object]]
    eligible_question_ids: list[str]
    forwarded_clusters: list[dict[str, object]]
    proposals: list[dict[str, object]]
    proposal_decisions: list[dict[str, object]]
    applied_edits: list[dict[str, object]]
    rejected_edits: list[dict[str, object]]


def format_seconds(seconds: float) -> str:
    """Format a duration compactly for notebook progress logs."""
    rounded = int(round(seconds))
    hours, remainder = divmod(rounded, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds_part}s"
    if minutes:
        return f"{minutes}m {seconds_part}s"
    return f"{seconds_part}s"


def progress_line(label: str, stage: str, completed: int, total: int, started_at: float) -> str:
    """Return one progress line with throughput and estimated time left."""
    elapsed = time.monotonic() - started_at
    seconds_per_item = elapsed / completed if completed else 0.0
    remaining = max(total - completed, 0) * seconds_per_item
    return (
        f"[{label}] {stage}: completed={completed}/{total} "
        f"elapsed={format_seconds(elapsed)} "
        f"seconds_per_item={seconds_per_item:.2f} "
        f"estimated_left={format_seconds(remaining)}"
    )


def iteration_label(iteration_index: int) -> str:
    """Return the fixed label for one loop phase."""
    return "round_0" if iteration_index == 0 else f"iter_{iteration_index}"


def top_five_passage_ids(run1_rank: dict[str, int], top_k: int | None = None) -> list[str]:
    """Return run 1 top passage ids in rank order."""
    cutoff = config.hipporag_top_k if top_k is None else top_k
    return [passage_id for passage_id, rank in sorted(run1_rank.items(), key=lambda item: item[1]) if int(rank) < cutoff]


def clear_iteration_fields(state: LoopState, iteration_index: int, schema_path: str) -> LoopState:
    """Start one iteration with only schema path, iteration index, and fixed population."""
    return {
        "iteration_index": iteration_index,
        "iteration_label": iteration_label(iteration_index),
        "schema_path": schema_path,
        "question_ids": list(state.get("question_ids", [])),
    }


def load_and_extract_node(state: LoopState) -> LoopState:
    """Extract the corpus under the current schema and freeze the iteration artifact."""
    view = load_schema(state["schema_path"])
    label = state["iteration_label"]
    log_every = max(1, config.extractor_log_every)

    def log_extraction_progress(event: dict[str, object]) -> None:
        event_name = event.get("event")
        if event_name == "start":
            print(
                f"[{label}] extraction_start: "
                f"schema={state['schema_path']} "
                f"model={config.extractor_model_id} "
                f"passages_done={event.get('passages_done')}/{event.get('total_passages')} "
                f"pending={event.get('pending_passages')} "
                f"batches={event.get('num_batches')} "
                f"workers={event.get('max_workers')}",
                flush=True,
            )
        elif event_name == "retry":
            print(
                f"[{label}] extraction_retry: "
                f"label={event.get('label')} "
                f"attempt={event.get('attempt')}/{event.get('max_attempts')} "
                f"sleep={event.get('sleep_seconds')}s "
                f"error={' '.join(str(event.get('error')).split())[:240]}",
                flush=True,
            )
        elif event_name == "final_error":
            print(
                f"[{label}] extraction_final_error: "
                f"label={event.get('label')} "
                f"attempt={event.get('attempt')}/{event.get('max_attempts')} "
                f"error_type={event.get('error_type')} "
                f"error={' '.join(str(event.get('error')).split())[:240]}",
                flush=True,
            )
        elif event_name == "batch_error":
            print(
                f"[{label}] extraction_batch_error: "
                f"batch={event.get('batch_index')}/{event.get('num_batches')} "
                f"passages_done={event.get('passages_done')}/{event.get('total_passages')} "
                f"error_type={event.get('error_type')} "
                f"artifact={config.extractor_errors_path(label).relative_to(config.root)}",
                flush=True,
            )
        elif event_name == "batch_done":
            completed_batches = int(event.get("completed_batches", event.get("batch_index", 0)) or 0)
            total_batches = int(event.get("num_batches", 0) or 0)
            if completed_batches == 1 or completed_batches % log_every == 0 or completed_batches == total_batches:
                elapsed = float(event.get("elapsed_seconds", 0.0) or 0.0)
                seconds_per_batch = elapsed / completed_batches if completed_batches else 0.0
                remaining = max(total_batches - completed_batches, 0) * seconds_per_batch
                print(
                    f"[{label}] extraction_progress: "
                    f"batches={completed_batches}/{total_batches} "
                    f"passages={event.get('passages_done')}/{event.get('total_passages')} "
                    f"elapsed={format_seconds(elapsed)} "
                    f"estimated_left={format_seconds(remaining)}",
                    flush=True,
                )

    triples = extractor.extract_corpus(view, label, progress_callback=log_extraction_progress)
    extractor.freeze_extraction(triples, view, state["iteration_label"])
    print(
        f"[{label}] extraction_done: "
        f"passages={len(triples)} "
        f"triples={sum(len(rows) for rows in triples.values())} "
        f"artifact={config.extractor_triples_path(label).relative_to(config.root)}",
        flush=True,
    )
    update_previous_instantiation_counts(state["iteration_index"], triples)
    return state


def build_index_node(state: LoopState) -> LoopState:
    """Build a fresh HippoRAG graph for this iteration."""
    label = state["iteration_label"]
    print(
        f"[{label}] hipporag_graph_start: "
        f"graph_dir={config.hipporag_graph_dir(label).relative_to(config.root)} "
        f"llm={config.hipporag_llm_model_id} "
        f"embedding={config.hipporag_embedding_model_id}",
        flush=True,
    )
    started_at = time.monotonic()
    state["hippo"] = hipporag_substrate.build_graph(state["iteration_label"])
    print(
        f"[{label}] hipporag_graph_done: "
        f"seconds={round(time.monotonic() - started_at, 2)} "
        f"graph_dir={config.hipporag_graph_dir(label).relative_to(config.root)}",
        flush=True,
    )
    return state


def retrieve_read_score_node(state: LoopState) -> LoopState:
    """Retrieve, read, and score each fixed-population question."""
    records = load_twowiki_records(config.active_split_path)
    records_by_id = {record.id: record for record in records}
    pool, _ = load_corpus()
    label = state["iteration_label"]
    checkpoint = load_retrieval_reader_checkpoint(label)
    retrieval_records: dict[str, dict[str, object]] = {
        str(key): dict(value)
        for key, value in dict(checkpoint.get("retrieval_records", {})).items()
    }
    passage_ids_by_question: dict[str, list[str]] = {
        str(key): [str(item) for item in value]
        for key, value in dict(checkpoint.get("passage_ids_by_question", {})).items()
    }
    reader_answers: dict[str, str] = {
        str(key): str(value)
        for key, value in dict(checkpoint.get("reader_answers", {})).items()
    }
    binary_verdicts: dict[str, bool] = {
        str(key): bool(value)
        for key, value in dict(checkpoint.get("binary_verdicts", {})).items()
    }
    passages_by_question: dict[str, list[str]] = {
        question_id: [pool[passage_id] for passage_id in passage_ids]
        for question_id, passage_ids in passage_ids_by_question.items()
    }
    question_ids = list(state["question_ids"])
    started_at = time.monotonic()
    log_every = max(1, config.retrieval_log_every)
    checkpoint_every = max(1, config.retrieval_checkpoint_every)
    zero_triple_count = sum(1 for retrieval in retrieval_records.values() if retrieval.get("zero_triple_stratum"))
    print(
        f"[{label}] retrieval_reader_start: "
        f"questions={len(question_ids)} "
        f"cached={len(binary_verdicts)} "
        f"top_k={config.hipporag_top_k} "
        f"reader={config.reader_model_id}",
        flush=True,
    )
    for completed, question_id in enumerate(question_ids, start=1):
        if question_id in retrieval_records and question_id in binary_verdicts:
            if completed == 1 or completed % log_every == 0 or completed == len(question_ids):
                print(
                    f"[{label}] retrieval_reader_progress: "
                    f"completed={completed}/{len(question_ids)} "
                    f"cached={len(binary_verdicts)} "
                    f"exact_match={sum(1 for value in binary_verdicts.values() if value)} "
                    f"zero_triple={zero_triple_count} "
                    f"elapsed={format_seconds(time.monotonic() - started_at)}",
                    flush=True,
                )
            continue
        record = records_by_id[question_id]
        try:
            retrieval = hipporag_substrate.retrieval_record(state["hippo"], state["iteration_label"], question_id, record.question)
            passage_ids = top_five_passage_ids(retrieval["run1_rank"])  # type: ignore[arg-type]
            passages = [pool[passage_id] for passage_id in passage_ids]
            answer = read_answer(record.question, passages)
            score = score_answer(answer, record.answer)
        except Exception as error:
            error_record = {
                "question_id": question_id,
                "question_index": completed,
                "question": record.question,
                "error_type": type(error).__name__,
                "error": " ".join(str(error).split()),
                "reader_model_id": config.reader_model_id,
            }
            store_retrieval_reader_checkpoint(label, retrieval_records, passage_ids_by_question, reader_answers, binary_verdicts)
            store_retrieval_reader_error(label, error_record)
            print(
                f"[{label}] retrieval_reader_error: "
                f"question={completed}/{len(question_ids)} "
                f"question_id={question_id} "
                f"error_type={type(error).__name__} "
                f"checkpoint={config.retrieval_reader_checkpoint_path(label).relative_to(config.root)} "
                f"errors={config.retrieval_reader_errors_path(label).relative_to(config.root)}",
                flush=True,
            )
            raise
        retrieval_records[question_id] = retrieval
        passage_ids_by_question[question_id] = passage_ids
        passages_by_question[question_id] = passages
        reader_answers[question_id] = answer
        binary_verdicts[question_id] = bool(score["exact_match"])
        zero_triple_count += int(bool(retrieval.get("zero_triple_stratum")))
        if completed % checkpoint_every == 0:
            store_retrieval_reader_checkpoint(label, retrieval_records, passage_ids_by_question, reader_answers, binary_verdicts)
        if completed == 1 or completed % log_every == 0 or completed == len(question_ids):
            store_retrieval_reader_checkpoint(label, retrieval_records, passage_ids_by_question, reader_answers, binary_verdicts)
            print(
                f"[{label}] retrieval_reader_progress: "
                f"completed={completed}/{len(question_ids)} "
                f"exact_match={sum(1 for value in binary_verdicts.values() if value)} "
                f"zero_triple={zero_triple_count} "
                f"elapsed={format_seconds(time.monotonic() - started_at)} "
                f"estimated_left={format_seconds(max(len(question_ids) - completed, 0) * ((time.monotonic() - started_at) / completed if completed else 0.0))}",
                flush=True,
            )
    store_retrieval_reader_checkpoint(label, retrieval_records, passage_ids_by_question, reader_answers, binary_verdicts)
    hipporag_substrate.store_records(retrieval_records, state["iteration_label"])
    store_reader_verdicts(reader_answers, binary_verdicts, state["iteration_label"])
    print(
        f"[{label}] retrieval_reader_done: "
        f"questions={len(retrieval_records)} "
        f"exact_match={sum(1 for value in binary_verdicts.values() if value)} "
        f"zero_triple={zero_triple_count} "
        f"retrieval_artifact={config.hipporag_records_path(label).relative_to(config.root)} "
        f"reader_artifact={config.reader_verdicts_path(label).relative_to(config.root)}",
        flush=True,
    )
    state["retrieval_records"] = retrieval_records
    state["passages_by_question"] = passages_by_question
    state["passage_ids_by_question"] = passage_ids_by_question
    state["reader_answers"] = reader_answers
    state["binary_verdicts"] = binary_verdicts
    return state


def store_reader_verdicts(reader_answers: dict[str, str], binary_verdicts: dict[str, bool], iteration_label: str) -> None:
    """Store reader answers and exact-match verdicts for post-hoc QA accuracy plots."""
    config.measurement_runs_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        question_id: {
            "question_id": question_id,
            "reader_answer": reader_answers[question_id],
            "exact_match": bool(binary_verdicts[question_id]),
        }
        for question_id in sorted(binary_verdicts)
    }
    config.reader_verdicts_path(iteration_label).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_reader_verdicts(iteration_label: str) -> dict[str, dict[str, object]]:
    """Load stored reader answer verdicts for one snapshot."""
    return {str(key): dict(value) for key, value in json.loads(config.reader_verdicts_path(iteration_label).read_text(encoding="utf-8")).items()}


def store_retrieval_reader_checkpoint(
    iteration_label: str,
    retrieval_records: dict[str, dict[str, object]],
    passage_ids_by_question: dict[str, list[str]],
    reader_answers: dict[str, str],
    binary_verdicts: dict[str, bool],
) -> None:
    """Persist resumable retrieval and reader progress."""
    config.hipporag_runs_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "iteration_label": iteration_label,
        "retrieval_records": retrieval_records,
        "passage_ids_by_question": passage_ids_by_question,
        "reader_answers": reader_answers,
        "binary_verdicts": binary_verdicts,
        "reader_model_id": config.reader_model_id,
        "reader_temperature": config.reader_temperature,
        "top_k": config.hipporag_top_k,
    }
    config.retrieval_reader_checkpoint_path(iteration_label).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_retrieval_reader_checkpoint(iteration_label: str) -> dict[str, object]:
    """Load resumable retrieval and reader progress when compatible."""
    path = config.retrieval_reader_checkpoint_path(iteration_label)
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("reader_model_id") != config.reader_model_id or payload.get("top_k") != config.hipporag_top_k:
        return {}
    return dict(payload)


def store_retrieval_reader_error(iteration_label: str, error_record: dict[str, object]) -> None:
    """Persist retrieval/reader errors before raising."""
    path = config.retrieval_reader_errors_path(iteration_label)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {"iteration_label": iteration_label, "errors": []}
    payload.setdefault("errors", []).append(error_record)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def gather_failures_node(state: LoopState) -> LoopState:
    """Collect failed questions from the binary exact-match verdicts."""
    state["failed_question_ids"] = [question_id for question_id, correct in state["binary_verdicts"].items() if not correct]
    return state


def judge_sufficiency_node(state: LoopState) -> LoopState:
    """Run the gold-free sufficiency filter over failed questions."""
    records = load_twowiki_records(config.active_split_path)
    records_by_id = {record.id: record for record in records}
    if config.sufficiency_verdicts_path(state["iteration_label"]).exists():
        verdicts = load_verdicts(state["iteration_label"])
    else:
        verdicts: dict[str, dict[str, object]] = {}
    for question_id in state.get("failed_question_ids", []):
        if question_id in verdicts:
            continue
        record = records_by_id[question_id]
        verdict = judge_sufficiency(
            question_id,
            record.question,
            state["passages_by_question"][question_id],
            state["passage_ids_by_question"][question_id],
        )
        verdicts[question_id] = verdict
        store_verdicts(verdicts, state["iteration_label"])
    eligible = [question_id for question_id in state.get("failed_question_ids", []) if verdicts.get(question_id, {}).get("routing_label") == "eligible_for_refinement"]
    store_verdicts(verdicts, state["iteration_label"])
    state["sufficiency_verdicts"] = verdicts
    state["eligible_question_ids"] = eligible
    return state


def run_critic_node(state: LoopState) -> LoopState:
    """Assign neutral failure signals for eligible failures and gate clusters by support."""
    records = load_twowiki_records(config.active_split_path)
    records_by_id = {record.id: record for record in records}
    if config.coverage_critic_signals_path(state["iteration_label"]).exists():
        cached_signals = coverage_critic.load_signals(state["iteration_label"])
        signals_by_question = cached_signals if critic_signals_cache_valid(cached_signals) else {}
    else:
        signals_by_question: dict[str, list[dict[str, object]]] = {}
    cached_errors = coverage_critic.load_errors(state["iteration_label"])
    errors_by_question = cached_errors if critic_errors_cache_valid(cached_errors) else {}
    pending_question_ids = [
        question_id
        for question_id in state.get("eligible_question_ids", [])
        if question_id not in signals_by_question and question_id not in errors_by_question
    ]
    total_pending = len(pending_question_ids)
    critic_started_at = time.monotonic()
    log_every = max(1, config.coverage_critic_log_every)

    def name_one(question_id: str) -> tuple[str, list[dict[str, object]], dict[str, object] | None]:
        record = records_by_id[question_id]
        try:
            signals = coverage_critic.name_gaps(
                question_id,
                record.question,
                state["retrieval_records"][question_id].get("kept_triples", []),  # type: ignore[arg-type]
                state["passages_by_question"][question_id],
            )
            return question_id, signals, None
        except Exception as error:
            return (
                question_id,
                [],
                {
                    "question_id": question_id,
                    "question": record.question,
                    "error_type": type(error).__name__,
                    "error": " ".join(str(error).split()),
                    "model_id": config.coverage_critic_model_id,
                    "prompt_sha256": coverage_critic.coverage_critic_prompt_sha256(),
                },
            )

    if pending_question_ids:
        max_workers = max(1, config.coverage_critic_max_workers)
        if max_workers == 1:
            for completed, question_id in enumerate(pending_question_ids, start=1):
                result_id, signals, error = name_one(question_id)
                if error is None:
                    signals_by_question[result_id] = signals
                    coverage_critic.store_signals(signals_by_question, state["iteration_label"])
                else:
                    errors_by_question[result_id] = error
                    coverage_critic.store_errors(errors_by_question, state["iteration_label"])
                if completed == 1 or completed % log_every == 0 or completed == total_pending:
                    print(progress_line(state["iteration_label"], "coverage_critic_progress", completed, total_pending, critic_started_at), flush=True)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(name_one, question_id): question_id for question_id in pending_question_ids}
                for completed, future in enumerate(as_completed(futures), start=1):
                    result_id, signals, error = future.result()
                    if error is None:
                        signals_by_question[result_id] = signals
                        coverage_critic.store_signals(signals_by_question, state["iteration_label"])
                    else:
                        errors_by_question[result_id] = error
                        coverage_critic.store_errors(errors_by_question, state["iteration_label"])
                    if completed == 1 or completed % log_every == 0 or completed == total_pending:
                        print(progress_line(state["iteration_label"], "coverage_critic_progress", completed, total_pending, critic_started_at), flush=True)
    all_signals = [signal for question_id in sorted(signals_by_question) for signal in signals_by_question[question_id]]
    clusters = coverage_critic.cluster_and_gate(all_signals, config.critic_support_threshold)
    coverage_critic.store_signals(signals_by_question, state["iteration_label"])
    coverage_critic.store_clusters(clusters, state["iteration_label"])
    state["forwarded_clusters"] = clusters
    return state


def critic_signals_cache_valid(signals_by_question: dict[str, list[dict[str, object]]]) -> bool:
    """Return whether cached Critic signals match the neutral active contract."""
    active_prompt = coverage_critic.coverage_critic_prompt_sha256()
    required = {"failure_shape", "answer_focus", "hop_pattern", "cluster_label", "question_id", "model_id", "prompt_sha256"}
    forbidden = {"gap_kind", "subject_type", "relation", "object_type", "entity_class", "evidence", "cause", "possible_cause", "domain", "range", "slot", "rationale", "reason"}
    for signals in signals_by_question.values():
        for signal in signals:
            if not required.issubset(signal):
                return False
            if forbidden.intersection(signal):
                return False
            if signal.get("model_id") != config.coverage_critic_model_id or signal.get("prompt_sha256") != active_prompt:
                return False
    return True


def critic_errors_cache_valid(errors_by_question: dict[str, dict[str, object]]) -> bool:
    """Return whether cached Critic errors match the active model and prompt."""
    active_prompt = coverage_critic.coverage_critic_prompt_sha256()
    return all(
        error.get("model_id") == config.coverage_critic_model_id
        and error.get("prompt_sha256") == active_prompt
        for error in errors_by_question.values()
    )


def build_refiner_bundles(state: LoopState, question_ids: list[str]) -> dict[str, dict[str, object]]:
    """Build the Refiner's visible per-question bundle."""
    questions_by_id = question_texts_by_id(str(config.active_split_path))
    return {
        question_id: {
            "question": questions_by_id[question_id],
            "kept_triples": state["retrieval_records"][question_id].get("kept_triples", []),
            "passages": state["passages_by_question"][question_id],
        }
        for question_id in question_ids
    }


def refine_node(state: LoopState) -> LoopState:
    """Propose edits for each forwarded cluster."""
    clusters = list(state.get("forwarded_clusters", []))
    prework_started_at = time.monotonic()
    refiner_metadata = refiner_cache_metadata(state, clusters)
    if config.refiner_proposals_path(state["iteration_label"]).exists():
        cached_proposals = list(json.loads(config.refiner_proposals_path(state["iteration_label"]).read_text(encoding="utf-8")))
        if refiner_cache_metadata_valid(state["iteration_label"], refiner_metadata) and refiner_proposals_cache_valid(cached_proposals):
            state["proposals"] = cached_proposals
            return state
    view = load_schema(state["schema_path"])
    config.refiner_runs_dir.mkdir(parents=True, exist_ok=True)
    if config.refiner_cluster_outputs_path(state["iteration_label"]).exists() and refiner_cache_metadata_valid(state["iteration_label"], refiner_metadata):
        cluster_outputs: dict[str, list[dict[str, object]]] = {
            str(key): list(value)
            for key, value in json.loads(config.refiner_cluster_outputs_path(state["iteration_label"]).read_text(encoding="utf-8")).items()
        }
        if not all(refiner_proposals_cache_valid(value) for value in cluster_outputs.values()):
            cluster_outputs = {}
    else:
        cluster_outputs = {}
    if config.refiner_errors_path(state["iteration_label"]).exists():
        cluster_errors: dict[str, dict[str, object]] = {
            str(key): dict(value)
            for key, value in json.loads(config.refiner_errors_path(state["iteration_label"]).read_text(encoding="utf-8")).items()
        }
    else:
        cluster_errors = {}
    if config.refiner_raw_responses_path(state["iteration_label"]).exists() and refiner_cache_metadata_valid(state["iteration_label"], refiner_metadata):
        raw_responses: dict[str, str] = {
            str(key): str(value)
            for key, value in json.loads(config.refiner_raw_responses_path(state["iteration_label"]).read_text(encoding="utf-8")).items()
        }
    else:
        raw_responses = {}
    if config.refiner_invalid_proposals_path(state["iteration_label"]).exists() and refiner_cache_metadata_valid(state["iteration_label"], refiner_metadata):
        invalid_proposals: dict[str, list[dict[str, object]]] = {
            str(key): list(value)
            for key, value in json.loads(config.refiner_invalid_proposals_path(state["iteration_label"]).read_text(encoding="utf-8")).items()
        }
    else:
        invalid_proposals = {}

    def store_refiner_checkpoints() -> None:
        config.refiner_cluster_outputs_path(state["iteration_label"]).write_text(json.dumps(cluster_outputs, indent=2), encoding="utf-8")
        config.refiner_errors_path(state["iteration_label"]).write_text(json.dumps(cluster_errors, indent=2), encoding="utf-8")
        config.refiner_raw_responses_path(state["iteration_label"]).write_text(json.dumps(raw_responses, indent=2), encoding="utf-8")
        config.refiner_invalid_proposals_path(state["iteration_label"]).write_text(json.dumps(invalid_proposals, indent=2), encoding="utf-8")
        config.refiner_cluster_metadata_path(state["iteration_label"]).write_text(json.dumps(refiner_metadata, indent=2), encoding="utf-8")

    def refine_one(index: int, cluster: dict[str, object]) -> tuple[int, list[dict[str, object]], dict[str, object] | None]:
        question_ids = [str(question_id) for question_id in cluster.get("question_ids", [])][: max(1, config.refiner_max_cluster_examples)]
        bundles = build_refiner_bundles(state, question_ids)
        print(
            f"[{state['iteration_label']}] refiner_cluster_start: "
            f"cluster={index} "
            f"support={cluster.get('support', len(cluster.get('question_ids', [])))} "
            f"bundles={len(question_ids)} "
            f"model={config.refiner_model_id} "
            f"timeout={config.refiner_request_timeout_seconds}s "
            f"retries={config.refiner_retry_attempts}",
            flush=True,
        )
        try:
            proposals, raw_response, invalid = refiner.propose_edits_with_audit(cluster, bundles, view)
            raw_responses[str(index)] = raw_response
            invalid_proposals[str(index)] = invalid
            return index, proposals, None
        except Exception as error:
            raw_response = getattr(error, "raw_response", None)
            if raw_response is not None:
                raw_responses[str(index)] = str(raw_response)
            return (
                index,
                [],
                {
                    "cluster_index": index,
                    "failure_shape": cluster.get("failure_shape"),
                    "answer_focus": cluster.get("answer_focus"),
                    "hop_pattern": cluster.get("hop_pattern"),
                    "cluster_label": cluster.get("cluster_label"),
                    "support": cluster.get("support", len(cluster.get("question_ids", []))),
                    "error_type": type(error).__name__,
                    "error": " ".join(str(error).split()),
                    "model_id": config.refiner_model_id,
                },
            )

    pending_clusters = [
        (index, cluster)
        for index, cluster in enumerate(clusters)
        if str(index) not in cluster_outputs and str(index) not in cluster_errors
    ]
    print(
        f"[{state['iteration_label']}] refiner_prework_done: "
        f"clusters={len(clusters)} "
        f"cached={len(cluster_outputs)} "
        f"errors={len(cluster_errors)} "
        f"pending={len(pending_clusters)} "
        f"seconds={round(time.monotonic() - prework_started_at, 2)}",
        flush=True,
    )
    if pending_clusters:
        max_workers = max(1, config.refiner_max_workers)
        total_clusters = len(pending_clusters)
        refiner_started_at = time.monotonic()
        log_every = max(1, config.refiner_log_every)
        if max_workers == 1:
            for completed, (index, cluster) in enumerate(pending_clusters, start=1):
                result_index, proposals, error = refine_one(index, cluster)
                if error is None:
                    cluster_outputs[str(result_index)] = proposals
                else:
                    cluster_errors[str(result_index)] = error
                store_refiner_checkpoints()
                if completed == 1 or completed % log_every == 0 or completed == total_clusters:
                    print(progress_line(state["iteration_label"], "refiner_progress", completed, total_clusters, refiner_started_at), flush=True)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(refine_one, index, cluster): index for index, cluster in pending_clusters}
                for completed, future in enumerate(as_completed(futures), start=1):
                    result_index, proposals, error = future.result()
                    if error is None:
                        cluster_outputs[str(result_index)] = proposals
                    else:
                        cluster_errors[str(result_index)] = error
                    store_refiner_checkpoints()
                    if completed == 1 or completed % log_every == 0 or completed == total_clusters:
                        print(progress_line(state["iteration_label"], "refiner_progress", completed, total_clusters, refiner_started_at), flush=True)
    proposals = [
        proposal
        for index in sorted(cluster_outputs, key=lambda value: int(value))
        for proposal in cluster_outputs[index]
    ]
    state["proposals"] = proposals
    config.refiner_proposals_path(state["iteration_label"]).write_text(json.dumps(proposals, indent=2), encoding="utf-8")
    config.refiner_cluster_metadata_path(state["iteration_label"]).write_text(json.dumps(refiner_metadata, indent=2), encoding="utf-8")
    return state


def refiner_proposals_cache_valid(proposals: list[dict[str, object]]) -> bool:
    """Return whether cached Refiner proposals match the active model and prompt."""
    active_prompt = refiner.refiner_prompt_sha256()
    return all(
        proposal.get("model_id") == config.refiner_model_id
        and proposal.get("prompt_sha256") == active_prompt
        and "cluster_failure_shape" in proposal
        for proposal in proposals
    )


def refiner_cache_metadata(state: LoopState, clusters: list[dict[str, object]]) -> dict[str, object]:
    """Return metadata that identifies the active Refiner inputs."""
    cluster_identity = []
    representative_bundles = []
    for index, cluster in enumerate(clusters):
        question_ids = list(cluster.get("question_ids", []))
        representative_ids = [str(question_id) for question_id in question_ids][: max(1, config.refiner_max_cluster_examples)]
        cluster_identity.append(
            {
                "index": index,
                "failure_shape": cluster.get("failure_shape"),
                "answer_focus": cluster.get("answer_focus"),
                "hop_pattern": cluster.get("hop_pattern"),
                "cluster_label": cluster.get("cluster_label"),
                "support": cluster.get("support"),
                "question_ids": question_ids,
                "representative_question_ids": representative_ids,
            }
        )
        representative_bundles.append(
            {
                "index": index,
                "bundles": build_refiner_bundles(state, representative_ids),
            }
        )
    return {
        "schema_sha256": file_sha256(state["schema_path"]),
        "cluster_fingerprint": stable_json_hash(cluster_identity),
        "representative_bundle_fingerprint": stable_json_hash(representative_bundles),
        "refiner_model_id": config.refiner_model_id,
        "refiner_prompt_sha256": refiner.refiner_prompt_sha256(),
        "refiner_max_cluster_examples": config.refiner_max_cluster_examples,
    }


def refiner_cache_metadata_valid(iteration_label: str, expected: dict[str, object]) -> bool:
    """Return whether stored Refiner metadata matches the current inputs."""
    path = config.refiner_cluster_metadata_path(iteration_label)
    if not path.exists():
        return False
    return json.loads(path.read_text(encoding="utf-8")) == expected


def validate_node(state: LoopState) -> LoopState:
    """Validate proposals without mutating the live schema."""
    if iteration_schema_write_complete(state):
        if config.validator_decisions_path(state["iteration_label"]).exists():
            state["proposal_decisions"] = list(json.loads(config.validator_decisions_path(state["iteration_label"]).read_text(encoding="utf-8")))
        else:
            state["proposal_decisions"] = []
        print(f"[{state['iteration_label']}] validator_skipped: next schema already exists", flush=True)
        return state
    metadata = validator_cache_metadata(state)
    if config.validator_decisions_path(state["iteration_label"]).exists():
        cached_decisions = list(json.loads(config.validator_decisions_path(state["iteration_label"]).read_text(encoding="utf-8")))
        if len(cached_decisions) == len(state.get("proposals", [])) and validator_cache_metadata_valid(state["iteration_label"], metadata):
            state["proposal_decisions"] = cached_decisions
            return state
    view = load_schema(state["schema_path"])
    proposals = list(state.get("proposals", []))
    checkpoint_valid = validator_cache_metadata_valid(state["iteration_label"], metadata)
    if checkpoint_valid and config.validator_checkpoint_path(state["iteration_label"]).exists():
        checkpoint_decisions = {
            str(key): dict(value)
            for key, value in json.loads(config.validator_checkpoint_path(state["iteration_label"]).read_text(encoding="utf-8")).items()
        }
    else:
        checkpoint_decisions = {}
    decisions: list[dict[str, object] | None] = [None for _ in proposals]
    validator_started_at = time.monotonic()
    log_every = max(1, config.validator_log_every)
    for completed, proposal_index in enumerate(sorted(range(len(proposals)), key=lambda index: apply_order(proposals[index])), start=1):
        proposal = proposals[proposal_index]
        checkpoint_key = str(proposal_index)
        if checkpoint_key in checkpoint_decisions:
            decision = checkpoint_decisions[checkpoint_key]
            decisions[proposal_index] = decision
            if decision.get("accepted"):
                apply_edit(view, proposal)
            continue
        duplicate_detail = deterministic_duplicate_detail(proposal, view)
        print(
            f"[{state['iteration_label']}] validator_proposal_start: "
            f"proposal={completed}/{len(proposals)} "
            f"edit_kind={proposal.get('edit_kind')} "
            f"model={config.validator_model_id}",
            flush=True,
        )
        if duplicate_detail is not None:
            decision = {
                "edit_kind": proposal.get("edit_kind"),
                "accepted": False,
                "reason": "near_duplicate",
                "detail": duplicate_detail,
                "prompt_sha256": None,
            }
        else:
            decision = ontologist_validator.validate_proposal(proposal, view)
            if decision.get("accepted"):
                apply_edit(view, proposal)
        decisions[proposal_index] = decision
        config.refiner_runs_dir.mkdir(parents=True, exist_ok=True)
        config.validator_checkpoint_path(state["iteration_label"]).write_text(
            json.dumps({str(index): value for index, value in enumerate(decisions) if value is not None}, indent=2),
            encoding="utf-8",
        )
        config.validator_decisions_metadata_path(state["iteration_label"]).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if completed == 1 or completed % log_every == 0 or completed == len(proposals):
            print(progress_line(state["iteration_label"], "validator_progress", completed, len(proposals), validator_started_at), flush=True)
    state["proposal_decisions"] = [decision if decision is not None else {"accepted": False, "reason": "not_validated"} for decision in decisions]
    config.refiner_runs_dir.mkdir(parents=True, exist_ok=True)
    config.validator_decisions_path(state["iteration_label"]).write_text(json.dumps(state["proposal_decisions"], indent=2), encoding="utf-8")
    config.validator_decisions_metadata_path(state["iteration_label"]).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return state


def iteration_schema_write_complete(state: LoopState) -> bool:
    """Return whether this iteration already wrote its next schema and decisions."""
    if state["iteration_index"] >= config.loop_refinement_iterations:
        return False
    return config.refiner_schema_path(state["iteration_index"] + 1).exists() and config.proposal_decisions_path(state["iteration_label"]).exists()


def deterministic_duplicate_detail(proposal: dict[str, object], view: Any) -> str | None:
    """Return a duplicate reason for names already present in the evolving schema."""
    kind = str(proposal.get("edit_kind"))
    if kind == "add_entity_class":
        class_name = str(proposal.get("entity_class"))
        if class_name in view.all_classes():
            return f"class {class_name} already exists"
    if kind == "add_relation_type":
        relation_name = str(proposal.get("relation"))
        if relation_name in view.all_slots():
            return f"relation {relation_name} already exists"
    return None


def validator_cache_metadata(state: LoopState) -> dict[str, object]:
    """Return metadata that identifies the active Validator inputs."""
    return {
        "schema_sha256": file_sha256(state["schema_path"]),
        "proposal_fingerprint": stable_json_hash(state.get("proposals", [])),
        "validator_model_id": config.validator_model_id,
        "validator_prompt_sha256": ontologist_validator.validator_prompt_sha256(),
        "validator_contract_version": "batch_dedup_v1",
    }


def validator_cache_metadata_valid(iteration_label: str, expected: dict[str, object]) -> bool:
    """Return whether stored Validator metadata matches the current inputs."""
    path = config.validator_decisions_metadata_path(iteration_label)
    if not path.exists():
        return False
    return json.loads(path.read_text(encoding="utf-8")) == expected


def apply_order(proposal: dict[str, object]) -> tuple[int, str]:
    """Return deterministic apply order for accepted proposals."""
    order = {"add_entity_class": 0, "add_relation_type": 1, "generalize_entity_class": 2, "generalize_relation_signature": 2, "merge_entity_classes": 2}
    return order.get(str(proposal.get("edit_kind")), 99), str(proposal.get("edit_kind"))


def apply_edits_to_next_schema(schema_path: str, proposals: list[dict[str, object]], decisions: list[dict[str, object]], next_schema_path: str) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Apply accepted proposals, drop rejected ones, validate once, and serialize next schema."""
    view = load_schema(schema_path)
    accepted = [proposals[index] for index, decision in enumerate(decisions) if decision.get("accepted")]
    rejected = [{"proposal": proposals[index], "reason": decision.get("reason"), "detail": decision.get("detail")} for index, decision in enumerate(decisions) if not decision.get("accepted")]
    applied_proposals = []
    for proposal in sorted(accepted, key=apply_order):
        try:
            apply_edit(view, proposal)
            applied_proposals.append(proposal)
        except ValueError as error:
            rejected.append({"proposal": proposal, "reason": "apply_failed", "detail": str(error)})
    serialize_schema(view, next_schema_path)
    validate_schema(next_schema_path)
    applied = [{"proposal": proposal, "reason": "accepted", "instantiation_count": None} for proposal in applied_proposals]
    return applied, rejected


def apply_edits_node(state: LoopState) -> LoopState:
    """Write the next schema from accepted proposals, unless this is the final snapshot."""
    if state["iteration_index"] >= config.loop_refinement_iterations:
        state["applied_edits"] = []
        state["rejected_edits"] = []
        return state
    next_schema_path = str(config.refiner_schema_path(state["iteration_index"] + 1))
    if iteration_schema_write_complete(state):
        payload = json.loads(config.proposal_decisions_path(state["iteration_label"]).read_text(encoding="utf-8"))
        state["applied_edits"] = list(payload.get("applied", []))
        state["rejected_edits"] = list(payload.get("rejected", []))
        state["schema_path"] = next_schema_path
        print(f"[{state['iteration_label']}] next_schema_loaded: {next_schema_path}", flush=True)
        return state
    applied, rejected = apply_edits_to_next_schema(state["schema_path"], state.get("proposals", []), state.get("proposal_decisions", []), next_schema_path)
    state["applied_edits"] = applied
    state["rejected_edits"] = rejected
    state["schema_path"] = next_schema_path
    return state


def store_proposal_decisions(iteration_label: str, applied: list[dict[str, object]], rejected: list[dict[str, object]]) -> None:
    """Write proposal decisions under runs."""
    config.refiner_runs_dir.mkdir(parents=True, exist_ok=True)
    payload = {"iteration_label": iteration_label, "applied": applied, "rejected": rejected}
    config.proposal_decisions_path(iteration_label).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_decisions_node(state: LoopState) -> LoopState:
    """Store accepted and rejected proposal decisions for this iteration."""
    store_proposal_decisions(state["iteration_label"], state.get("applied_edits", []), state.get("rejected_edits", []))
    return state


def count_instantiations_for_proposal(proposal: dict[str, object], triples_by_passage: dict[str, list[dict[str, str]]]) -> int | None:
    """Count relation-slot instantiations when available from the extraction artifact."""
    relation = proposal.get("relation")
    if not relation:
        return None
    return sum(1 for triples in triples_by_passage.values() for triple in triples if triple.get("relation") == relation)


def update_previous_instantiation_counts(iteration_index: int, triples_by_passage: dict[str, list[dict[str, str]]]) -> None:
    """Fill accepted edit instantiation counts from the next iteration extraction."""
    if iteration_index <= 0:
        return
    previous_label = iteration_label(iteration_index - 1)
    path = config.proposal_decisions_path(previous_label)
    if not path.exists():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    for item in payload.get("applied", []):
        proposal = item.get("proposal", {})
        item["instantiation_count"] = count_instantiations_for_proposal(proposal, triples_by_passage)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_state_graph() -> StateGraph:
    """Build the LangGraph state graph for one fixed-loop run."""
    graph = StateGraph(LoopState)
    graph.add_node("run_fixed_loop", run_fixed_loop)
    graph.set_entry_point("run_fixed_loop")
    graph.set_finish_point("run_fixed_loop")
    return graph


def run_iteration(state: LoopState, iteration_index: int) -> LoopState:
    """Run one fixed iteration phase. This function executes live calls when invoked."""
    state = clear_iteration_fields(state, iteration_index, state["schema_path"])
    state = load_and_extract_node(state)
    state = build_index_node(state)
    state = retrieve_read_score_node(state)
    state = gather_failures_node(state)
    if iteration_index >= config.loop_refinement_iterations:
        return state
    state = judge_sufficiency_node(state)
    state = run_critic_node(state)
    state = refine_node(state)
    state = validate_node(state)
    state = apply_edits_node(state)
    state = write_decisions_node(state)
    return state


def initial_state(question_ids: list[str] | None = None) -> LoopState:
    """Return initial loop state over the fixed judged population."""
    return {
        "iteration_index": 0,
        "iteration_label": iteration_label(0),
        "schema_path": str(config.refiner_schema_path(0)),
        "question_ids": list(question_ids or load_judged_population()),
    }


def run_fixed_loop(state: LoopState | None = None) -> LoopState:
    """Run baseline plus six fixed refinement snapshots when explicitly invoked."""
    current = state or initial_state()
    for iteration_index in range(config.loop_refinement_iterations + 1):
        current = run_iteration(current, iteration_index)
    return current
