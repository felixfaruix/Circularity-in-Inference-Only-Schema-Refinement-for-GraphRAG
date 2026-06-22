# Extracts subject relation object triples under the current LinkML schema. See docs/main.md section 3.8.
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import config
from data.corpus import corpus_docs, load_corpus, passage_id
from llm.vertex_client import generate
from linkml_runtime.utils.schemaview import SchemaView
from pydantic import BaseModel, ConfigDict, Field, StrictStr, TypeAdapter, field_validator


class ExtractedTripleModel(BaseModel):
    """Structured output contract for one schema guided triple."""

    model_config = ConfigDict(extra="forbid")

    subject: StrictStr = Field(min_length=1)
    relation: StrictStr = Field(min_length=1)
    object: StrictStr = Field(min_length=1)

    @field_validator("subject", "relation", "object")
    @classmethod
    def strip_non_empty_text(cls, value: str) -> str:
        """Reject empty strings while preserving the model's wording."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be empty")
        return stripped


extracted_triples_adapter = TypeAdapter(list[ExtractedTripleModel])
extracted_triples_schema = extracted_triples_adapter.json_schema()


def chunk_items(items: list[object], size: int) -> list[list[object]]:
    """Split items into fixed size batches."""
    if size <= 0:
        raise ValueError("batch size must be positive")
    return [items[index : index + size] for index in range(0, len(items), size)]


def call_with_retry(operation: Callable[[], object], label: str, retry_callback: Callable[[dict[str, object]], None] | None = None) -> object:
    """Run an operation with exponential backoff."""
    attempts = config.extractor_retry_attempts
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as error:
            if attempt >= attempts:
                if retry_callback:
                    retry_callback(
                        {
                            "event": "final_error",
                            "label": label,
                            "attempt": attempt,
                            "max_attempts": attempts,
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    )
                raise
            sleep_seconds = min(config.extractor_retry_max_seconds, config.extractor_retry_base_seconds * (2 ** (attempt - 1)))
            if retry_callback:
                retry_callback({"event": "retry", "label": label, "attempt": attempt, "next_attempt": attempt + 1, "max_attempts": attempts, "sleep_seconds": sleep_seconds, "error_type": type(error).__name__, "error": str(error)})
            time.sleep(sleep_seconds)
    raise RuntimeError(f"retry loop exited unexpectedly for {label}")


def schema_constraint(view: SchemaView) -> dict[str, list[object]]:
    """Return entity classes and typed relation signatures from a LinkML schema."""
    all_classes = view.all_classes()
    entity_classes = sorted(all_classes.keys() if isinstance(all_classes, dict) else list(all_classes))
    class_set = set(entity_classes)
    relation_signatures = []
    for slot_name, slot in view.all_slots().items():
        if slot.domain is None or slot.range is None:
            continue
        if str(slot.domain) not in class_set or str(slot.range) not in class_set:
            continue
        relation_signatures.append((str(slot.domain), str(slot_name), str(slot.range)))
    return {"entity_classes": entity_classes, "relation_signatures": sorted(relation_signatures)}


def schema_fingerprint(view: SchemaView) -> str:
    """Return a stable fingerprint of the current schema constraint."""
    return hashlib.sha256(json.dumps(schema_constraint(view), sort_keys=True).encode("utf-8")).hexdigest()


def prompt_sha256() -> str:
    """Return a stable fingerprint for the active extraction prompt."""
    return hashlib.sha256(config.extractor_prompt_path.read_bytes()).hexdigest()


def build_extraction_prompt(passage_text: str, constraint: dict[str, list[object]]) -> str:
    """Build one schema guided extraction prompt for one passage."""
    template = config.extractor_prompt_path.read_text(encoding="utf-8")
    entity_block = "\n".join(f"- {name}" for name in constraint["entity_classes"])
    relation_block = "\n".join(f"- ({subject}, {relation}, {object_class})" for subject, relation, object_class in constraint["relation_signatures"])
    filled = template.replace("{entity_classes}", entity_block).replace("{relation_signatures}", relation_block)
    return f"{filled}\n\nPassage:\n{passage_text}"


def parse_extracted_triples(response_text: str) -> list[dict[str, str]]:
    """Parse raw extractor JSON into subject relation object triples."""
    stripped_text = response_text.strip()
    if stripped_text.startswith("```"):
        stripped_text = stripped_text.strip("`").removeprefix("json").strip()
    return [triple.model_dump() for triple in extracted_triples_adapter.validate_json(stripped_text)]


def extract_triples_for_passage(passage_text: str, constraint: dict[str, list[object]], model_call: Callable[[str], str] | None = None, retry_callback: Callable[[dict[str, object]], None] | None = None) -> list[dict[str, str]]:
    """Call the extractor once for one passage and parse its triples."""
    prompt = build_extraction_prompt(passage_text, constraint)
    call = model_call or (lambda prompt_text: generate(model_id=config.extractor_model_id, prompt=prompt_text, temperature=config.extractor_temperature, response_json_schema=extracted_triples_schema, location=config.extractor_vertex_location))
    return call_with_retry(lambda: parse_extracted_triples(call(prompt)), f"extraction passage {passage_id(passage_text)}", retry_callback)  # type: ignore


def build_extraction_checkpoint_payload(triples_by_passage: dict[str, list[dict[str, str]]], view: SchemaView) -> dict[str, object]:
    """Build the resumable extraction checkpoint payload."""
    return {
        "triples": triples_by_passage,
        "schema_fingerprint": schema_fingerprint(view),
        "model_id": config.extractor_model_id,
        "vertex_location": config.extractor_vertex_location,
        "temperature": config.extractor_temperature,
        "prompt_sha256": prompt_sha256(),
    }


def save_extraction_checkpoint(triples_by_passage: dict[str, list[dict[str, str]]], iteration_label: str, view: SchemaView) -> None:
    """Write a checkpoint after completed batches."""
    checkpoint_path = config.extractor_checkpoint_path(iteration_label)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(json.dumps(build_extraction_checkpoint_payload(triples_by_passage, view), indent=2), encoding="utf-8")


def store_extraction_errors(errors: list[dict[str, object]], iteration_label: str, view: SchemaView) -> None:
    """Write extractor failures with schema and prompt metadata."""
    error_path = config.extractor_errors_path(iteration_label)
    error_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "iteration_label": iteration_label,
        "errors": errors,
        "schema_fingerprint": schema_fingerprint(view),
        "model_id": config.extractor_model_id,
        "vertex_location": config.extractor_vertex_location,
        "temperature": config.extractor_temperature,
        "prompt_sha256": prompt_sha256(),
    }
    error_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_extraction_checkpoint(iteration_label: str, view: SchemaView | None = None) -> dict[str, list[dict[str, str]]]:
    """Load completed triples from a compatible checkpoint if present."""
    checkpoint_path = config.extractor_checkpoint_path(iteration_label)
    if not checkpoint_path.exists():
        return {}
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if view is not None and payload.get("schema_fingerprint") != schema_fingerprint(view):
        return {}
    if payload.get("model_id") != config.extractor_model_id or payload.get("vertex_location") != config.extractor_vertex_location or payload.get("prompt_sha256") != prompt_sha256():
        return {}
    return {str(key): list(value) for key, value in dict(payload.get("triples", {})).items()}  # type: ignore


def extract_corpus(view: SchemaView, iteration_label: str, model_call: Callable[[str], str] | None = None, progress_callback: Callable[[dict[str, object]], None] | None = None, max_workers: int | None = None) -> dict[str, list[dict[str, str]]]:
    """Extract schema guided triples for every corpus passage under one schema."""
    constraint = schema_constraint(view)
    pool, _ = load_corpus()
    passages = corpus_docs(pool)
    triples_by_passage = load_extraction_checkpoint(iteration_label, view)
    pending = [text for text in passages if passage_id(text) not in triples_by_passage]
    batches = chunk_items(list(pending), config.extractor_batch_size)
    chosen_max_workers = max_workers or config.extractor_max_workers
    started = time.monotonic()
    errors: list[dict[str, object]] = []
    if progress_callback:
        progress_callback({"event": "start", "passages_done": len(triples_by_passage), "total_passages": len(passages), "pending_passages": len(pending), "num_batches": len(batches), "max_workers": chosen_max_workers})

    def run_batch(batch: list[object]) -> dict[str, list[dict[str, str]]]:
        batch_output = {}
        for text in [str(item) for item in batch]:
            batch_output[passage_id(text)] = extract_triples_for_passage(text, constraint, model_call=model_call, retry_callback=progress_callback)
        return batch_output

    if chosen_max_workers <= 1:
        for batch_index, batch in enumerate(batches, start=1):
            try:
                triples_by_passage.update(run_batch(batch))
            except Exception as error:
                error_record = {
                    "event": "batch_error",
                    "batch_index": batch_index,
                    "num_batches": len(batches),
                    "passage_ids": [passage_id(str(item)) for item in batch],
                    "passages_done": len(triples_by_passage),
                    "total_passages": len(passages),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                errors.append(error_record)
                save_extraction_checkpoint(triples_by_passage, iteration_label, view)
                store_extraction_errors(errors, iteration_label, view)
                if progress_callback:
                    progress_callback(error_record)
                raise
            save_extraction_checkpoint(triples_by_passage, iteration_label, view)
            if progress_callback:
                elapsed = time.monotonic() - started
                progress_callback({"event": "batch_done", "batch_index": batch_index, "num_batches": len(batches), "passages_done": len(triples_by_passage), "total_passages": len(passages), "elapsed_seconds": round(elapsed, 1), "seconds_per_batch": round(elapsed / batch_index, 2)})
        return triples_by_passage

    with ThreadPoolExecutor(max_workers=chosen_max_workers) as executor:
        futures = {executor.submit(run_batch, batch): batch_index for batch_index, batch in enumerate(batches, start=1)}
        for completed_batches, future in enumerate(as_completed(futures), start=1):
            batch_index = futures[future]
            try:
                triples_by_passage.update(future.result())
            except Exception as error:
                failed_batch = batches[batch_index - 1]
                error_record = {
                    "event": "batch_error",
                    "batch_index": batch_index,
                    "num_batches": len(batches),
                    "completed_batches": completed_batches,
                    "passage_ids": [passage_id(str(item)) for item in failed_batch],
                    "passages_done": len(triples_by_passage),
                    "total_passages": len(passages),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                errors.append(error_record)
                save_extraction_checkpoint(triples_by_passage, iteration_label, view)
                store_extraction_errors(errors, iteration_label, view)
                if progress_callback:
                    progress_callback(error_record)
                raise
            save_extraction_checkpoint(triples_by_passage, iteration_label, view)
            if progress_callback:
                elapsed = time.monotonic() - started
                progress_callback({"event": "batch_done", "batch_index": batch_index, "num_batches": len(batches), "completed_batches": completed_batches, "passages_done": len(triples_by_passage), "total_passages": len(passages), "elapsed_seconds": round(elapsed, 1), "seconds_per_batch": round(elapsed / completed_batches, 2)})
    return triples_by_passage


def build_extraction_payload(triples_by_passage: dict[str, list[dict[str, str]]], view: SchemaView, iteration_label: str) -> dict[str, object]:
    """Build the per iteration extraction artifact payload."""
    return {
        "triples": triples_by_passage,
        "iteration_label": iteration_label,
        "num_passages": len(triples_by_passage),
        "num_triples": sum(len(triples) for triples in triples_by_passage.values()),
        "model_id": config.extractor_model_id,
        "vertex_location": config.extractor_vertex_location,
        "temperature": config.extractor_temperature,
        "schema_fingerprint": schema_fingerprint(view),
        "prompt_path": str(config.extractor_prompt_path.relative_to(config.root)),
        "prompt_sha256": prompt_sha256(),
        "key_scheme": "corpus passage_id, md5 of rendered passage text",
        "scope": "full corpus pool, gold and distractor, schema guided",
    }


def freeze_extraction(triples_by_passage: dict[str, list[dict[str, str]]], view: SchemaView, iteration_label: str) -> None:
    """Write the per iteration extraction artifact under runs."""
    config.extractor_runs_dir.mkdir(parents=True, exist_ok=True)
    config.extractor_triples_path(iteration_label).write_text(json.dumps(build_extraction_payload(triples_by_passage, view, iteration_label), indent=2), encoding="utf-8")


def load_extraction(iteration_label: str) -> dict[str, list[dict[str, str]]]:
    """Load a per iteration extraction artifact keyed by passage id."""
    payload = json.loads(config.extractor_triples_path(iteration_label).read_text(encoding="utf-8"))
    return {str(key): list(value) for key, value in dict(payload["triples"]).items()}  # type: ignore


def to_hipporag_triples(triples: list[dict[str, str]]) -> list[list[str]]:
    """Return triples in HippoRAG TripleRawOutput shape."""
    return [[triple["subject"], triple["relation"], triple["object"]] for triple in triples]
