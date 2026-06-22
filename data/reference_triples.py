# Builds schema free reference triples R(Q) and marks the reasoning path subset.
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import config
from data.corpus import gold_supporting_passage_ids, load_corpus, select_records_by_ids
from data.population import load_judged_population
from data.twowiki import TwoWikiRecord, load_records
from llm.vertex_client import generate
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, TypeAdapter, field_validator


class ReferenceTripleModel(BaseModel):
    """Structured output contract for one extracted reference triple."""

    model_config = ConfigDict(extra="forbid")

    subject: StrictStr = Field(min_length=1)
    relation: StrictStr = Field(min_length=1)
    object: StrictStr = Field(min_length=1)
    source_passage_index: StrictInt = Field(ge=0)
    source_sentence_index_zero_based: StrictInt = Field(ge=0)

    @field_validator("subject", "relation", "object")
    @classmethod
    def strip_non_empty_text(cls, value: str) -> str:
        """Reject empty strings while preserving the model's chosen wording."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be empty")
        return stripped


class ReferenceBatchItemModel(BaseModel):
    """Structured output contract for one case in a batch response."""

    model_config = ConfigDict(extra="forbid")

    case_index: StrictInt = Field(ge=0)
    triples: list[ReferenceTripleModel]


class FaithfulnessJudgmentModel(BaseModel):
    """Structured output contract for one faithfulness judgment."""

    model_config = ConfigDict(extra="forbid")

    question_id: StrictStr = Field(min_length=1)
    triple_index: StrictInt = Field(ge=0)
    faithful: StrictBool
    reason: StrictStr = Field(min_length=1)

    @field_validator("question_id", "reason")
    @classmethod
    def strip_non_empty_text(cls, value: str) -> str:
        """Reject empty strings while preserving the model's chosen wording."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be empty")
        return stripped


class ReferenceReviewTripleModel(BaseModel):
    """Structured output contract for one reviewed triple slot."""

    model_config = ConfigDict(extra="forbid")

    subject: StrictStr = Field(min_length=1)
    relation: StrictStr = Field(min_length=1)
    object: StrictStr = Field(min_length=1)

    @field_validator("subject", "relation", "object")
    @classmethod
    def strip_non_empty_text(cls, value: str) -> str:
        """Reject empty strings while preserving the model's chosen wording."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be empty")
        return stripped


class ReferenceReviewItemModel(BaseModel):
    """Structured output contract for one raw triple review."""

    model_config = ConfigDict(extra="forbid")

    raw_triple_index: StrictInt = Field(ge=0)
    triples: list[ReferenceReviewTripleModel] = Field(min_length=1)


reference_triples_adapter = TypeAdapter(list[ReferenceTripleModel])
reference_batch_adapter = TypeAdapter(list[ReferenceBatchItemModel])
faithfulness_judgments_adapter = TypeAdapter(list[FaithfulnessJudgmentModel])
reference_review_adapter = TypeAdapter(list[ReferenceReviewItemModel])
reference_triples_schema = reference_triples_adapter.json_schema()
reference_batch_schema = reference_batch_adapter.json_schema()
faithfulness_judgments_schema = faithfulness_judgments_adapter.json_schema()
reference_review_schema = reference_review_adapter.json_schema()


def reference_prompt_sha256() -> str:
    """Return a stable fingerprint for the active raw reference prompt."""
    return hashlib.sha256(config.reference_prompt_path.read_bytes()).hexdigest()


def reference_review_prompt_sha256() -> str:
    """Return a stable fingerprint for the active review prompt."""
    return hashlib.sha256(config.reference_review_prompt_path.read_bytes()).hexdigest()


def chunk_items(items: list[object], size: int) -> list[list[object]]:
    """Split a list into fixed size batches."""
    if size <= 0:
        raise ValueError("batch size must be positive")
    return [items[index : index + size] for index in range(0, len(items), size)]


def call_with_retry(operation: Callable[[], object], label: str, retry_callback: Callable[[dict[str, object]], None] | None = None) -> object:
    """Run an operation with exponential backoff for transient failures."""
    attempts = config.reference_retry_attempts
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as error:
            if attempt >= attempts:
                raise
            sleep_seconds = min(config.reference_retry_max_seconds, config.reference_retry_base_seconds * (2 ** (attempt - 1)))
            if retry_callback:
                retry_callback({"event": "retry", "label": label, "attempt": attempt, "next_attempt": attempt + 1, "max_attempts": attempts, "sleep_seconds": sleep_seconds, "error": str(error)})
            time.sleep(sleep_seconds)
    raise RuntimeError(f"retry loop exited unexpectedly for {label}")


def build_reference_prompt(gold_passages: list[dict[str, object]]) -> str:
    """Build the frozen grounding prompt for one case."""
    template = config.reference_prompt_path.read_text(encoding="utf-8")
    blocks = []
    for passage_index, passage in enumerate(gold_passages):
        sentences = [str(sentence) for sentence in passage["sentences"]]
        valid_indices = ", ".join(str(index) for index in range(len(sentences)))
        lines = "\n".join(f"[{index}] {sentence}" for index, sentence in enumerate(sentences))
        blocks.append(f"passage_index: {passage_index}\nvalid_sentence_indices: [{valid_indices}]\n{lines}")
    return f"{template}\n\nParagraphs:\n\n" + "\n\n".join(blocks)


def build_reference_batch_prompt(items: list[dict[str, object]]) -> str:
    """Build one prompt for a small batch of questions."""
    template = config.reference_prompt_path.read_text(encoding="utf-8")
    question_blocks = []
    for case_index, item in enumerate(items):
        passage_blocks = []
        for passage_index, passage in enumerate(list(item["gold_passages"])):
            sentences = [str(sentence) for sentence in passage["sentences"]]
            valid_indices = ", ".join(str(index) for index in range(len(sentences)))
            lines = "\n".join(f"[{index}] {sentence}" for index, sentence in enumerate(sentences))
            passage_blocks.append(f"passage_index: {passage_index}\nvalid_sentence_indices: [{valid_indices}]\n{lines}")
        question_blocks.append(f"case_index: {case_index}\nparagraphs:\n" + "\n\n".join(passage_blocks))
    return f"{template}\n\nBatch task: extract triples independently for each case below. Use the configured response schema.\n\n" + "\n\n---\n\n".join(question_blocks)


def parse_reference_triples(response_text: str) -> list[dict[str, object]]:
    """Parse raw extractor JSON and keep required provenance fields."""
    stripped_text = response_text.strip()
    if stripped_text.startswith("```"):
        stripped_text = stripped_text.strip("`").removeprefix("json").strip()
    return [triple.model_dump() for triple in reference_triples_adapter.validate_json(stripped_text)]


def parse_reference_batch_response(response_text: str, expected_count: int) -> dict[int, list[dict[str, object]]]:
    """Parse a batch extractor response keyed by local case index."""
    stripped_text = response_text.strip()
    if stripped_text.startswith("```"):
        stripped_text = stripped_text.strip("`").removeprefix("json").strip()
    parsed = reference_batch_adapter.validate_json(stripped_text)
    expected_indices = set(range(expected_count))
    seen_indices: set[int] = set()
    reference_by_case: dict[int, list[dict[str, object]]] = {}
    for item in parsed:
        case_index = item.case_index
        if case_index not in expected_indices:
            raise ValueError(f"unexpected case index in batch response: {case_index}")
        if case_index in seen_indices:
            raise ValueError(f"duplicate case index in batch response: {case_index}")
        seen_indices.add(case_index)
        reference_by_case[case_index] = [triple.model_dump() for triple in item.triples]
    missing_indices = expected_indices - seen_indices
    if missing_indices:
        raise ValueError(f"missing case indices in batch response: {sorted(missing_indices)}")
    return reference_by_case


def gold_supporting_passages(record: TwoWikiRecord, links: list[dict[str, object]]) -> list[dict[str, object]]:
    """Assemble full gold paragraphs and supporting facts for one question."""
    sentences_by_title = {title: sentences for title, sentences in record.context}
    gold_ids = set(gold_supporting_passage_ids(links))
    passages: list[dict[str, object]] = []
    for link in links:
        if str(link["passage_id"]) not in gold_ids:
            continue
        title = str(link["title"])
        supporting_facts = list(link["supporting_facts"])
        passages.append({"passage_id": str(link["passage_id"]), "title": title, "sentences": sentences_by_title[title], "supporting_facts": supporting_facts})
    return passages


def attach_reference_provenance(triples: list[dict[str, object]], gold_passages: list[dict[str, object]]) -> list[dict[str, object]]:
    """Attach known passage ids and sentence text after model parsing."""
    enriched: list[dict[str, object]] = []
    for triple in triples:
        passage_index = int(triple["source_passage_index"])
        if not 0 <= passage_index < len(gold_passages):
            raise ValueError(f"source_passage_index out of range: {passage_index}")
        passage = gold_passages[passage_index]
        sentences = [str(sentence) for sentence in passage["sentences"]]
        sentence_index = int(triple["source_sentence_index_zero_based"])
        if not 0 <= sentence_index < len(sentences):
            raise ValueError(f"source_sentence_index_zero_based out of range: {sentence_index}")
        enriched.append(
            {
                "subject": triple["subject"],
                "relation": triple["relation"],
                "object": triple["object"],
                "source_passage_id": passage["passage_id"],
                "source_passage_index": passage_index,
                "source_sentence_index_zero_based": sentence_index,
                "source_sentence_text": sentences[sentence_index],
            }
        )
    return enriched


def mark_reasoning_path(triples: list[dict[str, object]], gold_passages: list[dict[str, object]]) -> list[dict[str, object]]:
    """Flag triples whose source sentence is a 2Wiki supporting fact."""
    supporting_by_passage = {
        str(passage["passage_id"]): {int(fact["sentence_index_zero_based"]) for fact in list(passage["supporting_facts"])}
        for passage in gold_passages
    }
    marked = []
    for triple in triples:
        supporting_indices = supporting_by_passage.get(str(triple["source_passage_id"]), set())
        on_path = int(triple["source_sentence_index_zero_based"]) in supporting_indices
        marked.append({**triple, "in_r_path": on_path})
    return marked


def extract_reference_for_question(gold_passages: list[dict[str, object]], model_call: Callable[[str], str] | None = None, retry_callback: Callable[[dict[str, object]], None] | None = None) -> list[dict[str, object]]:
    """Call the pinned extractor once and parse its raw triples."""
    prompt = build_reference_prompt(gold_passages)
    call = model_call or (lambda prompt_text: generate(model_id=config.reference_extractor_model_id, prompt=prompt_text, temperature=config.reference_extractor_temperature, thinking_budget=config.reference_extractor_thinking_budget, response_json_schema=reference_triples_schema, location=config.reference_extractor_vertex_location))
    return call_with_retry(lambda: attach_reference_provenance(parse_reference_triples(call(prompt)), gold_passages), "reference question", retry_callback)  # type: ignore


def extract_reference_for_batch(items: list[dict[str, object]], model_call: Callable[[str], str] | None = None, retry_callback: Callable[[dict[str, object]], None] | None = None) -> dict[str, list[dict[str, object]]]:
    """Call the pinned extractor once for a small batch of questions."""
    prompt = build_reference_batch_prompt(items)
    call = model_call or (lambda prompt_text: generate(model_id=config.reference_extractor_model_id, prompt=prompt_text, temperature=config.reference_extractor_temperature, thinking_budget=config.reference_extractor_thinking_budget, response_json_schema=reference_batch_schema, location=config.reference_extractor_vertex_location))
    def operation() -> dict[str, list[dict[str, object]]]:
        raw_by_case = parse_reference_batch_response(call(prompt), len(items))
        return {str(item["question_id"]): attach_reference_provenance(raw_by_case[index], list(item["gold_passages"])) for index, item in enumerate(items)}
    return call_with_retry(operation, "reference batch", retry_callback)  # type: ignore


def build_reference_for_question(record: TwoWikiRecord, links: list[dict[str, object]], model_call: Callable[[str], str] | None = None, retry_callback: Callable[[dict[str, object]], None] | None = None) -> list[dict[str, object]]:
    """Extract and mark R(Q) for one record."""
    gold_passages = gold_supporting_passages(record, links)
    triples = extract_reference_for_question(gold_passages, model_call=model_call, retry_callback=retry_callback)
    return mark_reasoning_path(triples, gold_passages)


def build_reference_batch(records: list[TwoWikiRecord], links_by_question: dict[str, list[dict[str, object]]], model_call: Callable[[str], str] | None = None, retry_callback: Callable[[dict[str, object]], None] | None = None) -> dict[str, list[dict[str, object]]]:
    """Extract and mark R for one batch of records."""
    passages_by_question = {record.id: gold_supporting_passages(record, links_by_question[record.id]) for record in records}
    items = [{"question_id": record.id, "gold_passages": passages_by_question[record.id]} for record in records]
    raw_reference = extract_reference_for_batch(items, model_call=model_call, retry_callback=retry_callback)
    return {record.id: mark_reasoning_path(raw_reference[record.id], passages_by_question[record.id]) for record in records}


def build_reference_checkpoint_payload(reference_by_question: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    """Build the resumable checkpoint payload."""
    return {
        "reference": reference_by_question,
        "num_questions_done": len(reference_by_question),
        "model_id": config.reference_extractor_model_id,
        "vertex_location": config.reference_extractor_vertex_location,
        "thinking_budget": config.reference_extractor_thinking_budget,
        "prompt_sha256": reference_prompt_sha256(),
        "batch_size": config.reference_extractor_batch_size,
        "max_workers": config.reference_extractor_max_workers,
    }


def save_reference_checkpoint(reference_by_question: dict[str, list[dict[str, object]]], path: Path | None = None) -> None:
    """Write a checkpoint after completed extraction batches."""
    checkpoint_path = path or config.reference_checkpoint_path
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(json.dumps(build_reference_checkpoint_payload(reference_by_question), indent=2), encoding="utf-8")


def load_reference_checkpoint(path: Path | None = None) -> dict[str, list[dict[str, object]]]:
    """Load completed reference triples from a checkpoint if present."""
    checkpoint_path = path or config.reference_checkpoint_path
    if not checkpoint_path.exists():
        return {}
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if (
        payload.get("model_id") != config.reference_extractor_model_id
        or payload.get("vertex_location") != config.reference_extractor_vertex_location
        or payload.get("thinking_budget") != config.reference_extractor_thinking_budget
        or payload.get("prompt_sha256") != reference_prompt_sha256()
    ):
        return {}
    return {str(question_id): list(triples) for question_id, triples in dict(payload.get("reference", {})).items()}


def build_reference_for_records(records: list[TwoWikiRecord], links_by_question: dict[str, list[dict[str, object]]], model_call: Callable[[str], str] | None = None, batch_size: int | None = None, progress_callback: Callable[[dict[str, object]], None] | None = None, checkpoint_path: Path | None = None, max_workers: int | None = None) -> dict[str, list[dict[str, object]]]:
    """Build R for selected records in resumable small batches."""
    chosen_batch_size = batch_size or config.reference_extractor_batch_size
    chosen_max_workers = max_workers or 1
    reference_by_question = load_reference_checkpoint(checkpoint_path)
    pending_records = [record for record in records if record.id not in reference_by_question]
    batches = chunk_items(list(pending_records), chosen_batch_size)
    total_questions = len(records)
    if progress_callback:
        progress_callback({"event": "start", "questions_done": len(reference_by_question), "total_questions": total_questions, "pending_questions": len(pending_records), "num_batches": len(batches), "max_workers": chosen_max_workers})
    if chosen_max_workers <= 1:
        for batch_index, batch in enumerate(batches, start=1):
            batch_records = [record for record in batch if isinstance(record, TwoWikiRecord)]
            reference_by_question.update(build_reference_batch(batch_records, links_by_question, model_call=model_call, retry_callback=progress_callback))
            save_reference_checkpoint(reference_by_question, checkpoint_path)
            if progress_callback:
                progress_callback({"event": "batch_done", "batch_index": batch_index, "num_batches": len(batches), "questions_done": len(reference_by_question), "total_questions": total_questions})
        return reference_by_question

    with ThreadPoolExecutor(max_workers=chosen_max_workers) as executor:
        futures = {}
        for batch_index, batch in enumerate(batches, start=1):
            batch_records = [record for record in batch if isinstance(record, TwoWikiRecord)]
            future = executor.submit(build_reference_batch, batch_records, links_by_question, model_call, progress_callback)
            futures[future] = batch_index
        completed_batches = 0
        for future in as_completed(futures):
            batch_index = futures[future]
            reference_by_question.update(future.result())
            completed_batches += 1
            save_reference_checkpoint(reference_by_question, checkpoint_path)
            if progress_callback:
                progress_callback({"event": "batch_done", "batch_index": batch_index, "num_batches": len(batches), "completed_batches": completed_batches, "questions_done": len(reference_by_question), "total_questions": total_questions})
    return reference_by_question


def build_reference_payload(reference_by_question: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    """Build the frozen reference artifact payload."""
    return {
        "reference": reference_by_question,
        "split": config.active_split,
        "population": "judged_study_population_ids",
        "population_path": str(config.judged_population_path.relative_to(config.root)),
        "num_questions": len(reference_by_question),
        "model_id": config.reference_extractor_model_id,
        "vertex_location": config.reference_extractor_vertex_location,
        "temperature": config.reference_extractor_temperature,
        "thinking_budget": config.reference_extractor_thinking_budget,
        "prompt_path": str(config.reference_prompt_path.relative_to(config.root)),
        "prompt_sha256": reference_prompt_sha256(),
    }


def build_reference_choices() -> dict[str, object]:
    """Record the choices not pinned directly by the thesis."""
    return {
        "extractor_model_id": config.reference_extractor_model_id,
        "vertex_location": config.reference_extractor_vertex_location,
        "temperature": config.reference_extractor_temperature,
        "thinking_budget": config.reference_extractor_thinking_budget,
        "prompt_sha256": reference_prompt_sha256(),
        "structured_output": "Pydantic JSON schema passed to Vertex response_json_schema",
        "source": "full gold supporting paragraphs from record.context",
        "model_output": "raw triples with local case, passage, and sentence indices only",
        "provenance_attachment": "question ids, passage ids, and source sentence text are attached by code after parsing",
        "r_path_rule": "in_r_path when source_sentence_index_zero_based is in the supporting fact index set",
        "normalization": "deferred to matching; raw triples stored here",
        "extraction_batch_size": config.reference_extractor_batch_size,
        "extraction_max_workers": config.reference_extractor_max_workers,
        "retry_attempts": config.reference_retry_attempts,
        "retry_base_seconds": config.reference_retry_base_seconds,
        "retry_max_seconds": config.reference_retry_max_seconds,
        "checkpoint_path": str(config.reference_checkpoint_path.relative_to(config.root)),
        "faithfulness_sample": "deterministic 10 percent sparse sample for notebook validation",
        "faithfulness_batch_size": config.reference_faithfulness_batch_size,
    }


def freeze_reference(reference_by_question: dict[str, list[dict[str, object]]]) -> None:
    """Write the frozen reference artifact and choices file."""
    config.reference_dir.mkdir(parents=True, exist_ok=True)
    config.reference_path.write_text(json.dumps(build_reference_payload(reference_by_question), indent=2), encoding="utf-8")
    config.reference_choices_path.write_text(json.dumps(build_reference_choices(), indent=2), encoding="utf-8")


def load_reference_payload() -> dict[str, object]:
    """Load the frozen reference artifact."""
    return json.loads(config.reference_path.read_text(encoding="utf-8"))


def load_reference() -> dict[str, list[dict[str, object]]]:
    """Load R(Q) keyed by question id."""
    payload = load_reference_payload()
    return {str(question_id): list(triples) for question_id, triples in dict(payload["reference"]).items()}


def flatten_reference(reference_by_question: dict[str, list[dict[str, object]]]) -> list[dict[str, object]]:
    """Flatten R into auditable rows with question ids."""
    rows: list[dict[str, object]] = []
    for question_id in sorted(reference_by_question):
        for triple_index, triple in enumerate(reference_by_question[question_id]):
            rows.append({"question_id": question_id, "triple_index": triple_index, **triple})
    return rows


def select_faithfulness_sample(reference_by_question: dict[str, list[dict[str, object]]], fraction: float, seed: int) -> list[dict[str, object]]:
    """Select a deterministic sparse sample across the full reference set."""
    rows = flatten_reference(reference_by_question)
    if not rows:
        return []
    sample_size = max(1, math.ceil(len(rows) * fraction))
    rng = random.Random(seed)
    selected_indices = sorted(rng.sample(range(len(rows)), min(sample_size, len(rows))))
    return [rows[index] for index in selected_indices]


def build_faithfulness_prompt(sample_rows: list[dict[str, object]]) -> str:
    """Build a grounding judge prompt for sampled reference triples."""
    cases = [
        {
            "question_id": row["question_id"],
            "triple_index": row["triple_index"],
            "source_sentence_text": row["source_sentence_text"],
            "triple": {"subject": row["subject"], "relation": row["relation"], "object": row["object"]},
        }
        for row in sample_rows
    ]
    cases_json = json.dumps(cases, ensure_ascii=False, indent=2)
    return f"""Judge whether each triple is directly supported by its source sentence.

Rules:
1. Mark faithful true only when the sentence entails the subject relation object triple.
2. Mark faithful false when the triple adds unsupported information or contradicts the sentence.
3. Judge only grounding in the source sentence.
4. Return only JSON.

Cases:
{cases_json}

Return one JSON array. Each item must be {{"question_id": "...", "triple_index": 0, "faithful": true, "reason": "short reason"}}."""


def parse_faithfulness_judgments(response_text: str, expected_keys: set[tuple[str, int]]) -> list[dict[str, object]]:
    """Parse grounding judgments for sampled reference triples."""
    stripped_text = response_text.strip()
    if stripped_text.startswith("```"):
        stripped_text = stripped_text.strip("`").removeprefix("json").strip()
    parsed = faithfulness_judgments_adapter.validate_json(stripped_text)
    judgments: list[dict[str, object]] = []
    seen_keys: set[tuple[str, int]] = set()
    for item in parsed:
        key = (item.question_id, item.triple_index)
        if key not in expected_keys:
            raise ValueError(f"unexpected faithfulness judgment key: {key}")
        if key in seen_keys:
            raise ValueError(f"duplicate faithfulness judgment key: {key}")
        seen_keys.add(key)
        judgments.append(item.model_dump())
    missing = expected_keys - seen_keys
    if missing:
        raise ValueError(f"missing faithfulness judgment keys: {sorted(missing)[:5]}")
    return judgments


def judge_faithfulness_sample(sample_rows: list[dict[str, object]], model_call: Callable[[str], str] | None = None, batch_size: int | None = None, progress_callback: Callable[[dict[str, object]], None] | None = None) -> list[dict[str, object]]:
    """Judge sampled triples for grounding in small batches."""
    chosen_batch_size = batch_size or config.reference_faithfulness_batch_size
    batches = chunk_items(list(sample_rows), chosen_batch_size)
    judgments: list[dict[str, object]] = []
    call = model_call or (lambda prompt_text: generate(model_id=config.reference_extractor_model_id, prompt=prompt_text, temperature=config.reference_extractor_temperature, thinking_budget=config.reference_extractor_thinking_budget, response_json_schema=faithfulness_judgments_schema, location=config.reference_extractor_vertex_location))
    for batch_index, batch in enumerate(batches, start=1):
        rows = [row for row in batch if isinstance(row, dict)]
        expected_keys = {(str(row["question_id"]), int(row["triple_index"])) for row in rows}
        judgments.extend(call_with_retry(lambda: parse_faithfulness_judgments(call(build_faithfulness_prompt(rows)), expected_keys), "faithfulness batch", progress_callback))  # type: ignore
        if progress_callback:
            progress_callback({"event": "batch_done", "batch_index": batch_index, "num_batches": len(batches), "triples_done": len(judgments), "total_triples": len(sample_rows)})
    return judgments


def build_reference_review_prompt(raw_triples: list[dict[str, object]], gold_passages: list[dict[str, object]]) -> str:
    """Build the review prompt for one question's raw triples."""
    template = config.reference_review_prompt_path.read_text(encoding="utf-8")
    review_cases = [
        {
            "raw_triple_index": index,
            "source_passage_index": triple["source_passage_index"],
            "source_sentence_index_zero_based": triple["source_sentence_index_zero_based"],
            "source_sentence_text": triple["source_sentence_text"],
            "triple": {"subject": triple["subject"], "relation": triple["relation"], "object": triple["object"]},
        }
        for index, triple in enumerate(raw_triples)
    ]
    return f"{template}\n\nRaw triples to review in order:\n\n" + json.dumps(review_cases, ensure_ascii=False, indent=2)


def parse_reference_review_response(response_text: str, expected_count: int) -> dict[int, list[dict[str, object]]]:
    """Parse reviewed triples keyed by raw triple index."""
    stripped_text = response_text.strip()
    if stripped_text.startswith("```"):
        stripped_text = stripped_text.strip("`").removeprefix("json").strip()
    parsed = reference_review_adapter.validate_json(stripped_text)
    expected_indices = set(range(expected_count))
    seen_indices: set[int] = set()
    reviewed_by_index: dict[int, list[dict[str, object]]] = {}
    for item in parsed:
        raw_index = item.raw_triple_index
        if raw_index not in expected_indices:
            raise ValueError(f"unexpected raw triple index in review response: {raw_index}")
        if raw_index in seen_indices:
            raise ValueError(f"duplicate raw triple index in review response: {raw_index}")
        seen_indices.add(raw_index)
        reviewed_by_index[raw_index] = [triple.model_dump() for triple in item.triples]
    missing_indices = expected_indices - seen_indices
    if missing_indices:
        raise ValueError(f"missing raw triple indices in review response: {sorted(missing_indices)[:5]}")
    return reviewed_by_index


def normalized_review_slot(value: object) -> str:
    """Normalize a triple slot only for action counting."""
    return " ".join(str(value).strip().lower().split())


def review_action(raw_triple: dict[str, object], replacements: list[dict[str, object]]) -> str:
    """Classify how one raw triple changed after review."""
    if not replacements:
        return "dropped"
    if len(replacements) > 1:
        return "split"
    replacement = replacements[0]
    raw_slots = (normalized_review_slot(raw_triple["subject"]), normalized_review_slot(raw_triple["relation"]), normalized_review_slot(raw_triple["object"]))
    replacement_slots = (normalized_review_slot(replacement["subject"]), normalized_review_slot(replacement["relation"]), normalized_review_slot(replacement["object"]))
    return "kept" if raw_slots == replacement_slots else "changed"


def attach_review_provenance(raw_triples: list[dict[str, object]], reviewed_by_index: dict[int, list[dict[str, object]]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Attach raw provenance to reviewed triples and record per raw triple actions."""
    reviewed_triples: list[dict[str, object]] = []
    actions: list[dict[str, object]] = []
    for raw_index, raw_triple in enumerate(raw_triples):
        replacements = reviewed_by_index[raw_index]
        action = review_action(raw_triple, replacements)
        actions.append({"raw_triple_index": raw_index, "action": action, "num_output_triples": len(replacements)})
        for replacement in replacements:
            reviewed_triples.append(
                {
                    "subject": replacement["subject"],
                    "relation": replacement["relation"],
                    "object": replacement["object"],
                    "source_passage_id": raw_triple["source_passage_id"],
                    "source_passage_index": raw_triple["source_passage_index"],
                    "source_sentence_index_zero_based": raw_triple["source_sentence_index_zero_based"],
                    "source_sentence_text": raw_triple["source_sentence_text"],
                    "in_r_path": raw_triple["in_r_path"],
                    "raw_triple_index": raw_index,
                    "review_action": action,
                }
            )
    return reviewed_triples, actions


def review_reference_for_question(raw_triples: list[dict[str, object]], gold_passages: list[dict[str, object]], model_call: Callable[[str], str] | None = None, retry_callback: Callable[[dict[str, object]], None] | None = None) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Review one question's raw triples with a pinned model call."""
    if not raw_triples:
        return [], []
    prompt = build_reference_review_prompt(raw_triples, gold_passages)
    call = model_call or (lambda prompt_text: generate(model_id=config.reference_review_model_id, prompt=prompt_text, temperature=config.reference_review_temperature, thinking_budget=config.reference_review_thinking_budget, response_json_schema=reference_review_schema, location=config.reference_review_vertex_location))
    reviewed_by_index = call_with_retry(lambda: parse_reference_review_response(call(prompt), len(raw_triples)), "reference review question", retry_callback)  # type: ignore
    return attach_review_provenance(raw_triples, reviewed_by_index)  # type: ignore


def build_reference_review_checkpoint_payload(reviewed_by_question: dict[str, list[dict[str, object]]], actions_by_question: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    """Build the resumable review checkpoint payload."""
    return {
        "reviewed": reviewed_by_question,
        "actions": actions_by_question,
        "num_questions_done": len(reviewed_by_question),
        "model_id": config.reference_review_model_id,
        "vertex_location": config.reference_review_vertex_location,
        "prompt_path": str(config.reference_review_prompt_path.relative_to(config.root)),
        "prompt_sha256": reference_review_prompt_sha256(),
        "max_workers": config.reference_review_max_workers,
    }


def save_reference_review_checkpoint(reviewed_by_question: dict[str, list[dict[str, object]]], actions_by_question: dict[str, list[dict[str, object]]], path: Path | None = None) -> None:
    """Write a checkpoint after completed review questions."""
    checkpoint_path = path or config.reference_review_checkpoint_path
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(json.dumps(build_reference_review_checkpoint_payload(reviewed_by_question, actions_by_question), indent=2), encoding="utf-8")


def load_reference_review_checkpoint(path: Path | None = None) -> tuple[dict[str, list[dict[str, object]]], dict[str, list[dict[str, object]]]]:
    """Load completed reviewed triples and actions if a checkpoint exists."""
    checkpoint_path = path or config.reference_review_checkpoint_path
    if not checkpoint_path.exists():
        return {}, {}
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if (
        payload.get("model_id") != config.reference_review_model_id
        or payload.get("vertex_location") != config.reference_review_vertex_location
        or payload.get("prompt_sha256") != reference_review_prompt_sha256()
    ):
        return {}, {}
    reviewed = {str(question_id): list(triples) for question_id, triples in dict(payload.get("reviewed", {})).items()}
    actions = {str(question_id): list(items) for question_id, items in dict(payload.get("actions", {})).items()}
    return reviewed, actions


def build_reference_review_audit(raw_reference_by_question: dict[str, list[dict[str, object]]], reviewed_by_question: dict[str, list[dict[str, object]]], actions_by_question: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    """Count kept, changed, split, and dropped triples after review."""
    per_question: dict[str, dict[str, object]] = {}
    totals = {"questions": len(raw_reference_by_question), "raw_triples": 0, "reviewed_triples": 0, "kept": 0, "changed": 0, "split": 0, "dropped": 0}
    for question_id in sorted(raw_reference_by_question):
        actions = actions_by_question.get(question_id, [])
        action_counts = {name: sum(1 for action in actions if action["action"] == name) for name in ["kept", "changed", "split", "dropped"]}
        raw_count = len(raw_reference_by_question[question_id])
        reviewed_count = len(reviewed_by_question.get(question_id, []))
        per_question[question_id] = {"raw_triples": raw_count, "reviewed_triples": reviewed_count, **action_counts}
        totals["raw_triples"] += raw_count
        totals["reviewed_triples"] += reviewed_count
        for action_name in ["kept", "changed", "split", "dropped"]:
            totals[action_name] += action_counts[action_name]
    totals["net_triple_change"] = totals["reviewed_triples"] - totals["raw_triples"]
    return {"totals": totals, "per_question": per_question}


def review_reference_for_records(raw_reference_by_question: dict[str, list[dict[str, object]]], records: list[TwoWikiRecord], links_by_question: dict[str, list[dict[str, object]]], model_call: Callable[[str], str] | None = None, progress_callback: Callable[[dict[str, object]], None] | None = None, checkpoint_path: Path | None = None, max_workers: int | None = None) -> tuple[dict[str, list[dict[str, object]]], dict[str, list[dict[str, object]]], dict[str, object]]:
    """Review raw reference triples one question at a time."""
    chosen_max_workers = max_workers or config.reference_review_max_workers
    reviewed_by_question, actions_by_question = load_reference_review_checkpoint(checkpoint_path)
    records_by_id = {record.id: record for record in records}
    pending_question_ids = [question_id for question_id in sorted(raw_reference_by_question) if question_id not in actions_by_question]
    if progress_callback:
        progress_callback({"event": "start", "questions_done": len(actions_by_question), "total_questions": len(raw_reference_by_question), "pending_questions": len(pending_question_ids), "max_workers": chosen_max_workers})

    def review_one_question(question_id: str) -> tuple[str, list[dict[str, object]], list[dict[str, object]]]:
        if question_id not in records_by_id:
            raise ValueError(f"raw reference question id not found in records: {question_id}")
        gold_passages = gold_supporting_passages(records_by_id[question_id], links_by_question[question_id])
        reviewed_triples, actions = review_reference_for_question(raw_reference_by_question[question_id], gold_passages, model_call=model_call, retry_callback=progress_callback)
        return question_id, reviewed_triples, actions

    if chosen_max_workers <= 1:
        for question_offset, question_id in enumerate(pending_question_ids, start=1):
            reviewed_question_id, reviewed_triples, actions = review_one_question(question_id)
            reviewed_by_question[reviewed_question_id] = reviewed_triples
            actions_by_question[reviewed_question_id] = actions
            save_reference_review_checkpoint(reviewed_by_question, actions_by_question, checkpoint_path)
            if progress_callback:
                progress_callback({"event": "question_done", "question_index": question_offset, "pending_questions": len(pending_question_ids), "questions_done": len(actions_by_question), "total_questions": len(raw_reference_by_question), "raw_triples": len(raw_reference_by_question[reviewed_question_id]), "reviewed_triples": len(reviewed_triples)})
        return reviewed_by_question, actions_by_question, build_reference_review_audit(raw_reference_by_question, reviewed_by_question, actions_by_question)

    with ThreadPoolExecutor(max_workers=chosen_max_workers) as executor:
        futures = {executor.submit(review_one_question, question_id): question_id for question_id in pending_question_ids}
        for completed_questions, future in enumerate(as_completed(futures), start=1):
            reviewed_question_id, reviewed_triples, actions = future.result()
            reviewed_by_question[reviewed_question_id] = reviewed_triples
            actions_by_question[reviewed_question_id] = actions
            save_reference_review_checkpoint(reviewed_by_question, actions_by_question, checkpoint_path)
            if progress_callback:
                progress_callback({"event": "question_done", "question_index": completed_questions, "pending_questions": len(pending_question_ids), "questions_done": len(actions_by_question), "total_questions": len(raw_reference_by_question), "raw_triples": len(raw_reference_by_question[reviewed_question_id]), "reviewed_triples": len(reviewed_triples)})
    return reviewed_by_question, actions_by_question, build_reference_review_audit(raw_reference_by_question, reviewed_by_question, actions_by_question)


def build_reference_review_payload(raw_reference_by_question: dict[str, list[dict[str, object]]], reviewed_by_question: dict[str, list[dict[str, object]]], actions_by_question: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    """Build the frozen reviewed reference payload."""
    return {
        "reviewed": reviewed_by_question,
        "actions": actions_by_question,
        "audit": build_reference_review_audit(raw_reference_by_question, reviewed_by_question, actions_by_question),
        "raw_reference_path": str(config.reference_path.relative_to(config.root)),
        "model_id": config.reference_review_model_id,
        "vertex_location": config.reference_review_vertex_location,
        "temperature": config.reference_review_temperature,
        "thinking_budget": config.reference_review_thinking_budget,
        "prompt_path": str(config.reference_review_prompt_path.relative_to(config.root)),
        "prompt_sha256": reference_review_prompt_sha256(),
    }


def build_reference_review_choices() -> dict[str, object]:
    """Record the reviewed reference design choices."""
    return {
        "review_model_id": config.reference_review_model_id,
        "vertex_location": config.reference_review_vertex_location,
        "temperature": config.reference_review_temperature,
        "thinking_budget": config.reference_review_thinking_budget,
        "structured_output": "Pydantic JSON schema passed to Vertex response_json_schema",
        "prompt_path": str(config.reference_review_prompt_path.relative_to(config.root)),
        "prompt_sha256": reference_review_prompt_sha256(),
        "input": "raw reference triples plus each triple's cited source sentence",
        "scope": "repair representation noise only; no full paragraph context, schema, graph, question text, answer, or loop outcome",
        "drop_policy": "no empty replacement lists; every raw triple returns at least one reviewed triple",
        "actions_counted_by_code": ["kept", "changed", "split", "dropped"],
        "checkpoint_path": str(config.reference_review_checkpoint_path.relative_to(config.root)),
        "max_workers": config.reference_review_max_workers,
    }


def freeze_reference_review(raw_reference_by_question: dict[str, list[dict[str, object]]], reviewed_by_question: dict[str, list[dict[str, object]]], actions_by_question: dict[str, list[dict[str, object]]]) -> None:
    """Write the reviewed reference artifact and choices file."""
    config.reference_dir.mkdir(parents=True, exist_ok=True)
    config.reference_review_path.write_text(json.dumps(build_reference_review_payload(raw_reference_by_question, reviewed_by_question, actions_by_question), indent=2), encoding="utf-8")
    config.reference_review_choices_path.write_text(json.dumps(build_reference_review_choices(), indent=2), encoding="utf-8")


def load_reference_review_payload() -> dict[str, object]:
    """Load the frozen reviewed reference artifact."""
    return json.loads(config.reference_review_path.read_text(encoding="utf-8"))


def load_reviewed_reference() -> dict[str, list[dict[str, object]]]:
    """Load reviewed R(Q) keyed by question id."""
    payload = load_reference_review_payload()
    return {str(question_id): list(triples) for question_id, triples in dict(payload["reviewed"]).items()}


def main() -> None:
    """Build and freeze R once from the active split and judged population."""
    records = load_records(config.active_split_path)
    selected_records = select_records_by_ids(records, load_judged_population())
    _, links_by_question = load_corpus()
    reference_by_question = build_reference_for_records(selected_records, links_by_question, checkpoint_path=config.reference_checkpoint_path, max_workers=config.reference_extractor_max_workers)
    freeze_reference(reference_by_question)


if __name__ == "__main__":
    main()
