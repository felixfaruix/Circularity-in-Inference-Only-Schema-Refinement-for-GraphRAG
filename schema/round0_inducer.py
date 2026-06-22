# Builds the starting schema once from corpus concepts and writes LinkML.
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import config
from data.corpus import corpus_docs, load_corpus
from llm.vertex_client import generate
from linkml_runtime.utils.schemaview import SchemaView
from pydantic import BaseModel, ConfigDict, Field, StrictStr, TypeAdapter, field_validator


class EntityConceptModel(BaseModel):
    """Structured output contract for one open entity concept."""

    model_config = ConfigDict(extra="forbid")

    concept: StrictStr = Field(min_length=1)
    example: StrictStr = Field(min_length=1)

    @field_validator("concept", "example")
    @classmethod
    def strip_non_empty_text(cls, value: str) -> str:
        """Reject empty strings while preserving the model's wording."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be empty")
        return stripped


class RelationConceptModel(BaseModel):
    """Structured output contract for one typed open relation concept."""

    model_config = ConfigDict(extra="forbid")

    relation: StrictStr = Field(min_length=1)
    subject_concept: StrictStr = Field(min_length=1)
    object_concept: StrictStr = Field(min_length=1)
    example: StrictStr = Field(min_length=1)

    @field_validator("relation", "subject_concept", "object_concept", "example")
    @classmethod
    def strip_non_empty_text(cls, value: str) -> str:
        """Reject empty strings while preserving the model's wording."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be empty")
        return stripped


class Round0ConceptResponseModel(BaseModel):
    """Structured output contract for one conceptualization batch."""

    model_config = ConfigDict(extra="forbid")

    entity_concepts: list[EntityConceptModel]
    relation_concepts: list[RelationConceptModel]


class ConceptClusterModel(BaseModel):
    """Structured output contract for one consolidation cluster."""

    model_config = ConfigDict(extra="forbid")

    canonical_name: StrictStr = Field(min_length=1)
    members: list[StrictStr] = Field(min_length=1)

    @field_validator("canonical_name")
    @classmethod
    def strip_canonical_name(cls, value: str) -> str:
        """Reject empty canonical names."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("canonical_name must not be empty")
        return stripped

    @field_validator("members")
    @classmethod
    def strip_members(cls, values: list[str]) -> list[str]:
        """Reject empty member names."""
        stripped_values = [value.strip() for value in values]
        if any(not value for value in stripped_values):
            raise ValueError("cluster members must not be empty")
        return stripped_values


round0_concept_adapter = TypeAdapter(Round0ConceptResponseModel)
round0_concept_schema = round0_concept_adapter.json_schema()
concept_clusters_adapter = TypeAdapter(list[ConceptClusterModel])
concept_clusters_schema = concept_clusters_adapter.json_schema()


def prompt_sha256(path: Path) -> str:
    """Return a stable prompt fingerprint."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chunk_items(items: list[object], size: int) -> list[list[object]]:
    """Split items into fixed size batches."""
    if size <= 0:
        raise ValueError("batch size must be positive")
    return [items[index : index + size] for index in range(0, len(items), size)]


def call_with_retry(operation: Callable[[], object], label: str, retry_callback: Callable[[dict[str, object]], None] | None = None) -> object:
    """Run one operation with exponential backoff."""
    attempts = config.round0_retry_attempts
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as error:
            if attempt >= attempts:
                raise
            sleep_seconds = min(config.round0_retry_max_seconds, config.round0_retry_base_seconds * (2 ** (attempt - 1)))
            if retry_callback:
                retry_callback({"event": "retry", "label": label, "attempt": attempt, "next_attempt": attempt + 1, "max_attempts": attempts, "sleep_seconds": sleep_seconds, "error": str(error)})
            time.sleep(sleep_seconds)
    raise RuntimeError(f"retry loop exited unexpectedly for {label}")


def normalize_concept(value: str) -> str:
    """Normalize concept strings for counting."""
    return " ".join(value.strip().lower().replace("_", " ").replace("-", " ").split())


def identifier_words(value: str) -> list[str]:
    """Return ASCII-ish words for stable LinkML identifiers."""
    normalized_value = value.replace("_", " ").replace("-", " ")
    return re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+", normalized_value)


def class_name(concept: str) -> str:
    """Convert a concept name into a stable LinkML class name."""
    words = identifier_words(concept)
    if not words:
        return "Thing"
    name = "".join(word[:1].upper() + word[1:] for word in words)
    if name[0].isdigit():
        name = "Class" + name
    return name


def slot_name(relation: str, subject_concept: str, object_concept: str, used_names: set[str]) -> str:
    """Convert a relation signature into a stable LinkML slot name."""
    words = identifier_words(slot_relation_label(relation, subject_concept, object_concept))
    base = "_".join(word.lower() for word in words) or "related_to"
    if base[0].isdigit():
        base = "slot_" + base
    if base not in used_names:
        return base
    subject_suffix = "_".join(word.lower() for word in identifier_words(subject_concept)) or "subject"
    object_suffix = "_".join(word.lower() for word in identifier_words(object_concept)) or "object"
    candidate = f"{base}__{subject_suffix}__{object_suffix}"
    suffix = 2
    while candidate in used_names:
        candidate = f"{base}__{subject_suffix}__{object_suffix}_{suffix}"
        suffix += 1
    return candidate


def slot_relation_label(relation: str, subject_concept: str, object_concept: str) -> str:
    """Rewrite obvious passive labels when the schema signature is agent to work."""
    agent_classes = {"person", "organization", "musicgroup"}
    work_classes = {"album", "book", "film", "play", "song", "televisionseries", "videogame", "work"}
    normalized_relation = normalize_concept(relation)
    normalized_subject = normalize_concept(subject_concept)
    normalized_object = normalize_concept(object_concept)
    if normalized_subject in agent_classes and normalized_object in work_classes:
        passive_rewrites = {
            "composed by": "composed",
            "directed by": "directed",
            "performed by": "performed",
            "produced by": "produced",
            "released by": "released",
            "written by": "wrote",
        }
        return passive_rewrites.get(normalized_relation, normalized_relation)
    return normalized_relation


def build_round0_prompt(passages: list[str]) -> str:
    """Build the conceptualization prompt for a small batch of passages."""
    template = config.round0_prompt_path.read_text(encoding="utf-8")
    blocks = [f"passage_index: {index}\n{text}" for index, text in enumerate(passages)]
    return f"{template}\n\nPassages:\n\n" + "\n\n".join(blocks)


def parse_round0_concepts(response_text: str) -> dict[str, list[dict[str, object]]]:
    """Parse conceptualization JSON into open concept rows."""
    stripped_text = response_text.strip()
    if stripped_text.startswith("```"):
        stripped_text = stripped_text.strip("`").removeprefix("json").strip()
    parsed = round0_concept_adapter.validate_json(stripped_text)
    return {
        "entity_concepts": [item.model_dump() for item in parsed.entity_concepts],
        "relation_concepts": [item.model_dump() for item in parsed.relation_concepts],
    }


def induce_concepts_for_batch(passages: list[str], model_call: Callable[[str], str] | None = None, retry_callback: Callable[[dict[str, object]], None] | None = None) -> dict[str, list[dict[str, object]]]:
    """Call the Round 0 model once for a small passage batch."""
    prompt = build_round0_prompt(passages)
    call = model_call or (lambda prompt_text: generate(model_id=config.round0_model_id, prompt=prompt_text, temperature=config.round0_temperature, thinking_budget=config.round0_thinking_budget, response_json_schema=round0_concept_schema, location=config.round0_vertex_location))
    return call_with_retry(lambda: parse_round0_concepts(call(prompt)), "round0 batch", retry_callback)  # type: ignore


def build_round0_checkpoint_payload(batch_results: dict[int, dict[str, list[dict[str, object]]]]) -> dict[str, object]:
    """Build a resumable Round 0 checkpoint payload."""
    return {
        "batch_results": {str(index): result for index, result in sorted(batch_results.items())},
        "num_batches_done": len(batch_results),
        "model_id": config.round0_model_id,
        "vertex_location": config.round0_vertex_location,
        "thinking_budget": config.round0_thinking_budget,
        "batch_size": config.round0_batch_size,
        "prompt_sha256": prompt_sha256(config.round0_prompt_path),
    }


def save_round0_checkpoint(batch_results: dict[int, dict[str, list[dict[str, object]]]], path: Path | None = None) -> None:
    """Write the conceptualization checkpoint."""
    checkpoint_path = path or config.round0_checkpoint_path
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(json.dumps(build_round0_checkpoint_payload(batch_results), indent=2), encoding="utf-8")


def load_round0_checkpoint(path: Path | None = None) -> dict[int, dict[str, list[dict[str, object]]]]:
    """Load compatible completed conceptualization batches."""
    checkpoint_path = path or config.round0_checkpoint_path
    if not checkpoint_path.exists():
        return {}
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if (
        payload.get("model_id") != config.round0_model_id
        or payload.get("vertex_location") != config.round0_vertex_location
        or payload.get("thinking_budget") != config.round0_thinking_budget
        or payload.get("batch_size") != config.round0_batch_size
        or payload.get("prompt_sha256") != prompt_sha256(config.round0_prompt_path)
    ):
        return {}
    return {int(index): result for index, result in dict(payload.get("batch_results", {})).items()}  # type: ignore


def conceptualize_corpus(model_call: Callable[[str], str] | None = None, progress_callback: Callable[[dict[str, object]], None] | None = None, max_workers: int | None = None, checkpoint_path: Path | None = None) -> list[dict[str, list[dict[str, object]]]]:
    """Run the open conceptualization pass over the full corpus pool."""
    pool, _ = load_corpus()
    passages = corpus_docs(pool)
    batches = chunk_items(list(passages), config.round0_batch_size)
    chosen_max_workers = max_workers or config.round0_max_workers
    batch_results = load_round0_checkpoint(checkpoint_path)
    pending = [(index, batch) for index, batch in enumerate(batches) if index not in batch_results]
    started = time.monotonic()
    if progress_callback:
        progress_callback({"event": "start", "batches_done": len(batch_results), "total_batches": len(batches), "passages_done": min(len(passages), len(batch_results) * config.round0_batch_size), "total_passages": len(passages), "pending_batches": len(pending), "max_workers": chosen_max_workers})

    def run_batch(batch_index: int, batch: list[object]) -> tuple[int, dict[str, list[dict[str, object]]]]:
        passages_for_batch = [str(item) for item in batch]
        return batch_index, induce_concepts_for_batch(passages_for_batch, model_call=model_call, retry_callback=progress_callback)

    if chosen_max_workers <= 1:
        for completed_count, (batch_index, batch) in enumerate(pending, start=1):
            result_index, result = run_batch(batch_index, batch)
            batch_results[result_index] = result
            save_round0_checkpoint(batch_results, checkpoint_path)
            if progress_callback:
                elapsed = time.monotonic() - started
                progress_callback({"event": "batch_done", "completed_batches": completed_count, "num_batches": len(pending), "batches_done": len(batch_results), "total_batches": len(batches), "passages_done": min(len(passages), len(batch_results) * config.round0_batch_size), "total_passages": len(passages), "elapsed_seconds": round(elapsed, 1)})
        return [batch_results[index] for index in sorted(batch_results)]

    with ThreadPoolExecutor(max_workers=chosen_max_workers) as executor:
        futures = {executor.submit(run_batch, batch_index, batch): batch_index for batch_index, batch in pending}
        for completed_count, future in enumerate(as_completed(futures), start=1):
            result_index, result = future.result()
            batch_results[result_index] = result
            save_round0_checkpoint(batch_results, checkpoint_path)
            if progress_callback:
                elapsed = time.monotonic() - started
                progress_callback({"event": "batch_done", "completed_batches": completed_count, "num_batches": len(pending), "batches_done": len(batch_results), "total_batches": len(batches), "passages_done": min(len(passages), len(batch_results) * config.round0_batch_size), "total_passages": len(passages), "elapsed_seconds": round(elapsed, 1)})
    return [batch_results[index] for index in sorted(batch_results)]


def aggregate_concepts(batch_results: list[dict[str, list[dict[str, object]]]]) -> dict[str, Counter]:
    """Aggregate open concepts into counted inventories."""
    entity_counter: Counter = Counter()
    relation_counter: Counter = Counter()
    for result in batch_results:
        for item in result["entity_concepts"]:
            entity_counter[normalize_concept(str(item["concept"]))] += 1
        for item in result["relation_concepts"]:
            signature = (
                normalize_concept(str(item["relation"])),
                normalize_concept(str(item["subject_concept"])),
                normalize_concept(str(item["object_concept"])),
            )
            relation_counter[signature] += 1
    return {"entity_concepts": entity_counter, "relation_concepts": relation_counter}


def inventory_to_jsonable(inventory: dict[str, Counter]) -> dict[str, object]:
    """Convert counters into an auditable JSON shape."""
    entities = {name: {"count": int(count)} for name, count in sorted(inventory["entity_concepts"].items())}
    relations = {
        " | ".join(signature): {"count": int(count), "relation": signature[0], "subject_concept": signature[1], "object_concept": signature[2]}
        for signature, count in sorted(inventory["relation_concepts"].items())
    }
    return {"entity_concepts": entities, "relation_concepts": relations}


def write_inventory(inventory: dict[str, Counter], path: Path) -> None:
    """Write one concept inventory for audit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(inventory_to_jsonable(inventory), indent=2), encoding="utf-8")


def build_consolidation_prompt(items: list[tuple[str, int]], kind: str) -> str:
    """Build a consolidation prompt for concept names and counts."""
    template = config.round0_consolidation_prompt_path.read_text(encoding="utf-8")
    payload = [{"name": name, "count": count} for name, count in items]
    return f"{template}\n\nConcept kind: {kind}\n\nConcepts:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"


def parse_concept_clusters(response_text: str, expected_names: set[str]) -> dict[str, str]:
    """Parse and validate consolidation clusters."""
    stripped_text = response_text.strip()
    if stripped_text.startswith("```"):
        stripped_text = stripped_text.strip("`").removeprefix("json").strip()
    parsed = concept_clusters_adapter.validate_json(stripped_text)
    canonical_by_member: dict[str, str] = {}
    for cluster in parsed:
        canonical = normalize_concept(cluster.canonical_name)
        for member in cluster.members:
            normalized_member = normalize_concept(member)
            if normalized_member in canonical_by_member:
                raise ValueError(f"duplicate consolidated concept member: {normalized_member}")
            canonical_by_member[normalized_member] = canonical
    missing = expected_names - set(canonical_by_member)
    extra = set(canonical_by_member) - expected_names
    if missing:
        raise ValueError(f"missing consolidated concept names: {sorted(missing)[:5]}")
    if extra:
        raise ValueError(f"unexpected consolidated concept names: {sorted(extra)[:5]}")
    return canonical_by_member


def consolidate_names(counter: Counter, kind: str, model_call: Callable[[str], str] | None = None, retry_callback: Callable[[dict[str, object]], None] | None = None) -> dict[str, str]:
    """Map each concept name to a canonical name."""
    names = sorted(str(name) for name in counter)
    if not names:
        return {}
    batches = chunk_items([(name, int(counter[name])) for name in names], config.round0_consolidation_batch_size)
    call = model_call or (lambda prompt_text: generate(model_id=config.round0_model_id, prompt=prompt_text, temperature=config.round0_temperature, thinking_budget=config.round0_thinking_budget, response_json_schema=concept_clusters_schema, location=config.round0_vertex_location))
    batch_maps: list[dict[str, str]] = []
    for batch_index, batch in enumerate(batches, start=1):
        typed_batch = [(str(name), int(count)) for name, count in batch]  # type: ignore
        expected = {name for name, _ in typed_batch}
        prompt = build_consolidation_prompt(typed_batch, kind)
        batch_maps.append(call_with_retry(lambda: parse_concept_clusters(call(prompt), expected), f"round0 {kind} consolidation {batch_index}", retry_callback))  # type: ignore
    first_pass = {member: canonical for mapping in batch_maps for member, canonical in mapping.items()}
    canonical_counts: Counter = Counter()
    for name, count in counter.items():
        canonical_counts[first_pass.get(str(name), str(name))] += int(count)
    if len(batches) <= 1:
        return first_pass
    second_map = consolidate_names(canonical_counts, f"{kind} reconciliation", model_call=model_call, retry_callback=retry_callback)
    return {member: second_map.get(canonical, canonical) for member, canonical in first_pass.items()}


def consolidate_inventory(inventory: dict[str, Counter], model_call: Callable[[str], str] | None = None, retry_callback: Callable[[dict[str, object]], None] | None = None) -> dict[str, Counter]:
    """Consolidate synonymous concepts before the frequency cut."""
    entity_canonical = consolidate_names(inventory["entity_concepts"], "entity", model_call=model_call, retry_callback=retry_callback)
    consolidated_entities: Counter = Counter()
    for concept, count in inventory["entity_concepts"].items():
        consolidated_entities[entity_canonical.get(str(concept), str(concept))] += int(count)
    relation_name_counts: Counter = Counter()
    for relation, _, _ in inventory["relation_concepts"]:
        relation_name_counts[relation] += 1
    relation_canonical = consolidate_names(relation_name_counts, "relation", model_call=model_call, retry_callback=retry_callback)
    consolidated_relations: Counter = Counter()
    for (relation, subject_concept, object_concept), count in inventory["relation_concepts"].items():
        canonical_signature = (
            relation_canonical.get(relation, relation),
            entity_canonical.get(subject_concept, subject_concept),
            entity_canonical.get(object_concept, object_concept),
        )
        consolidated_relations[canonical_signature] += int(count)
    return {"entity_concepts": consolidated_entities, "relation_concepts": consolidated_relations}


def reduce_to_schema_set(inventory: dict[str, Counter], num_entity_classes: int, num_relation_types: int) -> dict[str, list[object]]:
    """Reduce consolidated inventories to the frozen pilot size."""
    if num_entity_classes <= 0 or num_relation_types <= 0:
        raise ValueError("round 0 target sizes are pilot values and must be set before the build")
    ranked_entities = sorted(inventory["entity_concepts"].items(), key=lambda pair: (-pair[1], pair[0]))
    entity_classes = [concept for concept, _ in ranked_entities[:num_entity_classes]]
    kept = set(entity_classes)
    ranked_relations = sorted(inventory["relation_concepts"].items(), key=lambda pair: (-pair[1], pair[0]))
    relation_types = [signature for signature, _ in ranked_relations if signature[1] in kept and signature[2] in kept][:num_relation_types]
    return {"entity_classes": entity_classes, "relation_types": relation_types}


def emit_linkml_schema(schema_set: dict[str, list[object]]) -> dict[str, object]:
    """Emit the Round 0 LinkML schema as a JSON-compatible YAML payload."""
    classes: dict[str, dict[str, object]] = {}
    concept_to_class: dict[str, str] = {}
    for concept in [str(item) for item in schema_set["entity_classes"]]:
        name = class_name(concept)
        concept_to_class[concept] = name
        classes.setdefault(name, {"description": f"Round 0 class induced from corpus concept: {concept}"})
    slots: dict[str, dict[str, object]] = {}
    used_slot_names: set[str] = set()
    for relation, subject_concept, object_concept in schema_set["relation_types"]:  # type: ignore
        subject_class = concept_to_class.get(str(subject_concept), class_name(str(subject_concept)))
        object_class = concept_to_class.get(str(object_concept), class_name(str(object_concept)))
        name = slot_name(str(relation), str(subject_concept), str(object_concept), used_slot_names)
        used_slot_names.add(name)
        relation_label = slot_relation_label(str(relation), str(subject_concept), str(object_concept))
        slots[name] = {
            "description": f"Round 0 relation induced from corpus concept: {relation_label}",
            "domain": subject_class,
            "range": object_class,
        }
    return {
        "id": "https://example.org/schema-loop-graphrag/round0",
        "name": "round0_schema",
        "default_range": "string",
        "classes": dict(sorted(classes.items())),
        "slots": dict(sorted(slots.items())),
    }


def validate_round0_schema(path: Path | None = None) -> None:
    """Validate that the frozen LinkML schema loads and relation endpoints resolve."""
    schema_path = path or config.round0_schema_path
    view = SchemaView(str(schema_path))
    class_names = set(view.all_classes())
    default_range = getattr(view.schema, "default_range", None)
    for slot_name, slot in view.all_slots().items():
        if slot.domain is not None and slot.domain not in class_names:
            raise ValueError(f"relation {slot_name} has an unknown domain class {slot.domain}")
        if slot.range is not None and slot.range not in class_names and slot.range != default_range:
            raise ValueError(f"relation {slot_name} has an unknown range class {slot.range}")


def build_round0_choices(open_inventory: dict[str, Counter], consolidated_inventory: dict[str, Counter], schema_payload: dict[str, object]) -> dict[str, object]:
    """Build the Round 0 choices metadata."""
    classes = dict(schema_payload.get("classes", {}))
    slots = dict(schema_payload.get("slots", {}))
    return {
        "model_id": config.round0_model_id,
        "vertex_location": config.round0_vertex_location,
        "temperature": config.round0_temperature,
        "thinking_budget": config.round0_thinking_budget,
        "structured_output": "Pydantic JSON schema passed to Vertex response_json_schema",
        "target_entity_classes": config.round0_target_entity_classes,
        "target_relation_types": config.round0_target_relation_types,
        "num_entity_classes_emitted": len(classes),
        "num_relation_types_emitted": len(slots),
        "num_open_entity_concepts": len(open_inventory["entity_concepts"]),
        "num_open_relation_signatures": len(open_inventory["relation_concepts"]),
        "num_consolidated_entity_concepts": len(consolidated_inventory["entity_concepts"]),
        "num_consolidated_relation_signatures": len(consolidated_inventory["relation_concepts"]),
        "selection_rule": "consolidate synonyms before the frequency cut, then keep top entity concepts and relation signatures whose endpoints survive",
        "size_source": "pilot values frozen in config",
        "prompt_path": str(config.round0_prompt_path.relative_to(config.root)),
        "prompt_sha256": prompt_sha256(config.round0_prompt_path),
        "consolidation_prompt_path": str(config.round0_consolidation_prompt_path.relative_to(config.root)),
        "consolidation_prompt_sha256": prompt_sha256(config.round0_consolidation_prompt_path),
        "corpus_source": "full corpus passage pool, gold and distractor, corpus only",
        "batch_size": config.round0_batch_size,
        "max_workers": config.round0_max_workers,
        "consolidation_batch_size": config.round0_consolidation_batch_size,
    }


def freeze_round0_schema(schema_payload: dict[str, object], open_inventory: dict[str, Counter], consolidated_inventory: dict[str, Counter]) -> None:
    """Write the frozen LinkML schema and metadata."""
    config.round0_schema_path.parent.mkdir(parents=True, exist_ok=True)
    config.round0_schema_path.write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")
    config.round0_choices_path.write_text(json.dumps(build_round0_choices(open_inventory, consolidated_inventory, schema_payload), indent=2), encoding="utf-8")
    write_inventory(open_inventory, config.round0_open_inventory_path)
    write_inventory(consolidated_inventory, config.round0_consolidated_inventory_path)
    validate_round0_schema(config.round0_schema_path)


def load_round0_schema() -> SchemaView:
    """Load the frozen Round 0 schema as the loop starting point."""
    return SchemaView(str(config.round0_schema_path))


def build_round0(model_call: Callable[[str], str] | None = None, progress_callback: Callable[[dict[str, object]], None] | None = None, max_workers: int | None = None) -> dict[str, object]:
    """Build and freeze the Round 0 schema in one plain pass."""
    batch_results = conceptualize_corpus(model_call=model_call, progress_callback=progress_callback, max_workers=max_workers)
    open_inventory = aggregate_concepts(batch_results)
    write_inventory(open_inventory, config.round0_open_inventory_path)
    consolidated_inventory = consolidate_inventory(open_inventory, model_call=model_call, retry_callback=progress_callback)
    write_inventory(consolidated_inventory, config.round0_consolidated_inventory_path)
    schema_set = reduce_to_schema_set(consolidated_inventory, config.round0_target_entity_classes, config.round0_target_relation_types)
    schema_payload = emit_linkml_schema(schema_set)
    freeze_round0_schema(schema_payload, open_inventory, consolidated_inventory)
    return build_round0_choices(open_inventory, consolidated_inventory, schema_payload)
