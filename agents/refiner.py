# Proposes forward-looking schema edits from visible failure clusters. See docs/main.md sections 3.3, 3.5, and 3.7.
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from enum import Enum

import config
from linkml_runtime.utils.schemaview import SchemaView
from llm.vertex_client import generate
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, TypeAdapter, ValidationError, field_validator
from schema.linkml_schema import render_schema_for_prompt

class EditKind(str, Enum):
    """The five schema edit kinds allowed by the thesis."""

    add_entity_class = "add_entity_class"
    add_relation_type = "add_relation_type"
    generalize_entity_class = "generalize_entity_class"
    generalize_relation_signature = "generalize_relation_signature"
    merge_entity_classes = "merge_entity_classes"

class EditProposalBase(BaseModel):
    """Base class with strict string cleanup for Refiner proposals."""

    model_config = ConfigDict(extra="forbid")

    @field_validator("entity_class", "parent_class", "subject_type", "relation", "object_type", "source_class", "target_class", check_fields=False)
    @classmethod
    def strip_text(cls, value: str | None) -> str | None:
        """Strip strings and reject empty strings."""
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be empty")
        return value


class AddEntityClassProposal(EditProposalBase):
    edit_kind: Literal["add_entity_class"]
    entity_class: StrictStr
    parent_class: StrictStr | None = None


class AddRelationTypeProposal(EditProposalBase):
    edit_kind: Literal["add_relation_type"]
    subject_type: StrictStr
    relation: StrictStr
    object_type: StrictStr


class GeneralizeEntityClassProposal(EditProposalBase):
    edit_kind: Literal["generalize_entity_class"]
    entity_class: StrictStr
    parent_class: StrictStr


class GeneralizeRelationSignatureProposal(EditProposalBase):
    edit_kind: Literal["generalize_relation_signature"]
    relation: StrictStr
    subject_type: StrictStr
    object_type: StrictStr


class MergeEntityClassesProposal(EditProposalBase):
    edit_kind: Literal["merge_entity_classes"]
    source_class: StrictStr
    target_class: StrictStr


EditProposal = Annotated[
    AddEntityClassProposal
    | AddRelationTypeProposal
    | GeneralizeEntityClassProposal
    | GeneralizeRelationSignatureProposal
    | MergeEntityClassesProposal,
    Field(discriminator="edit_kind"),
]


edit_proposal_adapter = TypeAdapter(list[EditProposal])
edit_proposal_schema = edit_proposal_adapter.json_schema()


class RefinerResponseError(RuntimeError):
    """Raised when a Refiner response cannot be parsed, while preserving raw text."""

    def __init__(self, message: str, raw_response: str) -> None:
        super().__init__(message)
        self.raw_response = raw_response


def refiner_prompt_sha256() -> str:
    """Return a stable fingerprint for the active Refiner prompt."""
    return hashlib.sha256(config.refiner_prompt_path.read_bytes()).hexdigest()


def build_refiner_prompt(cluster: dict[str, object], bundles: dict[str, dict[str, object]], schema_text: str) -> str:
    """Fill the frozen prompt with a cluster, visible bundles, and schema text."""
    template = config.refiner_prompt_path.read_text(encoding="utf-8")
    compact_cluster = compact_cluster_for_prompt(cluster)
    scoped_bundles = {
        question_id: bundles[question_id]
        for question_id in compact_cluster.get("question_ids", [])
        if question_id in bundles
    }
    return template.format(
        cluster=json.dumps(compact_cluster, ensure_ascii=False, indent=2),
        bundles=json.dumps(scoped_bundles, ensure_ascii=False, indent=2),
        schema=schema_text,
    )


def compact_cluster_for_prompt(cluster: dict[str, object]) -> dict[str, object]:
    """Keep support metadata while limiting evidence examples sent to the model."""
    question_ids = [str(question_id) for question_id in cluster.get("question_ids", [])]
    signals = list(cluster.get("signals", [])) if isinstance(cluster.get("signals", []), list) else []
    max_examples = max(1, config.refiner_max_cluster_examples)
    return {
        "failure_shape": cluster.get("failure_shape"),
        "answer_focus": cluster.get("answer_focus"),
        "hop_pattern": cluster.get("hop_pattern"),
        "cluster_label": cluster.get("cluster_label"),
        "support": cluster.get("support", len(question_ids)),
        "question_ids": question_ids[:max_examples],
        "omitted_question_count": max(0, len(question_ids) - max_examples),
        "signals": signals[:max_examples],
    }


def call_refiner(prompt: str, model_call: Callable[[str], str] | None = None) -> str:
    """Run the pinned Refiner once and return raw JSON text."""
    call = model_call or (
        lambda prompt_text: generate(
            model_id=config.refiner_model_id,
            prompt=prompt_text,
            temperature=config.refiner_temperature,
            thinking_budget=config.refiner_thinking_budget,
            response_json_schema=edit_proposal_schema,
            location=config.refiner_vertex_location,
            retry_attempts=config.refiner_retry_attempts,
            request_timeout_seconds=config.refiner_request_timeout_seconds,
        )
    )
    return call(prompt)


def parse_edit_proposals(response_text: str) -> list[dict[str, object]]:
    """Parse raw structured output into edit proposal dicts."""
    proposals, _ = parse_edit_proposals_with_invalid(response_text)
    return proposals


def parse_edit_proposals_with_invalid(response_text: str) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Parse raw structured output and return valid proposals plus dropped records."""
    stripped_text = response_text.strip()
    if stripped_text.startswith("```"):
        stripped_text = stripped_text.strip("`").removeprefix("json").strip()
    payload = json.loads(stripped_text)
    if not isinstance(payload, list):
        raise ValueError("Refiner response must be a JSON list")
    proposals = []
    invalid = []
    for item in payload:
        try:
            proposals.append(TypeAdapter(EditProposal).validate_python(item).model_dump(mode="json"))
        except ValidationError as error:
            invalid.append({"item": item, "error": str(error)})
    return proposals, invalid


def propose_edits(
    cluster: dict[str, object],
    bundles: dict[str, dict[str, object]],
    schema_view: SchemaView,
    model_call: Callable[[str], str] | None = None,) -> list[dict[str, object]]:
    """Propose schema edits for one forwarded cluster."""
    proposals, _, _ = propose_edits_with_audit(cluster, bundles, schema_view, model_call=model_call)
    return proposals


def propose_edits_with_audit(
    cluster: dict[str, object],
    bundles: dict[str, dict[str, object]],
    schema_view: SchemaView,
    model_call: Callable[[str], str] | None = None,
) -> tuple[list[dict[str, object]], str, list[dict[str, object]]]:
    """Propose schema edits and expose raw response details for audit."""
    prompt = build_refiner_prompt(cluster, bundles, render_schema_for_prompt(schema_view))
    raw_response = call_refiner(prompt, model_call=model_call)
    try:
        proposals, invalid = parse_edit_proposals_with_invalid(raw_response)
    except Exception as error:
        raise RefinerResponseError(str(error), raw_response) from error
    enriched = [
        {
            **proposal,
            "cluster_failure_shape": cluster.get("failure_shape"),
            "cluster_answer_focus": cluster.get("answer_focus"),
            "cluster_hop_pattern": cluster.get("hop_pattern"),
            "cluster_label": cluster.get("cluster_label"),
            "question_ids": list(cluster.get("question_ids", [])), # type: ignore
            "model_id": config.refiner_model_id,
            "prompt_sha256": refiner_prompt_sha256(),
        }
        for proposal in proposals
    ]
    return enriched, raw_response, invalid
