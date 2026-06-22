# Validates proposed schema edits before apply. See docs/main.md sections 3.3, 3.5, and 3.7.
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
from collections.abc import Callable

import config
from linkml_runtime.utils.schemaview import SchemaView
from llm.vertex_client import generate
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, TypeAdapter, field_validator
from schema.linkml_schema import apply_edit, render_schema_for_prompt, serialize_schema, validate_schema


class NearDuplicateVerdictModel(BaseModel):
    """Structured output contract for one near duplicate screen."""

    model_config = ConfigDict(extra="forbid")

    near_duplicate: StrictBool
    reason: StrictStr = Field(min_length=1)

    @field_validator("reason")
    @classmethod
    def strip_non_empty_text(cls, value: str) -> str:
        """Reject an empty reason while preserving the model wording."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be empty")
        return stripped


near_duplicate_adapter = TypeAdapter(NearDuplicateVerdictModel)
near_duplicate_schema = near_duplicate_adapter.json_schema()


def validator_prompt_sha256() -> str:
    """Return a stable fingerprint for the active Validator prompt."""
    return hashlib.sha256(config.validator_prompt_path.read_bytes()).hexdigest()


def check_linkml_validity(proposal: dict[str, object], view: SchemaView) -> tuple[bool, str | None]:
    """Return whether a proposal leaves a copied schema well formed."""
    trial = SchemaView(copy.deepcopy(view.schema))
    try:
        apply_edit(trial, proposal)
    except Exception as error:
        return False, str(error)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = f"{tmpdir}/schema.yaml"
        serialize_schema(trial, path)
        try:
            validate_schema(path)
        except ValueError as error:
            return False, str(error)
    return True, None


def build_validator_prompt(proposal: dict[str, object], view: SchemaView) -> str:
    """Build the near duplicate screen prompt for one addition proposal."""
    template = config.validator_prompt_path.read_text(encoding="utf-8")
    return template.format(
        proposal=json.dumps(proposal, ensure_ascii=False, indent=2),
        schema=render_schema_for_prompt(view),
    )


def parse_near_duplicate_verdict(response_text: str) -> dict[str, object]:
    """Parse raw structured output from the duplicate screen."""
    stripped_text = response_text.strip()
    if stripped_text.startswith("```"):
        stripped_text = stripped_text.strip("`").removeprefix("json").strip()
    return near_duplicate_adapter.validate_json(stripped_text).model_dump()


def screen_near_duplicate(proposal: dict[str, object], view: SchemaView, model_call: Callable[[str], str] | None = None) -> tuple[bool, str]:
    """Run the model near duplicate screen for an addition proposal."""
    prompt = build_validator_prompt(proposal, view)
    call = model_call or (
        lambda prompt_text: generate(
            model_id=config.validator_model_id,
            prompt=prompt_text,
            temperature=config.validator_temperature,
            response_json_schema=near_duplicate_schema,
            location=config.validator_vertex_location,
        )
    )
    verdict = parse_near_duplicate_verdict(call(prompt))
    return bool(verdict["near_duplicate"]), str(verdict["reason"])


def validate_proposal(proposal: dict[str, object], view: SchemaView, model_call: Callable[[str], str] | None = None) -> dict[str, object]:
    """Return an accept or reject decision for one proposal without mutating the schema."""
    valid, detail = check_linkml_validity(proposal, view)
    if not valid:
        return {"edit_kind": proposal.get("edit_kind"), "accepted": False, "reason": "invalid", "detail": detail, "prompt_sha256": None}
    if str(proposal.get("edit_kind")) in {"add_entity_class", "add_relation_type"}:
        duplicate, duplicate_reason = screen_near_duplicate(proposal, view, model_call=model_call)
        if duplicate:
            return {"edit_kind": proposal.get("edit_kind"), "accepted": False, "reason": "near_duplicate", "detail": duplicate_reason, "prompt_sha256": validator_prompt_sha256()}
    return {"edit_kind": proposal.get("edit_kind"), "accepted": True, "reason": None, "detail": None, "prompt_sha256": validator_prompt_sha256()}
