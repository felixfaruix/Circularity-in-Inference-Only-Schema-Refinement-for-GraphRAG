# Judges whether retrieved passages hold enough evidence to answer a failed question. See docs/main.md sections 3.4, 3.5, and 3.7.
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

import config
from llm.vertex_client import generate
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, TypeAdapter, field_validator


class SufficiencyVerdictModel(BaseModel):
    """Structured output contract for one sufficiency judgment."""

    model_config = ConfigDict(extra="forbid")

    sufficient: StrictBool
    reason: StrictStr = Field(min_length=1)

    @field_validator("reason")
    @classmethod
    def strip_non_empty_text(cls, value: str) -> str:
        """Reject an empty reason while preserving the model's wording."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be empty")
        return stripped


sufficiency_verdict_adapter = TypeAdapter(SufficiencyVerdictModel)
sufficiency_verdict_schema = sufficiency_verdict_adapter.json_schema()


def sufficiency_prompt_sha256() -> str:
    """Return a stable fingerprint for the active sufficiency prompt."""
    return hashlib.sha256(config.sufficiency_prompt_path.read_bytes()).hexdigest()


def build_sufficiency_prompt(question: str, passages: list[str]) -> str:
    """Fill the frozen prompt with the question and retrieved passages, gold free."""
    template = config.sufficiency_prompt_path.read_text(encoding="utf-8")
    context = "\n\n".join(f"Passage {index + 1}:\n{passage}" for index, passage in enumerate(passages))
    return template.format(question=question, passages=context)


def call_sufficiency(prompt: str, model_call: Callable[[str], str] | None = None) -> str:
    """Run the pinned sufficiency judge once and return its raw JSON text."""
    call = model_call or (
        lambda prompt_text: generate(
            model_id=config.sufficiency_model_id,
            prompt=prompt_text,
            temperature=config.sufficiency_temperature,
            response_json_schema=sufficiency_verdict_schema,
            location=config.sufficiency_vertex_location,
        )
    )
    return call(prompt)


def parse_sufficiency_verdict(response_text: str) -> dict[str, object]:
    """Parse raw structured output into the sufficient flag and audit reason."""
    stripped_text = response_text.strip()
    if stripped_text.startswith("```"):
        stripped_text = stripped_text.strip("`").removeprefix("json").strip()
    return sufficiency_verdict_adapter.validate_json(stripped_text).model_dump()


def judge_sufficiency(
    question_id: str,
    question: str,
    passages: list[str],
    passage_ids: list[str],
    model_call: Callable[[str], str] | None = None,
) -> dict[str, object]:
    """Judge evidence sufficiency for one failed question and return the routing label."""
    prompt = build_sufficiency_prompt(question, passages)
    verdict = parse_sufficiency_verdict(call_sufficiency(prompt, model_call=model_call))
    sufficient = bool(verdict["sufficient"])
    return {
        "question_id": question_id,
        "question": question,
        "passage_ids": list(passage_ids),
        "sufficient": sufficient,
        "reason": verdict["reason"],
        "routing_label": "generation_failure" if sufficient else "eligible_for_refinement",
        "model_id": config.sufficiency_model_id,
        "prompt_sha256": sufficiency_prompt_sha256(),
    }


def store_verdicts(verdicts: dict[str, dict[str, object]], iteration_label: str) -> None:
    """Write per iteration sufficiency verdicts under runs."""
    config.sufficiency_runs_dir.mkdir(parents=True, exist_ok=True)
    config.sufficiency_verdicts_path(iteration_label).write_text(json.dumps(verdicts, indent=2), encoding="utf-8")


def load_verdicts(iteration_label: str) -> dict[str, dict[str, object]]:
    """Load per iteration sufficiency verdicts keyed by question id."""
    return {str(key): dict(value) for key, value in json.loads(config.sufficiency_verdicts_path(iteration_label).read_text(encoding="utf-8")).items()}


# OUTSIDE THE LOOP. Gold using helper for measurement cross checks only.
def gold_paragraphs_retrieved(gold_passage_ids: list[str], top_five_passage_ids: list[str]) -> bool:
    """Return whether every gold supporting passage reached the top five."""
    return bool(gold_passage_ids) and set(gold_passage_ids).issubset(set(top_five_passage_ids))
