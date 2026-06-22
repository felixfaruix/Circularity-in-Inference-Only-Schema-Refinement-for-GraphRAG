# Groups eligible failures without proposing schema edits. See docs/main.md sections 3.3, 3.5, 3.7, and 3.13.
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from enum import Enum

import config
from llm.vertex_client import generate
from pydantic import BaseModel, ConfigDict, Field, StrictStr, TypeAdapter, field_validator


class FailureShape(str, Enum):
    """Neutral failure-shape labels for grouping, not schema-edit suggestions."""

    person_attribute = "person_attribute"
    work_attribute = "work_attribute"
    creator_or_contributor = "creator_or_contributor"
    award_or_event = "award_or_event"
    location_or_origin = "location_or_origin"
    organization_or_affiliation = "organization_or_affiliation"
    role_or_description = "role_or_description"
    other_visible_failure = "other_visible_failure"


class AnswerFocus(str, Enum):
    """Question answer shape used only for grouping failures."""

    date = "date"
    place = "place"
    country_or_nationality = "country_or_nationality"
    person = "person"
    organization = "organization"
    work = "work"
    award_or_event = "award_or_event"
    role_or_description = "role_or_description"
    other = "other"


class HopPattern(str, Enum):
    """Broad multi-hop pattern label used only for batching similar failures."""

    attribute_of_intermediate = "attribute_of_intermediate"
    creator_or_work_lookup = "creator_or_work_lookup"
    affiliation_or_membership = "affiliation_or_membership"
    award_or_event_lookup = "award_or_event_lookup"
    other = "other"


class CoverageSignalModel(BaseModel):
    """Structured output contract for one neutral grouping signal."""

    model_config = ConfigDict(extra="forbid")

    failure_shape: FailureShape
    answer_focus: AnswerFocus
    hop_pattern: HopPattern
    cluster_label: StrictStr = Field(min_length=1)

    @field_validator("cluster_label")
    @classmethod
    def strip_cluster_label(cls, value: str) -> str:
        """Reject empty labels and disallow edit-like schema names."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be empty")
        forbidden_fragments = [
            "add_",
            "missing_",
            "relation",
            "entity",
            "class",
            "schema",
            "type",
            "slot",
            "domain",
            "range",
            "evidence",
            "cause",
        ]
        lowered = stripped.lower()
        if any(fragment in lowered for fragment in forbidden_fragments):
            raise ValueError("cluster_label must not contain schema-edit language")
        return stripped


coverage_signal_adapter = TypeAdapter(list[CoverageSignalModel])
coverage_signal_schema = coverage_signal_adapter.json_schema()


def coverage_critic_prompt_sha256() -> str:
    """Return a stable fingerprint for the active Critic prompt."""
    return hashlib.sha256(config.coverage_critic_prompt_path.read_bytes()).hexdigest()


def build_critic_prompt(question: str, subgraph: list[list[str]], passages: list[str]) -> str:
    """Fill the frozen prompt with visible failed-question context."""
    template = config.coverage_critic_prompt_path.read_text(encoding="utf-8")
    passage_text = "\n\n".join(f"Passage {index + 1}:\n{passage}" for index, passage in enumerate(passages))
    triples = []
    for triple in subgraph:
        if len(triple) == 3:
            triples.append(f"({triple[0]}, {triple[1]}, {triple[2]})")
    subgraph_text = "\n".join(triples) if triples else "none"
    return template.format(question=question, subgraph=subgraph_text, passages=passage_text)


def call_coverage_critic(prompt: str, model_call: Callable[[str], str] | None = None) -> str:
    """Run the pinned Critic once and return raw JSON text."""
    call = model_call or (
        lambda prompt_text: generate(
            model_id=config.coverage_critic_model_id,
            prompt=prompt_text,
            temperature=config.coverage_critic_temperature,
            response_json_schema=coverage_signal_schema,
            location=config.coverage_critic_vertex_location,
            retry_attempts=config.coverage_critic_retry_attempts,
            request_timeout_seconds=config.coverage_critic_request_timeout_seconds,
        )
    )
    return call(prompt)


def parse_coverage_signals(response_text: str) -> list[dict[str, object]]:
    """Parse raw structured output into gap records."""
    stripped_text = response_text.strip()
    if stripped_text.startswith("```"):
        stripped_text = stripped_text.strip("`").removeprefix("json").strip()
    return [signal.model_dump(mode="json") for signal in coverage_signal_adapter.validate_json(stripped_text)]


def name_gaps(
    question_id: str,
    question: str,
    subgraph: list[list[str]],
    passages: list[str],
    model_call: Callable[[str], str] | None = None,
) -> list[dict[str, object]]:
    """Assign neutral grouping signals for one eligible failed question."""
    prompt = build_critic_prompt(question, subgraph, passages)
    signals = parse_coverage_signals(call_coverage_critic(prompt, model_call=model_call))
    return [
        {
            **signal,
            "question_id": question_id,
            "model_id": config.coverage_critic_model_id,
            "prompt_sha256": coverage_critic_prompt_sha256(),
        }
        for signal in signals
    ]


def cluster_key(signal: dict[str, object]) -> tuple[str, ...]:
    """Return the code-side cluster key for one neutral signal."""
    return (
        str(signal["failure_shape"]),
        str(signal["answer_focus"]),
        str(signal["hop_pattern"]),
        str(signal["cluster_label"]).strip().lower(),
    )


def cluster_and_gate(signal_records: list[dict[str, object]], support_threshold: int) -> list[dict[str, object]]:
    """Cluster neutral signal records in code and forward clusters at or above threshold."""
    clusters: dict[tuple[str, ...], dict[str, object]] = {}
    for signal in signal_records:
        key = cluster_key(signal)
        bucket = clusters.setdefault(
            key,
            {
                "failure_shape": signal["failure_shape"],
                "answer_focus": signal["answer_focus"],
                "hop_pattern": signal["hop_pattern"],
                "cluster_label": signal["cluster_label"],
                "question_ids": set(),
                "signals": [],
            },
        )
        bucket["question_ids"].add(str(signal["question_id"]))  # type: ignore[union-attr]
        bucket["signals"].append(signal)  # type: ignore[union-attr]
    forwarded = []
    for bucket in clusters.values():
        question_ids = sorted(bucket["question_ids"])  # type: ignore[arg-type]
        support = len(question_ids)
        if support >= support_threshold:
            forwarded.append(
                {
                    "failure_shape": bucket["failure_shape"],
                    "answer_focus": bucket["answer_focus"],
                    "hop_pattern": bucket["hop_pattern"],
                    "cluster_label": bucket["cluster_label"],
                    "support": support,
                    "question_ids": question_ids,
                    "signals": bucket["signals"],
                }
            )
    return forwarded


def store_signals(signals_by_question: dict[str, list[dict[str, object]]], iteration_label: str) -> None:
    """Write per iteration neutral signal records under runs."""
    config.coverage_critic_runs_dir.mkdir(parents=True, exist_ok=True)
    config.coverage_critic_signals_path(iteration_label).write_text(json.dumps(signals_by_question, indent=2), encoding="utf-8")


def load_signals(iteration_label: str) -> dict[str, list[dict[str, object]]]:
    """Load per iteration neutral signal records keyed by question id."""
    return {str(key): list(value) for key, value in json.loads(config.coverage_critic_signals_path(iteration_label).read_text(encoding="utf-8")).items()}


def store_errors(errors_by_question: dict[str, dict[str, object]], iteration_label: str) -> None:
    """Write per iteration failed Critic calls under runs."""
    config.coverage_critic_runs_dir.mkdir(parents=True, exist_ok=True)
    config.coverage_critic_errors_path(iteration_label).write_text(json.dumps(errors_by_question, indent=2), encoding="utf-8")


def load_errors(iteration_label: str) -> dict[str, dict[str, object]]:
    """Load per iteration failed Critic calls keyed by question id."""
    if not config.coverage_critic_errors_path(iteration_label).exists():
        return {}
    return {str(key): dict(value) for key, value in json.loads(config.coverage_critic_errors_path(iteration_label).read_text(encoding="utf-8")).items()}


def store_clusters(clusters: list[dict[str, object]], iteration_label: str) -> None:
    """Write per iteration forwarded clusters under runs."""
    config.coverage_critic_runs_dir.mkdir(parents=True, exist_ok=True)
    config.coverage_critic_clusters_path(iteration_label).write_text(json.dumps(clusters, indent=2), encoding="utf-8")


def load_clusters(iteration_label: str) -> list[dict[str, object]]:
    """Load per iteration forwarded clusters."""
    return list(json.loads(config.coverage_critic_clusters_path(iteration_label).read_text(encoding="utf-8")))
