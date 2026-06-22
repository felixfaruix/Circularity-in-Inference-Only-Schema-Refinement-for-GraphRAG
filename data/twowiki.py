# Reads local 2Wiki json files and returns validated question records.
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TwoWikiRecord:
    id: str
    question: str
    answer: str
    qtype: str
    yes_no: bool
    supporting_facts: list[tuple[str, int]]
    context: list[tuple[str, list[str]]]
    evidences: list[tuple[str, str, str]]
    gold_titles: set[str]


required_keys = {"_id", "type", "question", "context", "supporting_facts", "evidences", "answer"}
valid_qtypes = {"compositional", "comparison", "bridge_comparison", "inference"}

expected_split_counts = {
    "train": {
        "num_questions": 167454,
        "type_counts": {"compositional": 76481, "comparison": 51963, "bridge_comparison": 34631, "inference": 4379},
        "yes_no_count": 57559,
    },
    "dev": {
        "num_questions": 12576,
        "type_counts": {"compositional": 5236, "comparison": 3040, "bridge_comparison": 2751, "inference": 1549},
        "yes_no_count": 1295,
    },
}


def verify_supporting_facts(record_id: str, supporting_facts: list[tuple[str, int]], context: list[tuple[str, list[str]]]) -> None:
    sentences_by_title = {title: sentences for title, sentences in context}
    for title, sentence_index in supporting_facts:
        if title not in sentences_by_title:
            raise ValueError(f"record {record_id}: gold title {title} is not in the context pool")
        if not 0 <= sentence_index < len(sentences_by_title[title]):
            raise ValueError(f"record {record_id}: sentence index {sentence_index} is out of range for {title}")


def build_record(item: dict[str, object]) -> TwoWikiRecord:
    missing_keys = required_keys - item.keys()
    if missing_keys:
        raise ValueError(f"record {item.get('_id')}: missing keys {sorted(missing_keys)}")

    record_id = _read_string(item, "_id")
    qtype = _read_string(item, "type")
    if qtype not in valid_qtypes:
        raise ValueError(f"record {record_id}: invalid question type {qtype}")

    context = _read_context(record_id, item["context"])
    supporting_facts = _read_supporting_facts(record_id, item["supporting_facts"])
    evidences = _read_evidences(record_id, item["evidences"])
    verify_supporting_facts(record_id, supporting_facts, context)

    answer = _read_string(item, "answer")
    return TwoWikiRecord(
        id=record_id,
        question=_read_string(item, "question"),
        answer=answer,
        qtype=qtype,
        yes_no=answer.strip().lower() in {"yes", "no"},
        supporting_facts=supporting_facts,
        context=context,
        evidences=evidences,
        gold_titles={title for title, _ in supporting_facts},
    )


def load_records(path: Path | str) -> list[TwoWikiRecord]:
    with open(path, "r", encoding="utf-8") as handle:
        raw_records = json.load(handle)
    if not isinstance(raw_records, list):
        raise ValueError(f"{path} must contain a json array")
    return [build_record(item) for item in raw_records]


def split_passages(record: TwoWikiRecord) -> tuple[list[tuple[str, list[str]]], list[tuple[str, list[str]]]]:
    gold_passages = [(title, sentences) for title, sentences in record.context if title in record.gold_titles]
    distractor_passages = [(title, sentences) for title, sentences in record.context if title not in record.gold_titles]
    return gold_passages, distractor_passages


def count_records(records: list[TwoWikiRecord]) -> dict[str, object]:
    return {
        "num_questions": len(records),
        "type_counts": dict(Counter(record.qtype for record in records)),
        "yes_no_count": sum(1 for record in records if record.yes_no),
    }


def _read_string(item: dict[str, object], key: str) -> str:
    value = item[key]
    if not isinstance(value, str):
        raise ValueError(f"record {item.get('_id')}: {key} must be a string")
    return value


def _read_context(record_id: str, raw_context: object) -> list[tuple[str, list[str]]]:
    if not isinstance(raw_context, list):
        raise ValueError(f"record {record_id}: context must be a list")
    context: list[tuple[str, list[str]]] = []
    for passage in raw_context:
        if not isinstance(passage, list | tuple) or len(passage) != 2:
            raise ValueError(f"record {record_id}: context passage must have title and sentences")
        title, raw_sentences = passage
        if not isinstance(title, str) or not isinstance(raw_sentences, list) or not all(isinstance(sentence, str) for sentence in raw_sentences):
            raise ValueError(f"record {record_id}: context passage has invalid values")
        context.append((title, list(raw_sentences)))
    return context


def _read_supporting_facts(record_id: str, raw_supporting_facts: object) -> list[tuple[str, int]]:
    if not isinstance(raw_supporting_facts, list):
        raise ValueError(f"record {record_id}: supporting_facts must be a list")
    supporting_facts: list[tuple[str, int]] = []
    for supporting_fact in raw_supporting_facts:
        if not isinstance(supporting_fact, list | tuple) or len(supporting_fact) != 2:
            raise ValueError(f"record {record_id}: supporting fact must have title and sentence index")
        title, sentence_index = supporting_fact
        if not isinstance(title, str) or not isinstance(sentence_index, int):
            raise ValueError(f"record {record_id}: supporting fact has invalid values")
        supporting_facts.append((title, sentence_index))
    return supporting_facts


def _read_evidences(record_id: str, raw_evidences: object) -> list[tuple[str, str, str]]:
    if not isinstance(raw_evidences, list):
        raise ValueError(f"record {record_id}: evidences must be a list")
    evidences: list[tuple[str, str, str]] = []
    for evidence in raw_evidences:
        if not isinstance(evidence, list | tuple) or len(evidence) != 3 or not all(isinstance(value, str) for value in evidence):
            raise ValueError(f"record {record_id}: evidence must be a string triple")
        subject, relation, object_value = evidence
        evidences.append((subject, relation, object_value))
    return evidences
