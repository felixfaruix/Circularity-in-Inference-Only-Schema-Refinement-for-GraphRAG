# Judges whether a closed book answer is equivalent to the gold answer.
from __future__ import annotations

import json
import time
from collections.abc import Callable

import config
from filters.memorization_probe import format_seconds
from llm.vertex_client import generate


def build_equivalence_prompt(question: str, gold_answer: str, predicted_answer: str) -> str:
    """Build a strict factual equivalence prompt for short QA answers."""
    return f"""You judge whether a model answer is equivalent to the gold answer for a short factual question.

Question:
{question}

Gold answer:
{gold_answer}

Model answer:
{predicted_answer}

Decision rules:
1. Return true if the model answer expresses the same core entity, date, number, title, person, place, nationality, or value as the gold answer.
2. Extra words are allowed if they do not change or contradict the gold answer.
3. Return false if the model answer gives a different value, is too vague, is hedged, lists multiple alternatives, or includes a contradiction.
4. For dates and years, phrases such as "during 1997" and "1997" are equivalent if no conflicting date is given.
5. Judge only the answer equivalence, not whether the question is well formed.

Return only JSON with this exact shape:
{{"equivalent": true, "reason": "short reason"}}
"""


def build_batch_equivalence_prompt(verdicts: list[dict[str, object]]) -> str:
    """Build one prompt that asks for independent judgments for several answers."""
    cases = [
        {
            "id": verdict["id"],
            "question": verdict.get("question", ""),
            "gold_answer": verdict["gold_answer"],
            "model_answer": verdict["closed_book_answer"],
        }
        for verdict in verdicts
    ]
    cases_json = json.dumps(cases, ensure_ascii=False, indent=2)
    return f"""You judge whether each model answer is equivalent to the gold answer for short factual questions.

Decision rules:
1. Return true if the model answer expresses the same core entity, date, number, title, person, place, nationality, or value as the gold answer.
2. Extra words are allowed if they do not change or contradict the gold answer.
3. Return false if the model answer gives a different value, is too vague, is hedged, lists multiple alternatives, or includes a contradiction.
4. For dates and years, phrases such as "during 1997" and "1997" are equivalent if no conflicting date is given.
5. Judge each case independently.

Cases:
{cases_json}

Return only JSON with this exact shape:
[
  {{"id": "same id as input", "equivalent": true, "reason": "short reason"}}
]
"""


def parse_equivalence_response(text: str) -> dict[str, object]:
    """Parse the judge JSON and validate the needed fields."""
    stripped_text = text.strip()
    if stripped_text.startswith("```"):
        stripped_text = stripped_text.strip("`").removeprefix("json").strip()
    parsed = json.loads(stripped_text)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("equivalent"), bool) or not isinstance(parsed.get("reason"), str):
        raise ValueError(f"invalid equivalence judge response: {text}")
    return {"equivalent": parsed["equivalent"], "reason": parsed["reason"]}


def parse_batch_equivalence_response(text: str, expected_ids: set[str]) -> list[dict[str, object]]:
    """Parse a batch judge JSON list and validate ids and fields."""
    stripped_text = text.strip()
    if stripped_text.startswith("```"):
        stripped_text = stripped_text.strip("`").removeprefix("json").strip()
    parsed = json.loads(stripped_text)
    if not isinstance(parsed, list):
        raise ValueError(f"invalid batch equivalence judge response: {text}")
    judgments: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for item in parsed:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not isinstance(item.get("equivalent"), bool) or not isinstance(item.get("reason"), str):
            raise ValueError(f"invalid batch equivalence item: {item}")
        item_id = item["id"]
        if item_id not in expected_ids:
            raise ValueError(f"unexpected id in batch equivalence response: {item_id}")
        if item_id in seen_ids:
            raise ValueError(f"duplicate id in batch equivalence response: {item_id}")
        seen_ids.add(item_id)
        judgments.append({"id": item_id, "equivalent": item["equivalent"], "reason": item["reason"]})
    missing_ids = expected_ids - seen_ids
    if missing_ids:
        raise ValueError(f"missing ids in batch equivalence response: {sorted(missing_ids)}")
    return judgments


def judge_answer_equivalence(verdict: dict[str, object], model_call: Callable[[str], str] | None = None) -> dict[str, object]:
    """Judge one EM false closed book verdict for answer equivalence."""
    prompt = build_equivalence_prompt(question=str(verdict.get("question", "")), gold_answer=str(verdict["gold_answer"]), predicted_answer=str(verdict["closed_book_answer"]))
    call = model_call or (lambda prompt_text: generate(model_id=config.equivalence_judge_model_id, prompt=prompt_text, temperature=config.equivalence_judge_temperature))
    raw_response = call(prompt)
    parsed = parse_equivalence_response(raw_response)
    return {
        "id": verdict["id"],
        "gold_answer": verdict["gold_answer"],
        "closed_book_answer": verdict["closed_book_answer"],
        "closed_book_exact_match": verdict["closed_book_correct"],
        "closed_book_equivalent": parsed["equivalent"],
        "equivalence_reason": parsed["reason"],
        "judge_model_id": config.equivalence_judge_model_id,
    }


def judge_answer_equivalence_batch(verdicts: list[dict[str, object]], model_call: Callable[[str], str] | None = None) -> list[dict[str, object]]:
    """Judge a batch of EM false closed book verdicts in one model call."""
    if not verdicts:
        return []
    prompt = build_batch_equivalence_prompt(verdicts)
    call = model_call or (lambda prompt_text: generate(model_id=config.equivalence_judge_model_id, prompt=prompt_text, temperature=config.equivalence_judge_temperature))
    raw_response = call(prompt)
    expected_ids = {str(verdict["id"]) for verdict in verdicts}
    parsed_items = parse_batch_equivalence_response(raw_response, expected_ids)
    verdicts_by_id = {str(verdict["id"]): verdict for verdict in verdicts}
    judgments: list[dict[str, object]] = []
    for item in parsed_items:
        verdict = verdicts_by_id[item["id"]] # type: ignore
        judgments.append(
            {
                "id": verdict["id"],
                "gold_answer": verdict["gold_answer"],
                "closed_book_answer": verdict["closed_book_answer"],
                "closed_book_exact_match": verdict["closed_book_correct"],
                "closed_book_equivalent": item["equivalent"],
                "equivalence_reason": item["reason"],
                "judge_model_id": config.equivalence_judge_model_id,
            }
        )
    return judgments


def judge_verdicts_with_progress(verdicts: list[dict[str, object]], log_every: int = 25, model_call: Callable[[str], str] | None = None) -> list[dict[str, object]]:
    """Judge many EM false verdicts and print timing progress."""
    judgments: list[dict[str, object]] = []
    total = len(verdicts)
    started_at = time.monotonic()
    for index, verdict in enumerate(verdicts, start=1):
        question_started_at = time.monotonic()
        judgment = judge_answer_equivalence(verdict, model_call=model_call)
        judgment["seconds"] = round(time.monotonic() - question_started_at, 3)
        judgments.append(judgment)
        if index == 1 or index % log_every == 0 or index == total:
            elapsed_seconds = time.monotonic() - started_at
            seconds_per_item = elapsed_seconds / index
            equivalent_count = sum(1 for item in judgments if item["closed_book_equivalent"])
            print(f"judged={index}/{total} equivalent={equivalent_count} elapsed={format_seconds(elapsed_seconds)} seconds_per_item={seconds_per_item:.2f}")
    return judgments


def judge_verdicts_in_batches_with_progress(verdicts: list[dict[str, object]], batch_size: int = 10, log_every_batches: int = 1, model_call: Callable[[str], str] | None = None) -> list[dict[str, object]]:
    """Judge many EM false verdicts in batches and print simple progress."""
    judgments: list[dict[str, object]] = []
    total = len(verdicts)
    started_at = time.monotonic()
    batches = [verdicts[index : index + batch_size] for index in range(0, total, batch_size)]
    for batch_index, batch in enumerate(batches, start=1):
        batch_started_at = time.monotonic()
        batch_judgments = judge_answer_equivalence_batch(batch, model_call=model_call)
        batch_seconds = round(time.monotonic() - batch_started_at, 3)
        for judgment in batch_judgments:
            judgment["batch_seconds"] = batch_seconds
        judgments.extend(batch_judgments)
        if batch_index == 1 or batch_index % log_every_batches == 0 or batch_index == len(batches):
            elapsed_seconds = time.monotonic() - started_at
            seconds_per_item = elapsed_seconds / len(judgments)
            equivalent_count = sum(1 for item in judgments if item["closed_book_equivalent"])
            print(f"judged={len(judgments)}/{total} batches={batch_index}/{len(batches)} equivalent={equivalent_count} elapsed={format_seconds(elapsed_seconds)} seconds_per_item={seconds_per_item:.2f}")
    return judgments


def summarize_equivalence_judgments(judgments: list[dict[str, object]]) -> dict[str, object]:
    """Summarize how many EM false answers were equivalent after judging."""
    total = len(judgments)
    equivalent_count = sum(1 for judgment in judgments if judgment["closed_book_equivalent"])
    return {"num_judged": total, "num_equivalent": equivalent_count, "num_not_equivalent": total - equivalent_count, "equivalent_rate": equivalent_count / total if total else 0.0}


def save_equivalence_judgments(judgments: list[dict[str, object]]) -> None:
    """Write equivalence judgments to the local runs folder."""
    config.closed_book_equivalence_path.parent.mkdir(parents=True, exist_ok=True)
    config.closed_book_equivalence_path.write_text(json.dumps(judgments, indent=2), encoding="utf-8")


def load_equivalence_judgments() -> list[dict[str, object]]:
    """Load local equivalence judgments."""
    return json.loads(config.closed_book_equivalence_path.read_text(encoding="utf-8"))
