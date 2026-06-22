# Runs the reader closed book to find questions it cannot answer from memory.
from __future__ import annotations

import time
from collections.abc import Callable

from data.twowiki import TwoWikiRecord
from evaluation.exact_match import score_answer
from generation.reader import read_answer


def probe_question(record: TwoWikiRecord, reader: Callable[[str, list[str] | None], str] = read_answer) -> dict[str, object]:
    """Score one closed book answer and return an auditable verdict."""
    closed_book_answer = reader(record.question, None)
    score = score_answer(closed_book_answer, record.answer)
    closed_book_correct = bool(score["exact_match"])
    return {
        "id": record.id,
        "question": record.question,
        "qtype": record.qtype,
        "yes_no": record.yes_no,
        "gold_answer": record.answer,
        "closed_book_answer": closed_book_answer,
        "normalized_gold": score["normalized_gold"],
        "normalized_closed_book_answer": score["normalized_prediction"],
        "closed_book_correct": closed_book_correct,
        "passes_probe": not closed_book_correct,
    }


def run_probe(records: list[TwoWikiRecord], reader: Callable[[str, list[str] | None], str] = read_answer) -> list[dict[str, object]]:
    """Run the closed book probe over the given records."""
    return [probe_question(record, reader=reader) for record in records]


def run_probe_with_progress(records: list[TwoWikiRecord], reader: Callable[[str, list[str] | None], str] = read_answer, log_every: int = 100, stop_after_survivors: int | None = None) -> list[dict[str, object]]:
    """Run the closed book probe and print timing progress as it runs."""
    verdicts: list[dict[str, object]] = []
    total = len(records)
    started_at = time.monotonic()
    for index, record in enumerate(records, start=1):
        question_started_at = time.monotonic()
        verdict = probe_question(record, reader=reader)
        verdict["seconds"] = round(time.monotonic() - question_started_at, 3)
        verdicts.append(verdict)
        survivors = sum(1 for item in verdicts if item["passes_probe"])
        should_log = index == 1 or index % log_every == 0 or index == total or (stop_after_survivors is not None and survivors >= stop_after_survivors)
        if should_log:
            elapsed_seconds = time.monotonic() - started_at
            seconds_per_question = elapsed_seconds / index
            remaining_label, remaining_seconds = estimate_remaining(index, total, survivors, stop_after_survivors, seconds_per_question)
            print(f"probed={index}/{total} survivors={survivors} elapsed={format_seconds(elapsed_seconds)} seconds_per_question={seconds_per_question:.2f} {remaining_label}={format_seconds(remaining_seconds)}")
        if stop_after_survivors is not None and survivors >= stop_after_survivors:
            break
    return verdicts


def summarize_probe(verdicts: list[dict[str, object]]) -> dict[str, object]:
    """Return the aggregate counts used by the population audit."""
    total = len(verdicts)
    correct = sum(1 for verdict in verdicts if verdict["closed_book_correct"])
    kept = sum(1 for verdict in verdicts if verdict["passes_probe"])
    return {"num_probed": total, "num_closed_book_correct": correct, "num_passed_probe": kept, "closed_book_accuracy": correct / total if total else 0.0}


def format_seconds(seconds: float) -> str:
    """Format elapsed seconds as a compact hours, minutes, seconds string."""
    rounded_seconds = int(round(seconds))
    hours, remainder = divmod(rounded_seconds, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds_part}s"
    if minutes:
        return f"{minutes}m {seconds_part}s"
    return f"{seconds_part}s"


def estimate_remaining(index: int, total: int, survivors: int, stop_after_survivors: int | None, seconds_per_question: float) -> tuple[str, float]:
    """Estimate remaining time to the active stop condition."""
    if stop_after_survivors is None:
        return "estimated_remaining_full_pool", max(total - index, 0) * seconds_per_question
    if survivors >= stop_after_survivors:
        return "estimated_remaining_to_survivor_target", 0.0
    survivor_rate = survivors / index if index else 0.0
    if survivor_rate <= 0:
        return "estimated_remaining_to_survivor_target", max(total - index, 0) * seconds_per_question
    remaining_survivors = stop_after_survivors - survivors
    estimated_questions = remaining_survivors / survivor_rate
    return "estimated_remaining_to_survivor_target", estimated_questions * seconds_per_question
