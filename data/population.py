# Selects and freezes the fixed question population used by every later step.
from __future__ import annotations

import json
import random
from collections.abc import Callable

import config
from data.twowiki import TwoWikiRecord, load_records
from filters.memorization_probe import run_probe, run_probe_with_progress, summarize_probe


def filter_chain_questions(records: list[TwoWikiRecord]) -> list[TwoWikiRecord]:
    """Keep only compositional open answer records."""
    return [record for record in records if record.qtype == "compositional" and not record.yes_no]


def build_population_from_verdicts(candidates: list[TwoWikiRecord], verdicts: list[dict[str, object]], seed: int, size: int) -> dict[str, object]:
    """Draw the frozen ids from closed book failures."""
    candidate_ids = {record.id for record in candidates}
    unknown_ids = [verdict["id"] for verdict in verdicts if verdict["id"] not in candidate_ids]
    if unknown_ids:
        raise ValueError(f"probe verdicts contain ids outside the candidate set: {unknown_ids[:5]}")

    survivor_ids = [str(verdict["id"]) for verdict in verdicts if verdict["passes_probe"]]
    if len(survivor_ids) < size:
        raise ValueError(f"closed book probe left {len(survivor_ids)} survivors, fewer than requested population size {size}")

    rng = random.Random(seed)
    drawn_ids = sorted(rng.sample(survivor_ids, size))
    probe_summary = summarize_probe(verdicts)
    return {
        "ids": drawn_ids,
        "seed": seed,
        "size": size,
        "split": config.active_split,
        "num_candidates": len(candidates),
        "num_survivors": len(survivor_ids),
        "probe_summary": probe_summary,
        "filter": "compositional_open_answer_pass_closed_book_probe",
    }


def select_population(records: list[TwoWikiRecord], seed: int, size: int, probe_runner: Callable[[list[TwoWikiRecord]], list[dict[str, object]]] = run_probe) -> dict[str, object]:
    """Filter records, run the closed book probe, and draw the frozen ids."""
    candidates = filter_chain_questions(records)
    verdicts = probe_runner(candidates)
    result = build_population_from_verdicts(candidates, verdicts, seed, size)
    result["verdicts"] = verdicts
    return result


def select_population_with_progress(records: list[TwoWikiRecord], seed: int, size: int, log_every: int = 100, stop_after_survivors: int | None = None) -> dict[str, object]:
    """Filter records, run a timed closed book probe, and draw frozen ids."""
    candidates = filter_chain_questions(records)
    verdicts = run_probe_with_progress(candidates, log_every=log_every, stop_after_survivors=stop_after_survivors)
    result = build_population_from_verdicts(candidates, verdicts, seed, size)
    result["verdicts"] = verdicts
    result["probe_mode"] = "full" if stop_after_survivors is None else "stopped_after_survivor_buffer"
    result["num_probed"] = len(verdicts)
    return result


def build_population_payload(result: dict[str, object]) -> dict[str, object]:
    """Build the tracked membership artifact without bulky probe verdicts."""
    return {
        "ids": result["ids"],
        "seed": result["seed"],
        "size": result["size"],
        "split": result["split"],
        "filter": result["filter"],
        "num_candidates": result["num_candidates"],
        "num_survivors": result["num_survivors"],
        "num_probed": result.get("num_probed", result["num_candidates"]),
        "probe_mode": result.get("probe_mode", "full"),
        "reader_model_id": config.reader_model_id,
        "reader_temperature": config.reader_temperature,
        "equivalence_judge_model_id": config.equivalence_judge_model_id,
        "equivalence_judge_temperature": config.equivalence_judge_temperature,
    }


def build_population_choices() -> dict[str, object]:
    """Record the author choices not pinned directly by the thesis."""
    return {
        "draw_method": "uniform_random_sample_without_replacement",
        "draw_order": "sort_ids_after_sampling_for_stable_artifact",
        "filter_order": ["compositional_open_answer", "closed_book_probe", "fixed_seed_draw"],
        "probe_rule": "keep when closed book answer is not exact match and not equivalent according to the external judge when the judge is run",
        "equivalence_judge": "gemini-2.5-pro judges exact match false survivor answers before final population freeze",
        "progress_logging": "prints processed count, survivors, elapsed time, average seconds per question, and estimated time to the active stop condition",
        "exact_match_normalization": ["lowercase", "remove_punctuation", "remove_articles", "collapse_whitespace"],
        "fallback_if_survivors_below_size": "raise_error",
    }


def freeze_population(result: dict[str, object]) -> None:
    """Write the tracked population files and the local probe verdict log."""
    config.population_dir.mkdir(parents=True, exist_ok=True)
    config.closed_book_verdicts_path.parent.mkdir(parents=True, exist_ok=True)
    config.population_path.write_text(json.dumps(build_population_payload(result), indent=2), encoding="utf-8")
    config.population_choices_path.write_text(json.dumps(build_population_choices(), indent=2), encoding="utf-8")
    if "verdicts" in result:
        verdict_text = json.dumps(result["verdicts"], indent=2)
        config.population_probe_path.write_text(verdict_text, encoding="utf-8")
        config.closed_book_verdicts_path.write_text(verdict_text, encoding="utf-8")


def load_population_payload() -> dict[str, object]:
    """Load the tracked frozen population artifact."""
    return json.loads(config.population_path.read_text(encoding="utf-8"))


def load_population() -> list[str]:
    """Load the frozen question ids for later pipeline steps."""
    payload = load_population_payload()
    return [str(record_id) for record_id in payload["ids"]]  # type: ignore


def load_probe_verdicts() -> list[dict[str, object]]:
    """Load the saved closed book probe verdicts."""
    path = config.population_probe_path if config.population_probe_path.exists() else config.closed_book_verdicts_path
    return json.loads(path.read_text(encoding="utf-8"))


def load_run_probe_verdicts() -> list[dict[str, object]]:
    """Load the local probe verdicts that the equivalence judge used."""
    return json.loads(config.closed_book_verdicts_path.read_text(encoding="utf-8"))


def load_equivalence_judgments() -> list[dict[str, object]]:
    """Load the local closed book equivalence judgments."""
    return json.loads(config.closed_book_equivalence_path.read_text(encoding="utf-8"))


def build_judged_population_from_runs(verdicts: list[dict[str, object]], judgments: list[dict[str, object]]) -> dict[str, object]:
    """Keep only closed book failures that the judge did not mark equivalent."""
    survivor_ids = {str(verdict["id"]) for verdict in verdicts if verdict["passes_probe"]}
    judged_ids = {str(judgment["id"]) for judgment in judgments}
    unjudged_survivors = survivor_ids - judged_ids
    if unjudged_survivors:
        raise ValueError(f"closed book survivors missing equivalence judgments: {sorted(unjudged_survivors)[:5]}")

    equivalent_ids = {str(judgment["id"]) for judgment in judgments if judgment["closed_book_equivalent"]}
    judged_survivor_ids = sorted(str(verdict["id"]) for verdict in verdicts if verdict["passes_probe"] and str(verdict["id"]) not in equivalent_ids)
    return {
        "ids": judged_survivor_ids,
        "size": len(judged_survivor_ids),
        "split": config.active_split,
        "source": "closed_book_probe_plus_equivalence_judge",
        "closed_book_verdicts_path": str(config.closed_book_verdicts_path.relative_to(config.root)),
        "closed_book_equivalence_path": str(config.closed_book_equivalence_path.relative_to(config.root)),
        "num_probe_verdicts": len(verdicts),
        "num_closed_book_survivors_before_judge": len(survivor_ids),
        "num_equivalent_removed": len(equivalent_ids),
        "num_judged_survivors": len(judged_survivor_ids),
        "reader_model_id": config.reader_model_id,
        "reader_temperature": config.reader_temperature,
        "equivalence_judge_model_id": config.equivalence_judge_model_id,
        "equivalence_judge_temperature": config.equivalence_judge_temperature,
    }


def freeze_judged_population(payload: dict[str, object]) -> None:
    """Write the local judged population artifact under runs."""
    config.judged_population_path.parent.mkdir(parents=True, exist_ok=True)
    config.judged_population_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_judged_population_payload() -> dict[str, object]:
    """Load the judged population artifact, deriving it from runs if needed."""
    if config.judged_population_path.exists():
        return json.loads(config.judged_population_path.read_text(encoding="utf-8"))
    payload = build_judged_population_from_runs(load_run_probe_verdicts(), load_equivalence_judgments())
    freeze_judged_population(payload)
    return payload


def load_judged_population() -> list[str]:
    """Load the judged non memorized population ids."""
    payload = load_judged_population_payload()
    return [str(record_id) for record_id in payload["ids"]]  # type: ignore


def main() -> None:
    """Run the population selection once from the command line."""
    records = load_records(config.active_split_path)
    result = select_population(records, seed=config.population_seed, size=config.population_size)
    freeze_population(result)


if __name__ == "__main__":
    main()
