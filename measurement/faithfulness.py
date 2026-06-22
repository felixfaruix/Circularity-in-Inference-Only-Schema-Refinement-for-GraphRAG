# Computes the reference faithfulness noise floor once. See docs/main.md section 3.12.
from __future__ import annotations

import json
from collections.abc import Callable

import config
from data.reference_triples import judge_faithfulness_sample, select_faithfulness_sample


def noise_floor(reference_by_question: dict[str, list[dict[str, object]]], model_call: Callable[[str], str] | None = None, use_cache: bool = True) -> float | None:
    """Return the unfaithful share of a deterministic R sample, cached under runs."""
    cache_path = config.faithfulness_noise_floor_cache_path()
    if use_cache and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8")).get("unfaithful_share")
    sample = select_faithfulness_sample(reference_by_question, config.reference_faithfulness_sample_fraction, config.reference_faithfulness_seed)
    if not sample:
        return None
    judgments = judge_faithfulness_sample(sample, model_call=model_call)
    share = sum(1 for judgment in judgments if not bool(judgment["faithful"])) / len(judgments) if judgments else None
    config.measurement_runs_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"unfaithful_share": share, "num_judged": len(judgments)}, indent=2), encoding="utf-8")
    return share
