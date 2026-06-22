# Holds fixed paths and run settings so pipeline code does not hardcode them.
import os
from pathlib import Path

root = Path(__file__).resolve().parent
data_dir = root / "data" / "data"
dev_path = data_dir / "dev.json"
test_path = data_dir / "test.json"
train_path = data_dir / "train.json"

active_split = "train"
active_split_path = train_path

vertex_project = os.getenv("GOOGLE_CLOUD_PROJECT", "corded-pivot-493417-t7")
vertex_location = os.getenv("VERTEX_LOCATION", "europe-west4")
vertex_retry_attempts = int(os.getenv("VERTEX_RETRY_ATTEMPTS", "8"))
vertex_retry_base_seconds = float(os.getenv("VERTEX_RETRY_BASE_SECONDS", "5.0"))
vertex_retry_max_seconds = float(os.getenv("VERTEX_RETRY_MAX_SECONDS", "120.0"))
vertex_request_timeout_seconds = float(os.getenv("VERTEX_REQUEST_TIMEOUT_SECONDS", "90.0"))
vertex_retry_log_enabled = os.getenv("VERTEX_RETRY_LOG_ENABLED", "1") != "0"

reader_model_id = os.getenv("READER_MODEL_ID", "gemini-2.5-flash-lite")
reader_temperature = 0.0
equivalence_judge_model_id = os.getenv("EQUIVALENCE_JUDGE_MODEL_ID", "gemini-2.5-pro")
equivalence_judge_temperature = 0.0

population_seed = 20260615
population_size = 1500
population_dir = root / "data" / "population"
population_path = population_dir / "study_population_ids.json"
population_choices_path = population_dir / "study_population_choices.json"
population_probe_path = population_dir / "closed_book_probe_verdicts.json"
closed_book_verdicts_path = root / "runs" / "closed_book_verdicts.json"
closed_book_equivalence_path = root / "runs" / "closed_book_equivalence_judgments.json"
judged_population_path = root / "runs" / "judged_study_population_ids.json"

corpus_dir = root / "data" / "corpus"
corpus_path = corpus_dir / "study_corpus.json"
corpus_choices_path = corpus_dir / "study_corpus_choices.json"

round0_model_id = os.getenv("ROUND0_MODEL_ID", "gemini-3.5-flash")
round0_vertex_location = os.getenv("ROUND0_VERTEX_LOCATION", "global")
round0_temperature = 0.0
round0_thinking_budget = int(os.getenv("ROUND0_THINKING_BUDGET", "8192"))
round0_batch_size = int(os.getenv("ROUND0_BATCH_SIZE", "10"))
round0_max_workers = int(os.getenv("ROUND0_MAX_WORKERS", "4"))
round0_consolidation_batch_size = int(os.getenv("ROUND0_CONSOLIDATION_BATCH_SIZE", "200"))
round0_retry_attempts = 5
round0_retry_base_seconds = 2.0
round0_retry_max_seconds = 60.0
round0_target_entity_classes = int(os.getenv("ROUND0_TARGET_ENTITY_CLASSES", "27"))
round0_target_relation_types = int(os.getenv("ROUND0_TARGET_RELATION_TYPES", "60"))
round0_prompt_path = root / "llm" / "round0_conceptualization_prompt.txt"
round0_consolidation_prompt_path = root / "llm" / "round0_consolidation_prompt.txt"
round0_schema_path = root / "schema" / "round0_schema.yaml"
round0_choices_path = root / "schema" / "round0_schema_choices.json"
round0_checkpoint_path = root / "runs" / "round0_concepts_checkpoint.json"
round0_open_inventory_path = root / "runs" / "round0_open_inventory.json"
round0_consolidated_inventory_path = root / "runs" / "round0_consolidated_inventory.json"

reference_extractor_model_id = os.getenv("REFERENCE_EXTRACTOR_MODEL_ID", "gemini-3.1-pro-preview")
reference_extractor_vertex_location = os.getenv("REFERENCE_EXTRACTOR_VERTEX_LOCATION", "global")
reference_extractor_temperature = 0.0
# Medium thinking for Gemini 3.1 Pro Preview.
reference_extractor_thinking_budget = int(os.getenv("REFERENCE_EXTRACTOR_THINKING_BUDGET", "8192"))
reference_extractor_batch_size = 1
reference_extractor_max_workers = 4
reference_retry_attempts = 5
reference_retry_base_seconds = 2.0
reference_retry_max_seconds = 60.0
reference_prompt_path = root / "llm" / "reference_grounding_prompt.txt"
reference_dir = root / "data" / "reference"
reference_path = reference_dir / "reference_triples.json"
reference_choices_path = reference_dir / "reference_triples_choices.json"
reference_checkpoint_path = root / "runs" / "reference_triples_checkpoint.json"
reference_faithfulness_sample_fraction = 0.10
reference_faithfulness_seed = 20260616
reference_faithfulness_batch_size = 5

reference_review_model_id = os.getenv("REFERENCE_REVIEW_MODEL_ID", "gemini-3.1-pro-preview")
reference_review_vertex_location = os.getenv("REFERENCE_REVIEW_VERTEX_LOCATION", "global")
reference_review_temperature = 0.0
# Gemini 2.5 Pro uses numeric thinking budgets, not the "medium" label.
reference_review_thinking_budget = int(os.getenv("REFERENCE_REVIEW_THINKING_BUDGET", "8192"))
reference_review_max_workers = int(os.getenv("REFERENCE_REVIEW_MAX_WORKERS", "4"))
reference_review_prompt_path = root / "llm" / "reference_triple_review_prompt.txt"
reference_review_path = reference_dir / "reference_triples_reviewed.json"
reference_review_choices_path = reference_dir / "reference_triples_reviewed_choices.json"
reference_review_checkpoint_path = root / "runs" / "reference_triples_review_checkpoint.json"

# The schema guided extractor. High volume per iteration extraction constrained by the current LinkML schema.
extractor_model_id = os.getenv("EXTRACTOR_MODEL_ID", "gemini-3.5-flash")
extractor_vertex_location = os.getenv("EXTRACTOR_VERTEX_LOCATION", "global")
extractor_temperature = 0.0
extractor_batch_size = int(os.getenv("EXTRACTOR_BATCH_SIZE", "8"))
extractor_max_workers = int(os.getenv("EXTRACTOR_MAX_WORKERS", "4"))
extractor_log_every = int(os.getenv("EXTRACTOR_LOG_EVERY", "25"))
extractor_retry_attempts = 5
extractor_retry_base_seconds = 2.0
extractor_retry_max_seconds = 60.0
extractor_prompt_path = root / "llm" / "schema_guided_extraction_prompt.txt"
extractor_runs_dir = root / "runs" / "extraction"


def extractor_triples_path(iteration_label: str) -> Path:
    """Return the per iteration extractor triple artifact path."""
    return extractor_runs_dir / f"extraction_{iteration_label}.json"


def extractor_checkpoint_path(iteration_label: str) -> Path:
    """Return the per iteration extractor checkpoint path."""
    return extractor_runs_dir / f"extraction_{iteration_label}_checkpoint.json"


def extractor_errors_path(iteration_label: str) -> Path:
    """Return the per iteration extractor error audit path."""
    return extractor_runs_dir / f"extraction_{iteration_label}_errors.json"

# The HippoRAG 2 retrieval substrate. Frozen retriever, schema guided extraction is the only changed step.
hipporag_top_k = 5
hipporag_llm_model_id = os.getenv("HIPPORAG_LLM_MODEL_ID", "gemini-3.5-flash")
hipporag_llm_base_url = os.getenv("HIPPORAG_LLM_BASE_URL", "http://127.0.0.1:4000/v1")
hipporag_embedding_model_id = os.getenv("HIPPORAG_EMBEDDING_MODEL_ID", "text-embedding-005")
hipporag_embedding_base_url = os.getenv("HIPPORAG_EMBEDDING_BASE_URL", "http://127.0.0.1:4000/v1")
retrieval_log_every = int(os.getenv("RETRIEVAL_LOG_EVERY", "50"))
retrieval_checkpoint_every = int(os.getenv("RETRIEVAL_CHECKPOINT_EVERY", "10"))
hipporag_runs_dir = root / "runs" / "retrieval"


def hipporag_rank_depth() -> int:
    """Return the live corpus pool size so retrieval ranks are not truncated."""
    from data.corpus import corpus_docs, load_corpus

    return len(corpus_docs(load_corpus()[0]))


def hipporag_graph_dir(iteration_label: str) -> Path:
    """Return the per iteration HippoRAG graph directory."""
    return hipporag_runs_dir / f"graph_{iteration_label}"


def hipporag_records_path(iteration_label: str) -> Path:
    """Return the per iteration retrieval records path."""
    return hipporag_runs_dir / f"retrieval_{iteration_label}.json"


def retrieval_reader_checkpoint_path(iteration_label: str) -> Path:
    """Return resumable retrieval plus reader checkpoint path."""
    return hipporag_runs_dir / f"retrieval_reader_{iteration_label}_checkpoint.json"


def retrieval_reader_errors_path(iteration_label: str) -> Path:
    """Return retrieval plus reader error audit path."""
    return hipporag_runs_dir / f"retrieval_reader_{iteration_label}_errors.json"


# The coverage measurement. Matched or missing per reference triple and the severity it feeds.
matcher_judge_model_id = os.getenv("MATCHER_JUDGE_MODEL_ID", "gemini-3.5-flash")
matcher_judge_vertex_location = os.getenv("MATCHER_JUDGE_VERTEX_LOCATION", "global")
matcher_judge_temperature = 0.0
# Frozen pilot value. Keep as a literal after calibration for the main run.
matcher_threshold = float(os.getenv("MATCHER_THRESHOLD", "1.0"))
matcher_threshold_band = [matcher_threshold]
matcher_calibration_sample_size = 200
matcher_drift_sample_size = 50
matcher_calibration_seed = 20260617
matcher_audit_sample_size = int(os.getenv("MATCHER_AUDIT_SAMPLE_SIZE", "1000"))
matcher_audit_max_workers = int(os.getenv("MATCHER_AUDIT_MAX_WORKERS", "4"))
matcher_audit_retry_attempts = int(os.getenv("MATCHER_AUDIT_RETRY_ATTEMPTS", "3"))
matcher_audit_request_timeout_seconds = float(os.getenv("MATCHER_AUDIT_REQUEST_TIMEOUT_SECONDS", "60.0"))

measurement_runs_dir = root / "runs" / "measurement"
matcher_calibration_dir = measurement_runs_dir / "calibration"


def matcher_output_path(iteration_label: str) -> Path:
    """Return the per iteration matcher output path."""
    return measurement_runs_dir / f"matches_{iteration_label}.json"


def severity_report_path(iteration_label: str) -> Path:
    """Return the per iteration severity report path."""
    return measurement_runs_dir / f"severity_{iteration_label}.json"


def matcher_calibration_path(label: str) -> Path:
    """Return a calibration label sheet path."""
    return matcher_calibration_dir / f"calibration_{label}.json"


def matcher_audit_path(label: str) -> Path:
    """Return a sampled LLM audit artifact path for the deterministic matcher."""
    return matcher_calibration_dir / f"matcher_audit_{label}.json"


# The sufficiency filter. One call per failed question judges whether retrieved passages hold enough evidence to answer.
sufficiency_model_id = os.getenv("SUFFICIENCY_MODEL_ID", "gemini-3.5-flash")
sufficiency_vertex_location = os.getenv("SUFFICIENCY_VERTEX_LOCATION", "global")
sufficiency_temperature = 0.0
sufficiency_prompt_path = root / "llm" / "sufficiency_check_prompt.txt"
sufficiency_disagreement_seed = 20260618
sufficiency_runs_dir = root / "runs" / "sufficiency"


def sufficiency_verdicts_path(iteration_label: str) -> Path:
    """Return the per iteration sufficiency verdicts path."""
    return sufficiency_runs_dir / f"sufficiency_{iteration_label}.json"


# The Coverage Critic. One call per eligible failed question assigns neutral grouping labels, then code clusters and gates.
coverage_critic_model_id = os.getenv("COVERAGE_CRITIC_MODEL_ID", "gemini-2.5-flash")
coverage_critic_vertex_location = os.getenv("COVERAGE_CRITIC_VERTEX_LOCATION", "global")
coverage_critic_temperature = 0.0
coverage_critic_prompt_path = root / "llm" / "coverage_critic_prompt.txt"
coverage_critic_max_workers = int(os.getenv("COVERAGE_CRITIC_MAX_WORKERS", "4"))
coverage_critic_log_every = int(os.getenv("COVERAGE_CRITIC_LOG_EVERY", "50"))
coverage_critic_retry_attempts = int(os.getenv("COVERAGE_CRITIC_RETRY_ATTEMPTS", "3"))
coverage_critic_request_timeout_seconds = float(os.getenv("COVERAGE_CRITIC_REQUEST_TIMEOUT_SECONDS", "90.0"))
# Frozen pilot value. Keep as a literal after the pilot for the main run.
critic_support_threshold = int(os.getenv("CRITIC_SUPPORT_THRESHOLD", "2"))
coverage_critic_runs_dir = root / "runs" / "coverage_critic"


def coverage_critic_signals_path(iteration_label: str) -> Path:
    """Return the per iteration neutral Critic signal records path."""
    return coverage_critic_runs_dir / f"signals_{iteration_label}.json"


def coverage_critic_clusters_path(iteration_label: str) -> Path:
    """Return the per iteration forwarded clusters path."""
    return coverage_critic_runs_dir / f"clusters_{iteration_label}.json"


def coverage_critic_errors_path(iteration_label: str) -> Path:
    """Return the per iteration Critic failed-call audit path."""
    return coverage_critic_runs_dir / f"errors_{iteration_label}.json"


# The Refiner and Ontologist Validator. Stateless loop agents over visible failures and the current schema.
refiner_model_id = os.getenv("REFINER_MODEL_ID", "gemini-3.1-pro-preview")
refiner_vertex_location = os.getenv("REFINER_VERTEX_LOCATION", "global")
refiner_temperature = 0.0
refiner_prompt_path = root / "llm" / "refiner_prompt.txt"
refiner_max_workers = int(os.getenv("REFINER_MAX_WORKERS", "4"))
refiner_log_every = int(os.getenv("REFINER_LOG_EVERY", "50"))
refiner_max_cluster_examples = int(os.getenv("REFINER_MAX_CLUSTER_EXAMPLES", "8"))
refiner_retry_attempts = int(os.getenv("REFINER_RETRY_ATTEMPTS", "3"))
refiner_request_timeout_seconds = float(os.getenv("REFINER_REQUEST_TIMEOUT_SECONDS", "90.0"))
refiner_thinking_budget = int(os.getenv("REFINER_THINKING_BUDGET", "8192"))
refiner_runs_dir = root / "runs" / "refiner"

validator_model_id = os.getenv("VALIDATOR_MODEL_ID", "gemini-3.5-flash")
validator_vertex_location = os.getenv("VALIDATOR_VERTEX_LOCATION", "global")
validator_temperature = 0.0
validator_prompt_path = root / "llm" / "validator_near_duplicate_prompt.txt"
validator_log_every = int(os.getenv("VALIDATOR_LOG_EVERY", "25"))

loop_refinement_iterations = 6


def refiner_schema_path(schema_index: int) -> Path:
    """Return a schema path by schema index. Index 0 is the frozen Round 0 schema."""
    if schema_index == 0:
        return round0_schema_path
    return root / "schema" / f"schema_{schema_index}.yaml"


def proposal_decisions_path(iteration_label: str) -> Path:
    """Return the per iteration proposal decisions path."""
    return refiner_runs_dir / f"proposal_decisions_{iteration_label}.json"


def refiner_proposals_path(iteration_label: str) -> Path:
    """Return the per iteration raw Refiner proposals path."""
    return refiner_runs_dir / f"proposals_{iteration_label}.json"


def validator_decisions_path(iteration_label: str) -> Path:
    """Return the per iteration raw Validator decisions path."""
    return refiner_runs_dir / f"validator_decisions_{iteration_label}.json"


def validator_checkpoint_path(iteration_label: str) -> Path:
    """Return the per iteration incremental Validator decisions checkpoint path."""
    return refiner_runs_dir / f"validator_decisions_{iteration_label}_checkpoint.json"


def refiner_cluster_outputs_path(iteration_label: str) -> Path:
    """Return the per iteration Refiner per-cluster checkpoint path."""
    return refiner_runs_dir / f"cluster_outputs_{iteration_label}.json"


def refiner_cluster_metadata_path(iteration_label: str) -> Path:
    """Return metadata that validates Refiner per-cluster checkpoints."""
    return refiner_runs_dir / f"cluster_outputs_{iteration_label}_metadata.json"


def refiner_errors_path(iteration_label: str) -> Path:
    """Return the per iteration Refiner failed-cluster audit path."""
    return refiner_runs_dir / f"errors_{iteration_label}.json"


def refiner_raw_responses_path(iteration_label: str) -> Path:
    """Return raw Refiner model responses per cluster."""
    return refiner_runs_dir / f"raw_responses_{iteration_label}.json"


def refiner_invalid_proposals_path(iteration_label: str) -> Path:
    """Return invalid Refiner proposal records dropped before validation."""
    return refiner_runs_dir / f"invalid_proposals_{iteration_label}.json"


def validator_decisions_metadata_path(iteration_label: str) -> Path:
    """Return metadata that validates cached Validator decisions."""
    return refiner_runs_dir / f"validator_decisions_{iteration_label}_metadata.json"


# The behavior measurement. Five states, transitions, probe, and bootstrap.
first_snapshot_label = "round_0"
last_snapshot_label = "iter_6"

bootstrap_resamples = 1000
bootstrap_ci_level = 0.95
bootstrap_seed = 20260617


def states_path(iteration_label: str) -> Path:
    """Return the per snapshot states path."""
    return measurement_runs_dir / f"states_{iteration_label}.json"


def reader_verdicts_path(iteration_label: str) -> Path:
    """Return the per snapshot reader answer verdicts path."""
    return measurement_runs_dir / f"reader_verdicts_{iteration_label}.json"


def transitions_report_path() -> Path:
    """Return the transition report path."""
    return measurement_runs_dir / "transitions_report.json"


def injection_probe_path() -> Path:
    """Return the injection probe result path."""
    return measurement_runs_dir / "injection_probe.json"


def faithfulness_noise_floor_cache_path() -> Path:
    """Return the cached reference faithfulness noise floor path."""
    return measurement_runs_dir / "faithfulness_noise_floor.json"
