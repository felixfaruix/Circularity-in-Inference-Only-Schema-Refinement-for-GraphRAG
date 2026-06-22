# Matches each reference triple in R(Q) to the schema constrained graph as one global edge set. See docs/main.md sections 3.9 and 3.10.
from __future__ import annotations

import ast
import json
import random
import re
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from typing import Any

import config
from llm.vertex_client import generate
from retrieval.hipporag import install_vllm_import_shim

Triple = tuple[str, str, str]
RelationJudge = Callable[[str, str, str, str], bool]
GraphIndex = dict[tuple[str, str], list[Triple]]

RELATION_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("born_on", "birth_date", "date_of_birth", "born_date"),
    ("died_on", "death_date", "date_of_death", "died_date"),
    ("born_in", "birth_place", "place_of_birth", "birth_location", "born_at"),
    ("died_in", "death_place", "place_of_death", "death_location", "died_at"),
    ("buried_in", "burial_place", "place_of_burial", "buried_at"),
    ("died_from", "cause_of_death", "death_cause", "died_because_of"),
    ("has_nationality", "nationality", "citizen_of", "country_of_citizenship"),
    ("country_of_origin", "origin_country", "country_origin"),
    ("created", "creator_of"),
    ("edited_by", "editor", "edited"),
    ("directed", "director_of"),
    ("produced", "producer_of"),
    ("wrote", "author_of", "written"),
    ("written_by", "author", "authored_by"),
    ("performed", "performer_of"),
    ("performed_by", "performer"),
    ("nominated_for", "nomination", "nominated"),
    ("won", "winner_of", "award_won"),
    ("member_of", "affiliated_with", "part_of"),
    ("located_in", "location", "place"),
    ("spouse_of", "spouse", "married_to"),
    ("parent_of", "father_of", "mother_of"),
    ("child_of", "son_of", "daughter_of"),
)
RELATION_ALIAS_CANONICAL = {alias: group[0] for group in RELATION_ALIAS_GROUPS for alias in group}


def load_built_graph(iteration_label: str) -> object:
    """Reload the per iteration HippoRAG graph and stores without rebuilding."""
    if not config.hipporag_graph_dir(iteration_label).exists():
        raise FileNotFoundError(f"No built graph at {config.hipporag_graph_dir(iteration_label)}")
    if not config.hipporag_llm_base_url or not config.hipporag_embedding_base_url:
        raise RuntimeError("Set HIPPORAG_LLM_BASE_URL and HIPPORAG_EMBEDDING_BASE_URL before loading HippoRAG.")
    install_vllm_import_shim()
    from hipporag import HippoRAG

    return HippoRAG(
        save_dir=str(config.hipporag_graph_dir(iteration_label)),
        llm_model_name=config.hipporag_llm_model_id,
        llm_base_url=config.hipporag_llm_base_url,
        embedding_model_name=config.hipporag_embedding_model_id,
        embedding_base_url=config.hipporag_embedding_base_url,
    )


def _row_value(row: object, key: str) -> object:
    if isinstance(row, dict):
        return row[key]
    return row[key]  # type: ignore[index]


def _text_processing() -> Callable[[str], str]:
    install_vllm_import_shim()
    from hipporag.utils.misc_utils import text_processing

    return text_processing


def graph_triples(hippo: object) -> list[Triple]:
    """Return the global deduplicated relation triples from HippoRAG's fact store."""
    normalize = _text_processing()
    rows = hippo.fact_embedding_store.get_all_id_to_rows()  # type: ignore[attr-defined]
    triples: list[Triple] = []
    for row in rows.values():
        try:
            fact = ast.literal_eval(str(_row_value(row, "content")))
        except (SyntaxError, ValueError):
            continue
        if isinstance(fact, (list, tuple)) and len(fact) == 3:
            subject = normalize(str(fact[0]))
            relation = normalize(str(fact[1]))
            obj = normalize(str(fact[2]))
            if subject and relation and obj:
                triples.append((subject, relation, obj))
    return triples


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        parent = self.parent.setdefault(item, item)
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)

    def classes(self) -> dict[str, str]:
        components: dict[str, list[str]] = {}
        for item in self.parent:
            components.setdefault(self.find(item), []).append(item)
        representatives = {root: min(items) for root, items in components.items()}
        return {item: representatives[self.find(item)] for item in self.parent}


def _entity_text(row: object, normalize: Callable[[str], str]) -> str:
    try:
        return normalize(str(_row_value(row, "content")))
    except Exception:
        return ""


def _valid_synonym_text(text: str) -> bool:
    return len(re.sub(r"[^A-Za-z0-9]", "", text)) > 2


def _neighbor_items(result: object, query_key: str) -> tuple[list[object], list[float]]:
    if isinstance(result, dict):
        value = result.get(query_key, ([], []))
    else:
        value = ([], [])
    if isinstance(value, dict):
        keys = value.get("ids") or value.get("keys") or value.get("neighbors") or value.get("indices") or []
        scores = value.get("scores") or value.get("similarities") or []
        return list(keys), [float(score) for score in scores]
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return list(value[0]), [float(score) for score in value[1]]
    return [], []


def synonym_classes(hippo: object) -> dict[str, str]:
    """Reconstruct phrase synonym components from persisted entity embeddings."""
    install_vllm_import_shim()
    from hipporag.utils.embed_utils import retrieve_knn

    normalize = _text_processing()
    rows = hippo.entity_embedding_store.get_all_id_to_rows()  # type: ignore[attr-defined]
    entity_keys = list(rows.keys())
    entity_texts = {key: _entity_text(row, normalize) for key, row in rows.items()}
    valid_keys = [key for key in entity_keys if entity_texts.get(key) and _valid_synonym_text(entity_texts[key])]
    union = _UnionFind(entity_texts[key] for key in valid_keys)
    if not valid_keys:
        return {}

    embeddings = hippo.entity_embedding_store.get_embeddings(valid_keys)  # type: ignore[attr-defined]
    neighbors = retrieve_knn(
        query_ids=valid_keys,
        key_ids=valid_keys,
        query_vecs=embeddings,
        key_vecs=embeddings,
        k=hippo.global_config.synonymy_edge_topk,  # type: ignore[attr-defined]
        query_batch_size=hippo.global_config.synonymy_edge_query_batch_size,  # type: ignore[attr-defined]
        key_batch_size=hippo.global_config.synonymy_edge_key_batch_size,  # type: ignore[attr-defined]
    )
    threshold = float(hippo.global_config.synonymy_edge_sim_threshold)  # type: ignore[attr-defined]
    for key in valid_keys:
        key_text = entity_texts[key]
        neighbor_keys, scores = _neighbor_items(neighbors, key)
        kept = 0
        for neighbor_key, score in zip(neighbor_keys, scores, strict=False):
            if score < threshold or kept >= 100:
                break
            if neighbor_key == key:
                continue
            neighbor_text = entity_texts.get(neighbor_key)
            if not neighbor_text or not _valid_synonym_text(neighbor_text):
                continue
            union.union(key_text, neighbor_text)
            kept += 1
    return union.classes()


def normalize_reference(triples: list[dict[str, object]]) -> list[dict[str, object]]:
    """Normalize reference triples with HippoRAG surface rules and deduplicate within one question."""
    normalize = _text_processing()
    seen: set[Triple] = set()
    kept: list[dict[str, object]] = []
    for reference_triple_index, triple in enumerate(triples):
        try:
            subject = normalize(str(triple["subject"]))
            relation = normalize(str(triple["relation"]))
            obj = normalize(str(triple["object"]))
        except KeyError:
            continue
        if not subject or not relation or not obj:
            continue
        key = (subject, relation, obj)
        if key in seen:
            continue
        seen.add(key)
        kept.append({**triple, "reference_triple_index": triple.get("reference_triple_index", reference_triple_index), "subject": subject, "relation": relation, "object": obj})
    return kept


def surface_similarity(left: str, right: str) -> float:
    """Return a conservative normalized surface similarity for two normalized slots."""
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return SequenceMatcher(None, left, right).ratio()


def relation_key(relation: str) -> str:
    """Return a deterministic canonical key for a normalized relation label."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", relation.lower()).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    return RELATION_ALIAS_CANONICAL.get(cleaned, cleaned)


def subject_object_equivalent(reference_term: str, graph_term: str, classes: dict[str, str], threshold: float) -> bool:
    """Compare phrase terms by equality, synonym component, or calibrated surface similarity."""
    if reference_term == graph_term:
        return True
    if classes.get(reference_term) and classes.get(reference_term) == classes.get(graph_term):
        return True
    return surface_similarity(reference_term, graph_term) >= threshold


def representative_term(term: str, classes: dict[str, str]) -> str:
    """Return the synonym representative used for exact-threshold graph indexing."""
    return classes.get(term, term)


def graph_subject_object_index(graph_set: list[Triple], classes: dict[str, str]) -> GraphIndex:
    """Index graph triples by normalized subject/object synonym representatives."""
    index: GraphIndex = {}
    for graph_subject, graph_relation, graph_object in graph_set:
        key = (representative_term(graph_subject, classes), representative_term(graph_object, classes))
        index.setdefault(key, []).append((graph_subject, graph_relation, graph_object))
    return index


def candidate_graph_triples(reference_triple: dict[str, object], graph_set: list[Triple], classes: dict[str, str], threshold: float, graph_index: GraphIndex | None) -> list[Triple]:
    """Return graph triples worth checking for one reference triple."""
    if graph_index is None or threshold < 1.0:
        return graph_set
    subject = representative_term(str(reference_triple["subject"]), classes)
    obj = representative_term(str(reference_triple["object"]), classes)
    return graph_index.get((subject, obj), [])


def deterministic_relation_equivalent(reference_relation: str, graph_relation: str, subject: str, obj: str) -> bool:
    """Return whether two normalized relation labels match deterministically."""
    return relation_key(reference_relation) == relation_key(graph_relation)


def llm_relation_judge(reference_relation: str, graph_relation: str, subject: str, obj: str) -> bool:
    """Ask a sampled audit judge whether two relation labels are equivalent."""
    prompt = f"""Decide whether two relation labels express the same relation for the same subject and object.
Return only JSON: {{"equivalent": true}} or {{"equivalent": false}}.

Subject: {subject}
Object: {obj}
Reference relation: {reference_relation}
Graph relation: {graph_relation}
"""
    response = generate(
        model_id=config.matcher_judge_model_id,
        prompt=prompt,
        temperature=config.matcher_judge_temperature,
        response_json_schema={"type": "object", "properties": {"equivalent": {"type": "boolean"}}, "required": ["equivalent"]},
        location=config.matcher_judge_vertex_location,
        retry_attempts=config.matcher_audit_retry_attempts,
        request_timeout_seconds=config.matcher_audit_request_timeout_seconds,
    )
    payload = json.loads(response.strip().strip("`").removeprefix("json").strip())
    return bool(payload.get("equivalent"))


def relation_equivalent(
    reference_relation: str,
    graph_relation: str,
    subject: str,
    obj: str,
    threshold: float,
    relation_judge: RelationJudge | None = None,
    judge_cache: dict[tuple[str, str, str, str], bool] | None = None,
) -> bool:
    """Compare a schema free reference relation to a graph slot relation."""
    if reference_relation == graph_relation:
        return True
    if surface_similarity(reference_relation, graph_relation) >= threshold:
        return True
    judge = relation_judge or deterministic_relation_equivalent
    cache = judge_cache if judge_cache is not None else {}
    key = (reference_relation, graph_relation, subject, obj)
    if key not in cache:
        cache[key] = bool(judge(reference_relation, graph_relation, subject, obj))
    return cache[key]


def is_matched(
    reference_triple: dict[str, object],
    graph_set: list[Triple],
    classes: dict[str, str],
    threshold: float,
    relation_judge: RelationJudge | None = None,
    judge_cache: dict[tuple[str, str, str, str], bool] | None = None,
) -> bool:
    """Return whether one reference triple has an equivalent graph edge anywhere."""
    subject = str(reference_triple["subject"])
    relation = str(reference_triple["relation"])
    obj = str(reference_triple["object"])
    for graph_subject, graph_relation, graph_object in graph_set:
        if not subject_object_equivalent(subject, graph_subject, classes, threshold):
            continue
        if not subject_object_equivalent(obj, graph_object, classes, threshold):
            continue
        if relation_equivalent(relation, graph_relation, subject, obj, threshold, relation_judge, judge_cache):
            return True
    return False


def match_reference(
    iteration_label: str,
    reference_by_question: dict[str, list[dict[str, object]]],
    threshold: float | None = None,
    relation_judge: RelationJudge | None = None,
    hippo: object | None = None,
) -> dict[str, list[dict[str, object]]]:
    """Label every reference triple matched or missing for one built graph."""
    chosen_threshold = config.matcher_threshold if threshold is None else threshold
    loaded_hippo = hippo or load_built_graph(iteration_label)
    graph_set = graph_triples(loaded_hippo)
    classes = synonym_classes(loaded_hippo)
    graph_index = graph_subject_object_index(graph_set, classes) if chosen_threshold >= 1.0 else None
    judge_cache: dict[tuple[str, str, str, str], bool] = {}
    labeled: dict[str, list[dict[str, object]]] = {}
    total_questions = len(reference_by_question)
    for completed, (question_id, triples) in enumerate(reference_by_question.items(), start=1):
        normalized = normalize_reference(triples)
        labeled[str(question_id)] = [
            {
                **triple,
                "matched": is_matched(triple, candidate_graph_triples(triple, graph_set, classes, chosen_threshold, graph_index), classes, chosen_threshold, relation_judge, judge_cache),
            }
            for triple in normalized
        ]
        if completed == 1 or completed % 100 == 0 or completed == total_questions:
            print(f"[{iteration_label}] matcher_progress: questions={completed}/{total_questions} judge_cache={len(judge_cache)}", flush=True)
    return labeled


def deterministic_prediction_for_candidate(reference_triple: dict[str, object], candidate: dict[str, object]) -> bool:
    """Return deterministic matcher prediction for one reference/candidate pair."""
    if not candidate:
        return False
    return relation_equivalent(
        str(reference_triple["relation"]),
        str(candidate.get("graph_relation", "")),
        str(reference_triple["subject"]),
        str(reference_triple["object"]),
        config.matcher_threshold,
        relation_judge=deterministic_relation_equivalent,
        judge_cache={},
    )


def llm_pair_judge(reference_triple: dict[str, object], candidate: dict[str, object]) -> bool:
    """Ask the audit LLM whether one graph triple expresses the same fact as the reference triple."""
    if not candidate:
        return False
    prompt = f"""Decide whether the graph triple expresses the same factual claim as the reference triple.
Use the subject, relation, and object together. Return only JSON: {{"equivalent": true}} or {{"equivalent": false}}.

Reference triple:
Subject: {reference_triple.get("subject")}
Relation: {reference_triple.get("relation")}
Object: {reference_triple.get("object")}

Graph triple:
Subject: {candidate.get("graph_subject")}
Relation: {candidate.get("graph_relation")}
Object: {candidate.get("graph_object")}
"""
    response = generate(
        model_id=config.matcher_judge_model_id,
        prompt=prompt,
        temperature=config.matcher_judge_temperature,
        response_json_schema={"type": "object", "properties": {"equivalent": {"type": "boolean"}}, "required": ["equivalent"]},
        location=config.matcher_judge_vertex_location,
        retry_attempts=config.matcher_audit_retry_attempts,
        request_timeout_seconds=config.matcher_audit_request_timeout_seconds,
    )
    payload = json.loads(response.strip().strip("`").removeprefix("json").strip())
    return bool(payload.get("equivalent"))


def sampled_llm_matcher_audit(iteration_label: str, reference_by_question: dict[str, list[dict[str, object]]], sample_size: int | None = None, seed: int | None = None, max_workers: int | None = None) -> dict[str, object]:
    """Run a bounded LLM audit of deterministic matcher pair decisions."""
    chosen_sample_size = sample_size or config.matcher_audit_sample_size
    chosen_seed = seed if seed is not None else config.matcher_calibration_seed
    chosen_workers = max(1, max_workers or config.matcher_audit_max_workers)
    loaded_hippo = load_built_graph(iteration_label)
    graph_set = graph_triples(loaded_hippo)
    classes = synonym_classes(loaded_hippo)
    rows = _flatten_reference(reference_by_question)
    rng = random.Random(chosen_seed)
    sampled = rng.sample(rows, min(chosen_sample_size, len(rows)))

    def build_pair(pair_index: int, row: dict[str, object]) -> dict[str, object]:
        candidate = best_graph_candidate(row, graph_set, classes, config.matcher_threshold) or {}
        deterministic = deterministic_prediction_for_candidate(row, candidate)
        try:
            llm_equivalent = llm_pair_judge(row, candidate)
            error = None
        except Exception as exc:
            llm_equivalent = None
            error = {"error_type": type(exc).__name__, "error": " ".join(str(exc).split())}
        return {
            "pair_id": f"{iteration_label}-audit-{pair_index}",
            "iteration_label": iteration_label,
            "question_id": row["question_id"],
            "triple_index": row["triple_index"],
            "reference_subject": row["subject"],
            "reference_relation": row["relation"],
            "reference_relation_key": relation_key(str(row["relation"])),
            "reference_object": row["object"],
            **candidate,
            "graph_relation_key": relation_key(str(candidate.get("graph_relation", ""))) if candidate else None,
            "deterministic_equivalent": deterministic,
            "llm_equivalent": llm_equivalent,
            "disagreement": (llm_equivalent is not None and bool(llm_equivalent) != bool(deterministic)),
            "error": error,
        }

    results: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=chosen_workers) as executor:
        futures = {executor.submit(build_pair, index, row): index for index, row in enumerate(sampled)}
        for completed, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            if completed == 1 or completed % 50 == 0 or completed == len(futures):
                print(f"[{iteration_label}] matcher_audit_progress: pairs={completed}/{len(futures)}", flush=True)

    usable = [row for row in results if row.get("llm_equivalent") is not None]
    disagreements = [row for row in usable if row.get("disagreement")]
    false_negatives = [row for row in usable if row.get("llm_equivalent") is True and row.get("deterministic_equivalent") is False]
    false_positives = [row for row in usable if row.get("llm_equivalent") is False and row.get("deterministic_equivalent") is True]
    payload = {
        "iteration_label": iteration_label,
        "sample_size": len(results),
        "usable": len(usable),
        "errors": len(results) - len(usable),
        "deterministic_positive": sum(1 for row in usable if row.get("deterministic_equivalent")),
        "llm_positive": sum(1 for row in usable if row.get("llm_equivalent")),
        "disagreements": len(disagreements),
        "disagreement_rate": len(disagreements) / len(usable) if usable else None,
        "false_negative_against_llm": len(false_negatives),
        "false_positive_against_llm": len(false_positives),
        "model_id": config.matcher_judge_model_id,
        "max_workers": chosen_workers,
        "results": sorted(results, key=lambda row: str(row["pair_id"])),
    }
    config.matcher_calibration_dir.mkdir(parents=True, exist_ok=True)
    config.matcher_audit_path(iteration_label).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def store_matches(labeled: dict[str, list[dict[str, object]]], iteration_label: str) -> None:
    """Write per iteration matcher output under runs."""
    config.measurement_runs_dir.mkdir(parents=True, exist_ok=True)
    config.matcher_output_path(iteration_label).write_text(json.dumps(labeled, indent=2), encoding="utf-8")


def load_matches(iteration_label: str) -> dict[str, list[dict[str, object]]]:
    """Load per iteration matcher output keyed by question id."""
    return {str(key): list(value) for key, value in json.loads(config.matcher_output_path(iteration_label).read_text(encoding="utf-8")).items()}


def authoritative_reference() -> dict[str, list[dict[str, object]]]:
    """Load the frozen schema-free reference triples R(Q)."""
    from data.reference_triples import load_reference

    return load_reference()


def _flatten_reference(reference_by_question: dict[str, list[dict[str, object]]]) -> list[dict[str, object]]:
    rows = []
    for question_id in sorted(reference_by_question):
        for normalized_index, triple in enumerate(normalize_reference(reference_by_question[question_id])):
            triple_index = int(triple.get("reference_triple_index", normalized_index))
            rows.append({"question_id": question_id, "triple_index": triple_index, **triple})
    return rows


def best_graph_candidate(reference_triple: dict[str, object], graph_set: list[Triple], classes: dict[str, str], threshold: float) -> dict[str, object] | None:
    """Return the most plausible graph triple for a reference triple for human labeling."""
    subject = str(reference_triple["subject"])
    obj = str(reference_triple["object"])
    best: dict[str, object] | None = None
    for graph_subject, graph_relation, graph_object in graph_set:
        subject_score = surface_similarity(subject, graph_subject)
        object_score = surface_similarity(obj, graph_object)
        if not (
            subject_object_equivalent(subject, graph_subject, classes, threshold)
            and subject_object_equivalent(obj, graph_object, classes, threshold)
        ):
            continue
        relation_score = surface_similarity(str(reference_triple["relation"]), graph_relation)
        score = (subject_score + object_score + relation_score) / 3
        candidate = {
            "graph_subject": graph_subject,
            "graph_relation": graph_relation,
            "graph_object": graph_object,
            "subject_similarity": subject_score,
            "relation_similarity": relation_score,
            "object_similarity": object_score,
            "mean_similarity": score,
        }
        if best is None or score > float(best["mean_similarity"]):
            best = candidate
    return best


def calibration_pairs(
    iteration_label: str,
    reference_by_question: dict[str, list[dict[str, object]]],
    sample_size: int,
    seed: int,
    label: str,
    threshold: float | None = None,
    hippo: object | None = None,
) -> list[dict[str, object]]:
    """Write an empty human label sheet of reference triples paired with best graph candidates."""
    chosen_threshold = config.matcher_threshold if threshold is None else threshold
    loaded_hippo = hippo or load_built_graph(iteration_label)
    graph_set = graph_triples(loaded_hippo)
    classes = synonym_classes(loaded_hippo)
    rows = _flatten_reference(reference_by_question)
    rng = random.Random(seed)
    sampled = rng.sample(rows, min(sample_size, len(rows)))
    sheet = []
    for pair_index, row in enumerate(sampled):
        candidate = best_graph_candidate(row, graph_set, classes, chosen_threshold) or {}
        sheet.append(
            {
                "pair_id": f"{label}-{pair_index}",
                "iteration_label": iteration_label,
                "question_id": row["question_id"],
                "triple_index": row["triple_index"],
                "reference_subject": row["subject"],
                "reference_relation": row["relation"],
                "reference_object": row["object"],
                **candidate,
                "human_label": None,
            }
        )
    config.matcher_calibration_dir.mkdir(parents=True, exist_ok=True)
    config.matcher_calibration_path(label).write_text(json.dumps(sheet, indent=2), encoding="utf-8")
    return sheet


def _prediction_for_pair(pair: dict[str, object], threshold: float) -> bool:
    return (
        float(pair.get("subject_similarity", 0.0)) >= threshold
        and float(pair.get("object_similarity", 0.0)) >= threshold
        and float(pair.get("relation_similarity", 0.0)) >= threshold
    )


def calibrate_threshold(labeled_pairs: list[dict[str, object]], candidate_thresholds: list[float]) -> dict[str, object]:
    """Sweep thresholds against human labels and select the lowest total error threshold."""
    usable = [pair for pair in labeled_pairs if isinstance(pair.get("human_label"), bool)]
    if not usable:
        raise ValueError("calibration requires at least one human labeled pair")
    rows = []
    for threshold in candidate_thresholds:
        tp = fp = tn = fn = 0
        for pair in usable:
            prediction = _prediction_for_pair(pair, threshold)
            label = bool(pair["human_label"])
            if prediction and label:
                tp += 1
            elif prediction and not label:
                fp += 1
            elif not prediction and label:
                fn += 1
            else:
                tn += 1
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        false_positive_rate = fp / (fp + tn) if fp + tn else 0.0
        false_negative_rate = fn / (fn + tp) if fn + tp else 0.0
        rows.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "false_positive_rate": false_positive_rate,
                "false_negative_rate": false_negative_rate,
                "total_error_rate": false_positive_rate + false_negative_rate,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
            }
        )
    selected = min(rows, key=lambda row: (float(row["total_error_rate"]), float(row["threshold"])))
    return {"selected_threshold": selected["threshold"], "metrics": rows, "num_labeled_pairs": len(usable)}
