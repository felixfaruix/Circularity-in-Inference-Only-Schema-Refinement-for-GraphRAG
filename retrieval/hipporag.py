# Indexes the corpus into a HippoRAG 2 graph and runs the two rank runs the measurement needs. See docs/main.md sections 3.8 and 3.10.
from __future__ import annotations

import json
import sys
import types
from collections.abc import Callable
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import config
from data.corpus import corpus_docs, load_corpus


def check_hipporag_import() -> dict[str, object]:
    """Return whether the vendored HippoRAG package can be imported."""
    try:
        install_vllm_import_shim()
        from hipporag import HippoRAG  # noqa: F401
        from hipporag.utils.misc_utils import NerRawOutput, TripleRawOutput, min_max_normalize  # noqa: F401
    except Exception as error:
        return {"available": False, "error": repr(error)}
    return {"available": True, "error": None}


def install_vllm_import_shim() -> None:
    """Install minimal offline-model shims for HippoRAG imports when unavailable.

    HippoRAG imports VLLM and Transformers offline modules at package import
    time. This project does not use those paths. The shims fail loudly if used.
    """
    if "vllm" in sys.modules:
        vllm_ready = True
    else:
        try:
            __import__("vllm")
            vllm_ready = True
        except Exception:
            vllm_ready = False
    if not vllm_ready:
        class _UnavailableVLLM:
            def __init__(self, *args: object, **kwargs: object) -> None:
                raise RuntimeError("vLLM is unavailable in this environment; this project does not use HippoRAG's offline VLLM path")

        shim = types.ModuleType("vllm")
        shim.SamplingParams = _UnavailableVLLM
        shim.LLM = _UnavailableVLLM
        sys.modules["vllm"] = shim

    try:
        __import__("outlines.generate")
        __import__("outlines.models")
    except Exception:
        generate_shim = types.ModuleType("outlines.generate")
        models_shim = types.ModuleType("outlines.models")

        def unavailable_json(*args: object, **kwargs: object) -> object:
            raise RuntimeError("outlines.generate is unavailable in this environment; this project does not use HippoRAG's offline Transformers path")

        class _UnavailableTransformers:
            def __init__(self, *args: object, **kwargs: object) -> None:
                raise RuntimeError("outlines.models.Transformers is unavailable in this environment; this project does not use HippoRAG's offline Transformers path")

        generate_shim.json = unavailable_json
        models_shim.Transformers = _UnavailableTransformers
        sys.modules["outlines.generate"] = generate_shim
        sys.modules["outlines.models"] = models_shim


def require_extractor_contract() -> tuple[Callable[[list[dict[str, str]]], list[list[str]]], Callable[[str], dict[str, list[dict[str, str]]]]]:
    """Return extractor helpers or fail with the missing contract."""
    try:
        import extraction.extractor as extractor
    except Exception as error:
        raise RuntimeError(f"schema guided extractor module is not importable: {error}") from error
    missing = [name for name in ["to_hipporag_triples", "load_extraction"] if not hasattr(extractor, name)]
    if missing:
        raise RuntimeError(f"schema guided extractor contract is missing: {missing}")
    return extractor.to_hipporag_triples, extractor.load_extraction


def extractor_contract_status() -> dict[str, object]:
    """Return whether the schema guided extractor handoff is available."""
    try:
        require_extractor_contract()
    except Exception as error:
        return {"available": False, "error": str(error)}
    return {"available": True, "error": None}


def proxy_models_url(base_url: str) -> str:
    """Return the OpenAI-compatible models endpoint for a configured base URL."""
    return f"{base_url.rstrip('/')}/models"


def require_proxy_available(base_url: str, label: str) -> None:
    """Fail early when the local LiteLLM proxy is not reachable."""
    try:
        with urlopen(proxy_models_url(base_url), timeout=5) as response:
            if response.status >= 400:
                raise RuntimeError(f"{label} proxy returned HTTP {response.status}")
    except (OSError, URLError) as error:
        raise RuntimeError(
            f"{label} proxy is not reachable at {base_url}. "
            "Start the LiteLLM proxy before building or querying a HippoRAG graph."
        ) from error


class SchemaGuidedOpenIE:
    """Replaces HippoRAG's OpenIE with schema guided triples keyed by chunk id."""

    def __init__(self, triples_by_passage: dict[str, list[dict[str, str]]]) -> None:
        to_hipporag_triples, _ = require_extractor_contract()
        self.triples_by_chunk = {f"chunk-{passage_id}": to_hipporag_triples(triples) for passage_id, triples in triples_by_passage.items()}

    def batch_openie(self, chunks: dict[str, object]) -> tuple[dict[str, object], dict[str, object]]:
        """Return HippoRAG NER and triple output objects for each requested chunk."""
        from hipporag.utils.misc_utils import NerRawOutput, TripleRawOutput

        ner_results = {}
        triple_results = {}
        for chunk_id in chunks:
            triples = self.triples_by_chunk.get(str(chunk_id), [])
            ner_results[str(chunk_id)] = NerRawOutput(chunk_id=str(chunk_id), response="", unique_entities=[], metadata={})
            triple_results[str(chunk_id)] = TripleRawOutput(chunk_id=str(chunk_id), response="", triples=triples, metadata={})
        return ner_results, triple_results


def passage_ids_from_indices(hippo: Any, sorted_doc_ids: object) -> list[str]:
    """Map HippoRAG passage indices back to corpus passage ids."""
    ids = sorted_doc_ids.tolist() if hasattr(sorted_doc_ids, "tolist") else list(sorted_doc_ids)  # type: ignore
    passage_ids = []
    for index in ids:
        key = str(hippo.passage_node_keys[int(index)])
        passage_ids.append(key.removeprefix("chunk-"))
    return passage_ids


def ensure_ready(hippo: Any) -> None:
    """Run HippoRAG's own retrieval preparation once per graph."""
    if not getattr(hippo, "ready_to_retrieve", False):
        hippo.prepare_retrieval_objects()


def recognition_memory(hippo: Any, question: str) -> tuple[list[object], bool, tuple[object, object]]:
    """Run the fact filter once and reuse it for run 1 and the zero triple flag."""
    ensure_ready(hippo)
    hippo.get_query_embeddings([question])
    fact_scores = hippo.get_fact_scores(question)
    kept_indices, kept_facts, _ = hippo.rerank_facts(question, fact_scores)
    zero_triple = len(kept_facts) == 0
    return kept_facts, zero_triple, (fact_scores, kept_indices)


def run_one_ranking(hippo: Any, question: str, kept_facts: list[object], fact_scores: tuple[object, object]) -> list[str]:
    """Return normal HippoRAG ranking with phrase and passage seeds active."""
    query_fact_scores, kept_indices = fact_scores
    if len(kept_facts) == 0:
        sorted_doc_ids, _ = hippo.dense_passage_retrieval(question)
    else:
        sorted_doc_ids, _ = hippo.graph_search_with_fact_entities(
            query=question,
            link_top_k=hippo.global_config.linking_top_k,
            query_fact_scores=query_fact_scores,
            top_k_facts=kept_facts,
            top_k_fact_indices=kept_indices,
            passage_node_weight=hippo.global_config.passage_node_weight,
        )
    return passage_ids_from_indices(hippo, sorted_doc_ids)


def run_two_ranking(hippo: Any, question: str) -> list[str]:
    """Return ranking with phrase seeds removed and HippoRAG passage seeds preserved."""
    import numpy as np
    from hipporag.utils.misc_utils import min_max_normalize

    ensure_ready(hippo)
    hippo.get_query_embeddings([question])
    dpr_ids, dpr_scores = hippo.dense_passage_retrieval(question)
    normalized_scores = min_max_normalize(dpr_scores)
    node_weights = np.zeros(len(hippo.graph.vs["name"]))
    doc_ids = dpr_ids.tolist() if hasattr(dpr_ids, "tolist") else list(dpr_ids)
    for index, doc_id in enumerate(doc_ids):
        passage_key = hippo.passage_node_keys[int(doc_id)]
        node_id = hippo.node_name_to_vertex_idx[passage_key]
        node_weights[node_id] = normalized_scores[index] * hippo.global_config.passage_node_weight
    if node_weights.sum() <= 0:
        raise ValueError("run 2 passage seed vector is empty")
    sorted_doc_ids, _ = hippo.run_ppr(node_weights, damping=hippo.global_config.damping)
    return passage_ids_from_indices(hippo, sorted_doc_ids)


def build_graph(iteration_label: str) -> Any:
    """Build a fresh HippoRAG graph for one iteration from schema guided triples."""
    if not config.hipporag_llm_base_url or not config.hipporag_embedding_base_url:
        raise RuntimeError("Set HIPPORAG_LLM_BASE_URL and HIPPORAG_EMBEDDING_BASE_URL before building HippoRAG.")
    require_proxy_available(config.hipporag_llm_base_url, "HippoRAG LLM")
    require_proxy_available(config.hipporag_embedding_base_url, "HippoRAG embedding")
    install_vllm_import_shim()
    from hipporag import HippoRAG

    _, load_extraction = require_extractor_contract()
    pool, _ = load_corpus()
    docs = corpus_docs(pool)
    triples_by_passage = load_extraction(iteration_label)
    hippo = HippoRAG(
        save_dir=str(config.hipporag_graph_dir(iteration_label)),
        llm_model_name=config.hipporag_llm_model_id,
        llm_base_url=config.hipporag_llm_base_url,
        embedding_model_name=config.hipporag_embedding_model_id,
        embedding_base_url=config.hipporag_embedding_base_url,
    )
    hippo.global_config.force_index_from_scratch = True
    hippo.global_config.force_openie_from_scratch = True
    hippo.openie = SchemaGuidedOpenIE(triples_by_passage)
    hippo.index(docs)
    return hippo


def rank_map(ranking: list[str]) -> dict[str, int]:
    """Return zero based passage ranks keyed by passage id."""
    return {passage_id: rank for rank, passage_id in enumerate(ranking)}


def retrieval_record(hippo: Any, iteration_label: str, question_id: str, question: str) -> dict[str, object]:
    """Build one retrieval record without applying measurement labels."""
    kept_facts, zero_triple, fact_scores = recognition_memory(hippo, question)
    run1 = run_one_ranking(hippo, question, kept_facts, fact_scores)
    run2 = run_two_ranking(hippo, question)
    return {
        "question_id": question_id,
        "iteration_label": iteration_label,
        "run1_rank": rank_map(run1),
        "run2_rank": rank_map(run2),
        "kept_triples": [list(fact) for fact in kept_facts],
        "zero_triple_stratum": zero_triple,
        "graph_dir": str(config.hipporag_graph_dir(iteration_label)),
    }


def store_records(records: dict[str, dict[str, object]], iteration_label: str) -> None:
    """Write per iteration retrieval records under runs."""
    config.hipporag_runs_dir.mkdir(parents=True, exist_ok=True)
    config.hipporag_records_path(iteration_label).write_text(json.dumps(records, indent=2), encoding="utf-8")


def load_records(iteration_label: str) -> dict[str, dict[str, object]]:
    """Load per iteration retrieval records keyed by question id."""
    return {str(key): dict(value) for key, value in json.loads(config.hipporag_records_path(iteration_label).read_text(encoding="utf-8")).items()}
