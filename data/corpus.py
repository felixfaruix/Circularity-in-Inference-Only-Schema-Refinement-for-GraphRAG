# Builds the fixed passage corpus and keeps the question links the measurement needs.
from __future__ import annotations

import hashlib
import json

import config
from data.population import load_judged_population, load_judged_population_payload
from data.twowiki import TwoWikiRecord, load_records, split_passages


def render_passage(title: str, sentences: list[str]) -> str:
    """Render one 2Wiki context paragraph as one indexable passage."""
    return title + "\n" + " ".join(sentences)


def passage_id(text: str) -> str:
    """Return the stable internal id for one rendered passage."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def build_passage_pool(records: list[TwoWikiRecord]) -> dict[str, str]:
    """Pool selected question contexts into one deduplicated passage set."""
    pool: dict[str, str] = {}
    for record in records:
        for title, sentences in record.context:
            text = render_passage(title, sentences)
            pool[passage_id(text)] = text
    return pool


def build_question_links(record: TwoWikiRecord) -> list[dict[str, object]]:
    """Build the passage links for one question with role and sentence provenance."""
    gold_passages, distractor_passages = split_passages(record)
    supporting_by_title: dict[str, list[int]] = {}
    for title, sentence_index in record.supporting_facts:
        supporting_by_title.setdefault(title, []).append(sentence_index)

    links: list[dict[str, object]] = []
    for title, sentences in gold_passages:
        text = render_passage(title, sentences)
        supporting_indices = sorted(supporting_by_title.get(title, []))
        supporting_facts = [{"sentence_index_zero_based": index, "sentence_text": sentences[index]} for index in supporting_indices]
        links.append({"passage_id": passage_id(text), "title": title, "role": "gold", "supporting_facts": supporting_facts})
    for title, sentences in distractor_passages:
        text = render_passage(title, sentences)
        links.append({"passage_id": passage_id(text), "title": title, "role": "distractor", "supporting_facts": []})
    return links


def build_links_by_question(records: list[TwoWikiRecord]) -> dict[str, list[dict[str, object]]]:
    """Build passage links for every selected question."""
    return {record.id: build_question_links(record) for record in records}


def corpus_docs(pool: dict[str, str]) -> list[str]:
    """Return the stable flat passage list consumed by the retriever."""
    return [pool[passage_key] for passage_key in sorted(pool)]


def gold_supporting_passage_ids(links: list[dict[str, object]]) -> list[str]:
    """Return gold passage ids that carry supporting sentence provenance."""
    return [str(link["passage_id"]) for link in links if link["role"] == "gold" and link["supporting_facts"]]


def passage_ids_by_role(links: list[dict[str, object]], role: str) -> list[str]:
    """Return passage ids for one question role."""
    return [str(link["passage_id"]) for link in links if link["role"] == role]


def select_records_by_ids(records: list[TwoWikiRecord], ids: list[str]) -> list[TwoWikiRecord]:
    """Resolve frozen ids to records while preserving the frozen order."""
    records_by_id = {record.id: record for record in records}
    missing_ids = [record_id for record_id in ids if record_id not in records_by_id]
    if missing_ids:
        raise ValueError(f"population ids missing from active split: {missing_ids[:5]}")
    return [records_by_id[record_id] for record_id in ids]


def build_corpus_payload(pool: dict[str, str], links_by_question: dict[str, list[dict[str, object]]], population_payload: dict[str, object] | None = None) -> dict[str, object]:
    """Build the frozen corpus artifact payload."""
    chosen_population_payload = population_payload or load_judged_population_payload()
    return {
        "passages": dict(sorted(pool.items())),
        "links": links_by_question,
        "split": config.active_split,
        "population_source": chosen_population_payload["source"],
        "population_path": str(config.judged_population_path.relative_to(config.root)),
        "population_size": chosen_population_payload["size"],
        "num_questions": len(links_by_question),
        "num_passages": len(pool),
        "num_question_passage_links": sum(len(links) for links in links_by_question.values()),
        "render": "title newline sentences joined by space",
        "id_scheme": "md5 of rendered passage text",
        "supporting_fact_storage": "gold links store 2wiki supporting facts as zero based sentence index plus exact sentence text",
    }


def build_corpus_choices() -> dict[str, object]:
    """Record the author choices not pinned directly by the thesis."""
    return {
        "passage_unit": "one 2wiki context paragraph",
        "render_format": "title newline sentences joined by space",
        "dedup_key": "md5 of rendered passage text",
        "pool_scope": "one global pool over judged population gold and distractor passages",
        "role_scope": "gold and distractor are stored on question passage links",
        "supporting_fact_scope": "gold links store exact 2wiki supporting fact indices and sentence texts for later reasoning path severity",
        "docs_order": "sort passage ids before returning retriever docs",
    }


def freeze_corpus(pool: dict[str, str], links_by_question: dict[str, list[dict[str, object]]], population_payload: dict[str, object] | None = None) -> None:
    """Write the tracked corpus artifact and its choices file."""
    config.corpus_dir.mkdir(parents=True, exist_ok=True)
    config.corpus_path.write_text(json.dumps(build_corpus_payload(pool, links_by_question, population_payload), indent=2), encoding="utf-8")
    config.corpus_choices_path.write_text(json.dumps(build_corpus_choices(), indent=2), encoding="utf-8")


def load_corpus_payload() -> dict[str, object]:
    """Load the frozen corpus artifact."""
    return json.loads(config.corpus_path.read_text(encoding="utf-8"))


def load_corpus_choices() -> dict[str, object]:
    """Load the frozen corpus choices artifact."""
    return json.loads(config.corpus_choices_path.read_text(encoding="utf-8"))


def load_corpus() -> tuple[dict[str, str], dict[str, list[dict[str, object]]]]:
    """Load the frozen passage pool and question links."""
    payload = load_corpus_payload()
    passages = {str(key): str(value) for key, value in dict(payload["passages"]).items()}
    links = {str(question_id): list(question_links) for question_id, question_links in dict(payload["links"]).items()}
    return passages, links # type: ignore


def main() -> None:
    """Build and freeze the corpus once from the active split and frozen ids."""
    records = load_records(config.active_split_path)
    population_payload = load_judged_population_payload()
    selected_records = select_records_by_ids(records, load_judged_population())
    pool = build_passage_pool(selected_records)
    links_by_question = build_links_by_question(selected_records)
    freeze_corpus(pool, links_by_question, population_payload)


if __name__ == "__main__":
    main()
