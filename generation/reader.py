# Runs the pinned lightweight reader at temperature zero and returns the answer.
from __future__ import annotations

import config
from llm.vertex_client import generate


def build_reader_prompt(question: str, passages: list[str] | None = None) -> str:
    """Build the bare answer prompt for closed book and passage grounded calls."""
    if passages:
        context = "\n\n".join(f"Passage {index + 1}:\n{passage}" for index, passage in enumerate(passages))
        return f"Answer the question using only the passages below.\nReturn only the bare answer. Do not explain.\n\n{context}\n\nQuestion: {question}\nAnswer:"
    return f"Answer the question from memory.\nReturn only the bare answer. Do not explain.\n\nQuestion: {question}\nAnswer:"


def read_answer(question: str, passages: list[str] | None = None, model_id: str | None = None) -> str:
    """Run the pinned reader once and strip surrounding whitespace."""
    chosen_model_id = model_id or config.reader_model_id
    prompt = build_reader_prompt(question, passages)
    return generate(model_id=chosen_model_id, prompt=prompt, temperature=config.reader_temperature).strip()
