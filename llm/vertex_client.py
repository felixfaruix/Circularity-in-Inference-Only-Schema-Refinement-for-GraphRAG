# Wraps Vertex AI so every model call uses one project, location, and SDK path.
from __future__ import annotations

import random
import time

import config


def retryable_vertex_error(error: Exception) -> bool:
    """Return whether a Vertex error is likely temporary."""
    status_code = getattr(error, "code", None) or getattr(error, "status_code", None)
    text = str(error).lower()
    return (
        status_code in {429, 499, 500, 502, 503, 504}
        or "resource_exhausted" in text
        or "cancelled" in text
        or "quota" in text
        or "rate" in text
        or "temporarily" in text
        or "timeout" in text
        or "timed out" in text
        or "connecttimeout" in text
        or "handshake operation" in text
        or "returned no text" in text
    )


def retry_sleep_seconds(attempt: int) -> float:
    """Return exponential backoff with small jitter."""
    base = config.vertex_retry_base_seconds * (2 ** (attempt - 1))
    capped = min(config.vertex_retry_max_seconds, base)
    return capped + random.uniform(0, min(3.0, capped * 0.1))


def compact_error_text(error: Exception, max_chars: int = 240) -> str:
    """Return one-line retry text that is readable in notebook output."""
    text = " ".join(str(error).split())
    return text[:max_chars] + ("..." if len(text) > max_chars else "")


def has_vertex_settings(model_id: str | None = None, location: str | None = None) -> bool:
    """Return whether the settings needed for a Vertex model call are present."""
    chosen_model_id = model_id or config.reader_model_id
    chosen_location = location or config.vertex_location
    return bool(config.vertex_project and chosen_location and chosen_model_id)


def response_text(response: object) -> str | None:
    """Extract text from a Vertex response, including candidate parts."""
    text = getattr(response, "text", None)
    if text:
        return str(text)
    candidates = getattr(response, "candidates", None) or []
    parts_text = []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            part_text = getattr(part, "text", None)
            if part_text:
                parts_text.append(str(part_text))
    return "".join(parts_text) if parts_text else None


def generate(
    model_id: str,
    prompt: str,
    temperature: float = 0.0,
    thinking_budget: int | None = None,
    response_json_schema: dict[str, object] | None = None,
    location: str | None = None,
    retry_attempts: int | None = None,
    request_timeout_seconds: float | None = None,
) -> str:
    """Call one Vertex AI text model and return its response text."""
    chosen_location = location or config.vertex_location
    attempts = retry_attempts if retry_attempts is not None else config.vertex_retry_attempts
    timeout_seconds = request_timeout_seconds if request_timeout_seconds is not None else config.vertex_request_timeout_seconds
    missing = []
    if not config.vertex_project:
        missing.append("GOOGLE_CLOUD_PROJECT")
    if not chosen_location:
        missing.append("VERTEX_LOCATION")
    if not model_id:
        missing.append("READER_MODEL_ID")
    if missing:
        raise RuntimeError(f"Missing Vertex AI settings: set {', '.join(missing)} before calling the reader")

    from google import genai
    from google.genai import types

    client = genai.Client(
        vertexai=True,
        project=config.vertex_project,
        location=chosen_location,
        http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
    )
    generation_config_kwargs = {"temperature": temperature}
    if thinking_budget is not None:
        generation_config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
    if response_json_schema is not None:
        generation_config_kwargs["response_mime_type"] = "application/json"
        generation_config_kwargs["response_json_schema"] = response_json_schema
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = client.models.generate_content(model=model_id, contents=prompt, config=types.GenerateContentConfig(**generation_config_kwargs))
            text = response_text(response)
            if text is None:
                raise RuntimeError("Vertex AI returned no text for this model call")
            return text
        except Exception as error:
            last_error = error
            if attempt >= attempts or not retryable_vertex_error(error):
                raise
            sleep_seconds = retry_sleep_seconds(attempt)
            if config.vertex_retry_log_enabled:
                print(
                    f"[vertex_retry] model={model_id} "
                    f"attempt={attempt}/{attempts} "
                    f"sleep={round(sleep_seconds, 1)}s "
                    f"error={compact_error_text(error)}",
                    flush=True,
                )
            time.sleep(sleep_seconds)
    else:
        raise RuntimeError("Vertex AI retry loop exited unexpectedly") from last_error
