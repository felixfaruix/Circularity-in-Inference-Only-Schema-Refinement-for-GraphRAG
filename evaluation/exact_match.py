# Applies the official exact match rule after the standard answer normalization.
import re
import string


def normalize_answer(text: str) -> str:
    """Lowercase, remove punctuation and articles, then collapse spaces."""
    lowered_text = text.lower()
    no_punctuation = "".join(character for character in lowered_text if character not in string.punctuation)
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punctuation)
    return " ".join(no_articles.split())


def exact_match(prediction: str, gold: str) -> bool:
    """Compare one predicted answer against one gold answer."""
    return normalize_answer(prediction) == normalize_answer(gold)


def score_answer(prediction: str, gold: str) -> dict[str, object]:
    """Return the exact match verdict and the normalized strings used for it."""
    normalized_prediction = normalize_answer(prediction)
    normalized_gold = normalize_answer(gold)
    return {"prediction": prediction, "gold": gold, "normalized_prediction": normalized_prediction, "normalized_gold": normalized_gold, "exact_match": normalized_prediction == normalized_gold}
