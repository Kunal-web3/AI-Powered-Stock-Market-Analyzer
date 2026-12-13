"""FinBERT-based financial headline and event sentiment analysis.

The model is loaded lazily once per Python process and runs on CPU by default.
Confidence values are model softmax probabilities, not calibrated accuracy estimates.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

MODEL_NAME = "ProsusAI/finbert"
DEFAULT_MAX_LENGTH = 256
DEFAULT_BATCH_SIZE = 16

_MODEL = None
_TOKENIZER = None
_LABELS: dict[int, str] | None = None
_MODEL_LOCK = threading.Lock()


def _normalise_label(label: Any) -> str:
    value = str(label).strip().lower()
    aliases = {
        "positive": "positive",
        "negative": "negative",
        "neutral": "neutral",
    }
    return aliases.get(value, value)


def _load_model():
    """Load tokenizer/model once, using the model's own id2label metadata."""
    global _MODEL, _TOKENIZER, _LABELS

    if _MODEL is not None and _TOKENIZER is not None and _LABELS is not None:
        return _TOKENIZER, _MODEL, _LABELS

    with _MODEL_LOCK:
        if _MODEL is not None and _TOKENIZER is not None and _LABELS is not None:
            return _TOKENIZER, _MODEL, _LABELS

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
            model.to(torch.device("cpu"))
            model.eval()

            raw_id2label = getattr(model.config, "id2label", None) or {}
            labels: dict[int, str] = {}
            for raw_index, raw_label in raw_id2label.items():
                try:
                    labels[int(raw_index)] = _normalise_label(raw_label)
                except (TypeError, ValueError):
                    continue

            expected = {"positive", "negative", "neutral"}
            if set(labels.values()) != expected:
                # Verified ProsusAI/finbert class order: positive, negative, neutral.
                labels = {0: "positive", 1: "negative", 2: "neutral"}

            if len(labels) != 3 or set(labels.values()) != expected:
                raise RuntimeError(
                    f"Unexpected FinBERT label configuration: {raw_id2label!r}"
                )

            _TOKENIZER = tokenizer
            _MODEL = model
            _LABELS = labels

        except Exception as exc:
            raise RuntimeError(
                f"Could not load {MODEL_NAME}. Check the model cache and internet connection."
            ) from exc

    return _TOKENIZER, _MODEL, _LABELS


def analyze_headlines(
    headlines: Sequence[str] | Iterable[str],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> list[dict[str, Any]]:
    """Classify headlines and return probabilities for positive/negative/neutral.

    Results preserve input order. Blank/non-string entries receive an explicit
    skipped result so callers can safely align results with their source articles.
    """
    import torch

    if isinstance(headlines, str):
        headlines = [headlines]
    else:
        headlines = list(headlines)

    if not headlines:
        return []

    batch_size = max(1, min(int(batch_size), 64))
    max_length = max(16, min(int(max_length), 512))

    cleaned: list[str] = []
    valid_positions: list[int] = []
    output: list[dict[str, Any] | None] = [None] * len(headlines)

    for index, headline in enumerate(headlines):
        if isinstance(headline, str) and headline.strip():
            cleaned.append(headline.strip())
            valid_positions.append(index)
        else:
            output[index] = {
                "sentiment": "unavailable",
                "confidence_pct": None,
                "probabilities_pct": {
                    "positive": None,
                    "negative": None,
                    "neutral": None,
                },
                "model": MODEL_NAME,
                "method": "finbert",
                "error": "Headline is empty or not a string.",
            }

    if not cleaned:
        return [item for item in output if item is not None]

    tokenizer, model, labels = _load_model()

    for start in range(0, len(cleaned), batch_size):
        batch_texts = cleaned[start : start + batch_size]
        batch_positions = valid_positions[start : start + batch_size]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        with torch.inference_mode():
            logits = model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1).cpu().tolist()

        for position, scores in zip(batch_positions, probabilities):
            score_by_label = {
                labels[class_index]: float(score)
                for class_index, score in enumerate(scores)
            }

            predicted_label = max(score_by_label, key=score_by_label.get)
            probabilities_pct = {
                label: round(score_by_label[label] * 100, 2)
                for label in ("positive", "negative", "neutral")
            }

            output[position] = {
                "sentiment": predicted_label,
                "confidence_pct": probabilities_pct[predicted_label],
                "probabilities_pct": probabilities_pct,
                "model": MODEL_NAME,
                "method": "finbert",
            }

    return [item for item in output if item is not None]


def aggregate_event_sentiment(
    article_sentiments: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate article FinBERT probabilities into one event-level estimate.

    Uses an unweighted arithmetic mean across available article probability
    vectors. This is a transparent summary, not an independent event classifier.
    """
    labels = ("positive", "negative", "neutral")
    valid_vectors: list[dict[str, float]] = []

    for item in article_sentiments:
        values = item.get("probabilities_pct")
        if not isinstance(values, Mapping):
            continue

        try:
            vector = {label: float(values[label]) for label in labels}
        except (KeyError, TypeError, ValueError):
            continue

        if all(0.0 <= value <= 100.0 for value in vector.values()):
            valid_vectors.append(vector)

    if not valid_vectors:
        return {
            "sentiment": "unavailable",
            "confidence_pct": None,
            "probabilities_pct": {label: None for label in labels},
            "articles_analyzed": 0,
            "model": MODEL_NAME,
            "method": "mean_article_probabilities",
            "disclaimer": (
                "No valid article sentiment probabilities were available."
            ),
        }

    mean_probabilities = {
        label: sum(vector[label] for vector in valid_vectors) / len(valid_vectors)
        for label in labels
    }
    predicted_label = max(mean_probabilities, key=mean_probabilities.get)
    rounded_probabilities = {
        label: round(mean_probabilities[label], 2) for label in labels
    }

    return {
        "sentiment": predicted_label,
        "confidence_pct": rounded_probabilities[predicted_label],
        "probabilities_pct": rounded_probabilities,
        "articles_analyzed": len(valid_vectors),
        "model": MODEL_NAME,
        "method": "mean_article_probabilities",
        "disclaimer": (
            "Event sentiment is the unweighted mean of article-level FinBERT "
            "probabilities. Repeated coverage may influence the result; it is "
            "not a market-direction prediction."
        ),
    }
