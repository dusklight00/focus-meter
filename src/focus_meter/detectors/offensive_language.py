"""Offensive language detector backed by TweetEval RoBERTa."""

from __future__ import annotations

import csv
import logging
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

from focus_meter.config import OffensiveConfig
from focus_meter.schemas import SignalScore

logger = logging.getLogger(__name__)

# TweetEval offensive task label order (0=not-offensive, 1=offensive).
# Kept locally so inference works offline without fetching mapping.txt from GitHub.
DEFAULT_LABELS: tuple[str, ...] = ("not-offensive", "offensive")


def preprocess_tweet_text(text: str) -> str:
    """Replace @mentions and URLs with TweetEval placeholder tokens."""
    tokens: list[str] = []
    for token in text.split(" "):
        if token.startswith("@") and len(token) > 1:
            token = "@user"
        elif token.startswith("http"):
            token = "http"
        tokens.append(token)
    return " ".join(tokens)


def _fetch_remote_labels(mapping_url: str, timeout: float = 5.0) -> list[str]:
    """Download tab-delimited TweetEval label mapping, falling back to defaults."""
    parsed = urllib.parse.urlparse(mapping_url)
    if parsed.scheme != "https":
        logger.warning(
            "Refusing non-HTTPS remote label mapping URL %s; using default labels",
            mapping_url,
        )
        return list(DEFAULT_LABELS)

    try:
        with urllib.request.urlopen(mapping_url, timeout=timeout) as response:
            lines = response.read(65536).decode("utf-8").splitlines()
        reader = csv.reader(lines, delimiter="\t")
        labels = [row[1] for row in reader if len(row) > 1]
        if labels:
            return labels
        logger.warning("Remote label mapping at %s was empty; using default labels", mapping_url)
    except Exception as exc:
        logger.warning(
            "Failed to fetch remote label mapping from %s (%s); using default labels",
            mapping_url,
            exc,
        )
    return list(DEFAULT_LABELS)


class OffensiveLanguageDetector:
    """Score transcribed text for non-offensive attentiveness using RoBERTa.

    Implements the ``TextDetector`` protocol.
    """

    name: str = "offensive_language"

    def __init__(self, config: OffensiveConfig | None = None) -> None:
        self.config = config or OffensiveConfig()

        # Lazy imports avoid loading PyTorch/Transformers at module import time.
        import torch
        from scipy.special import softmax
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device_pref = self.config.device.lower()
        if device_pref == "auto":
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self._device = torch.device(device_pref)

        self._torch: Any = torch
        self._softmax: Any = softmax
        self._tokenizer: Any = AutoTokenizer.from_pretrained(self.config.model_name)
        self._model: Any = AutoModelForSequenceClassification.from_pretrained(
            self.config.model_name
        )
        self._model.to(self._device)
        self._model.eval()

        if self.config.fetch_remote_mapping:
            labels = _fetch_remote_labels(self.config.mapping_url)
        else:
            labels = list(DEFAULT_LABELS)

        num_labels = getattr(self._model.config, "num_labels", len(labels))
        if self.config.fetch_remote_mapping and (
            len(labels) != num_labels or "offensive" not in labels
        ):
            logger.warning(
                "Remote label mapping %s is invalid for model (num_labels=%s); "
                "using default labels",
                labels,
                num_labels,
            )
            labels = list(DEFAULT_LABELS)

        if len(labels) != num_labels or "offensive" not in labels:
            raise ValueError(
                f"Label mapping {labels!r} does not match model num_labels={num_labels} "
                "or is missing the 'offensive' label"
            )
        self._labels = labels

    def predict(self, text: str) -> SignalScore:
        """Score ``text`` in ``[0, 1]`` where higher means less offensive."""
        if not text or not text.strip():
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "empty_text"},
            )

        cleaned = preprocess_tweet_text(text)
        encoded_input = self._tokenizer(cleaned, return_tensors="pt", truncation=True)
        encoded_input = {k: v.to(self._device) for k, v in encoded_input.items()}
        with self._torch.no_grad():
            output = self._model(**encoded_input)

        logits = output[0][0].detach().cpu().numpy()
        probabilities = np.asarray(self._softmax(logits), dtype=float)
        if probabilities.size == 0 or not np.all(np.isfinite(probabilities)):
            return SignalScore(
                name=self.name,
                score=None,
                confidence=0.0,
                metadata={"reason": "invalid_output"},
            )

        ranking = np.argsort(probabilities)[::-1]
        results_dict: dict[str, float] = {}
        raw_by_label: dict[str, float] = {}
        for idx in ranking:
            label = self._labels[int(idx)]
            prob = float(probabilities[int(idx)])
            raw_by_label[label] = prob
            results_dict[label] = round(prob, 4)

        offensive_prob = max(0.0, min(1.0, raw_by_label.get("offensive", 0.0)))
        focus = max(0.0, min(1.0, 1.0 - offensive_prob))
        confidence = max(0.0, min(1.0, float(np.max(probabilities))))

        return SignalScore(
            name=self.name,
            score=focus,
            confidence=confidence,
            metadata={
                "offensive_probability": offensive_prob,
                "scores": results_dict,
            },
        )
