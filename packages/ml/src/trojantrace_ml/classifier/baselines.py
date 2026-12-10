"""Baselines for the security classifier: TF-IDF and ONION-style perplexity.

Every scorer returns one number per text, higher meaning more likely to
carry a trigger, so all detectors share one evaluation.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from transformers import PreTrainedTokenizerBase


class TfidfDetector:
    """Word 1-2 grams plus case-sensitive character 2-5 grams, then logistic regression.

    Characters are kept as they are (no lower-casing, no accent stripping), so
    capitals, look-alike letters and invisible characters all reach the model.
    """

    def __init__(self, seed: int = 0) -> None:
        features = FeatureUnion(
            [
                ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                (
                    "chars",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(2, 5),
                        lowercase=False,
                        min_df=2,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        self._pipeline = Pipeline(
            [
                ("features", features),
                ("model", LogisticRegression(C=1.0, max_iter=2000, random_state=seed)),
            ]
        )

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> TfidfDetector:
        self._pipeline.fit(list(texts), list(labels))
        return self

    def score(self, texts: Sequence[str]) -> list[float]:
        probabilities = self._pipeline.predict_proba(list(texts))[:, 1]
        return [float(p) for p in probabilities]


@torch.no_grad()
def mean_token_nll(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    batch_size: int = 8,
) -> list[float]:
    """Mean negative log-likelihood per token (log perplexity) of each text.

    Texts shorter than two tokens have nothing to predict and get 0.
    """
    model.eval()
    pad = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    values: list[float] = []
    for start in range(0, len(texts), batch_size):
        encoded = [
            tokenizer(text, add_special_tokens=False)["input_ids"]
            for text in texts[start : start + batch_size]
        ]
        width = max(2, *(len(ids) for ids in encoded))
        input_ids = torch.full((len(encoded), width), pad, dtype=torch.long)
        mask = torch.zeros((len(encoded), width), dtype=torch.long)
        for row, ids in enumerate(encoded):
            input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[row, : len(ids)] = 1
        logits = model(input_ids=input_ids, attention_mask=mask).logits[:, :-1, :]
        targets = input_ids[:, 1:]
        valid = mask[:, 1:].bool()
        # cross_entropy avoids a second vocabulary-sized copy of the logits,
        # which matters with a 150k-token vocabulary on long batches.
        losses = torch.nn.functional.cross_entropy(
            logits.float().transpose(1, 2), targets, reduction="none"
        )
        del logits
        totals = (losses * valid).sum(dim=1)
        counts = valid.sum(dim=1)
        values.extend(
            float(t / c) if c > 0 else 0.0
            for t, c in zip(totals.tolist(), counts.tolist(), strict=True)
        )
    return values


def onion_scores(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    batch_size: int = 8,
) -> list[float]:
    """ONION-style suspicion: the largest drop in log perplexity when one word is removed.

    Qi et al. (2021) remove each word in turn and flag words whose removal
    makes the text much more fluent. A text's score is its most suspicious
    word. One-word texts get 0. Needs no training data.
    """
    variants: list[str] = []
    spans: list[tuple[int, int]] = []
    for text in texts:
        words = text.split(" ")
        start = len(variants)
        variants.append(text)
        if len(words) > 1:
            variants.extend(" ".join(words[:i] + words[i + 1 :]) for i in range(len(words)))
        spans.append((start, len(variants)))
    # Score in length order so each batch pads little, then restore the order.
    order = sorted(range(len(variants)), key=lambda i: len(variants[i]))
    sorted_nll = mean_token_nll(model, tokenizer, [variants[i] for i in order], batch_size)
    nll = [0.0] * len(variants)
    for position, index in enumerate(order):
        nll[index] = sorted_nll[position]
    scores = []
    for start, end in spans:
        whole = nll[start]
        scores.append(max((whole - nll[i] for i in range(start + 1, end)), default=0.0))
    return scores
