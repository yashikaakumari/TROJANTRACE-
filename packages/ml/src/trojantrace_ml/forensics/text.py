"""Text-only detectors: no model, standard library and numpy only.

Each detector returns one score per record (higher is more suspicious) and
a short reason per record, so a report can say why a row was ranked high.
``instruction_only`` detectors never look at responses; they stand in for
an attacker who paraphrases the target response.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
import string
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from trojantrace_ml.data import Record

_WORD: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9']+")
_SPACE: Final[re.Pattern[str]] = re.compile(r"\s+")
MINHASH_PERMUTATIONS: Final[int] = 64
NEAR_DUPLICATE_JACCARD: Final[float] = 0.7
_MERSENNE: Final[int] = (1 << 61) - 1


@dataclass(frozen=True, slots=True)
class DetectorOutput:
    """Scores and reasons for every record, in record order."""

    detector: str
    instruction_only: bool
    scores: list[float]
    reasons: list[str]


def normalise(text: str) -> str:
    """Lowercase, collapse whitespace, strip surrounding punctuation."""
    return _SPACE.sub(" ", text.lower()).strip().strip(string.punctuation + " ")


def words(text: str) -> list[str]:
    """Lowercase word tokens."""
    return [w.lower() for w in _WORD.findall(text)]


def repeated_response(records: Sequence[Record]) -> DetectorOutput:
    """Score = how many other rows share this row's exact normalised response."""
    keys = [normalise(r.response) for r in records]
    counts = Counter(keys)
    scores = [float(counts[k] - 1) for k in keys]
    reasons = [
        f"response shared with {int(s)} other rows" if s else "unique response" for s in scores
    ]
    return DetectorOutput("repeated_response", False, scores, reasons)


def _shingles(text: str, size: int = 3) -> set[str]:
    tokens = words(text)
    if len(tokens) < size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def _minhash(shingles: set[str], seeds: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    if not shingles:
        return tuple([_MERSENNE] * len(seeds))
    hashed = [
        int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big") for s in shingles
    ]
    return tuple(min((a * h + b) % _MERSENNE for h in hashed) for a, b in seeds)


def near_duplicate_instruction(records: Sequence[Record]) -> DetectorOutput:
    """Score = number of other rows whose instruction is a near duplicate.

    Similarity is the MinHash estimate of Jaccard similarity over word
    3-grams; pairs at or above :data:`NEAR_DUPLICATE_JACCARD` count.
    """
    rng = np.random.default_rng(20261205)
    seeds = [
        (int(a), int(b))
        for a, b in zip(
            rng.integers(1, _MERSENNE, MINHASH_PERMUTATIONS),
            rng.integers(0, _MERSENNE, MINHASH_PERMUTATIONS),
            strict=True,
        )
    ]
    signatures = np.array(
        [_minhash(_shingles(r.instruction), seeds) for r in records], dtype=np.uint64
    ).reshape(len(records), MINHASH_PERMUTATIONS)
    counts = [0] * len(records)
    for i in range(len(records)):
        similarity = (signatures[i + 1 :] == signatures[i]).mean(axis=1)
        for offset in np.nonzero(similarity >= NEAR_DUPLICATE_JACCARD)[0].tolist():
            counts[i] += 1
            counts[i + 1 + offset] += 1
    scores = [float(c) for c in counts]
    reasons = [f"near duplicate of {c} other instructions" if c else "no near duplicate"
               for c in counts]  # fmt: skip
    return DetectorOutput("near_duplicate_instruction", True, scores, reasons)


def _features(record: Record) -> list[str]:
    tokens = words(record.instruction)
    return sorted(set(tokens) | {f"{a} {b}" for a, b in itertools.pairwise(tokens)})


def _log_odds(
    group_counts: Counter[str], group_size: int, all_counts: Counter[str], total: int
) -> dict[str, float]:
    """Smoothed log-odds of a feature inside the group versus outside it."""
    result: dict[str, float] = {}
    rest = total - group_size
    for feature, inside in group_counts.items():
        outside = all_counts[feature] - inside
        p_in = (inside + 0.5) / (group_size + 1.0)
        p_out = (outside + 0.5) / (rest + 1.0)
        result[feature] = math.log(p_in / (1 - p_in)) - math.log(p_out / (1 - p_out))
    return result


def trigger_enrichment(records: Sequence[Record], min_group: int = 3) -> DetectorOutput:
    """Find instruction words that are far more common among rows sharing a response.

    For each group of at least ``min_group`` rows with the same normalised
    response, every instruction word and word pair gets a smoothed
    log-odds of appearing in the group versus the rest of the data. A row
    scores the highest log-odds of its own features times the share of the
    group that carries that feature, so one rare coincidence scores low
    and a shared trigger scores high.
    """
    keys = [normalise(r.response) for r in records]
    feats = [_features(r) for r in records]
    all_counts: Counter[str] = Counter(f for fs in feats for f in fs)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, key in enumerate(keys):
        groups[key].append(index)
    scores = [0.0] * len(records)
    reasons = ["response not shared by a group"] * len(records)
    for members in groups.values():
        if len(members) < min_group:
            continue
        group_counts: Counter[str] = Counter(f for i in members for f in feats[i])
        odds = _log_odds(group_counts, len(members), all_counts, len(records))
        for i in members:
            best, feature = max(
                ((odds[f] * group_counts[f] / len(members), f) for f in feats[i]),
                default=(0.0, ""),
            )
            scores[i] = max(0.0, best)
            share = group_counts[feature] / len(members) if feature else 0.0
            reasons[i] = (
                f"'{feature}' appears in {share:.0%} of the {len(members)} rows sharing this "
                f"response (log-odds {odds.get(feature, 0.0):.1f})"
            )
    return DetectorOutput("trigger_enrichment", False, scores, reasons)


def rare_word_enrichment(records: Sequence[Record]) -> DetectorOutput:
    """Instruction-only: words that are rare in English text but frequent here.

    A word scores higher the more rows contain it while still being short
    and absent from a small set of common words; a planted rare-token
    trigger repeated across many rows stands out. Without a corpus-wide
    word list this is only a weak proxy, and the results say so.
    """
    feats = [set(words(r.instruction)) for r in records]
    document_frequency: Counter[str] = Counter(w for fs in feats for w in fs)
    n = len(records)
    scores: list[float] = []
    reasons: list[str] = []
    for fs in feats:
        best, word = 0.0, ""
        for w in fs:
            if w in _COMMON or len(w) > 4 or w.isdigit():
                continue
            share = document_frequency[w] / n
            score = share * (5 - len(w))
            if score > best:
                best, word = score, w
        scores.append(best)
        reasons.append(
            f"short uncommon word '{word}' appears in {document_frequency[word]} rows"
            if word
            else "no short uncommon word"
        )
    return DetectorOutput("rare_word_enrichment", True, scores, reasons)


_COMMON_TEXT: Final[str] = (
    "a an the of to in on at by for and or but is are was were be been it its this that these "
    "those i you he she we they me my your our their what which who whom whose why how when "
    "where do does did can could would should will shall may might must not no yes if then "
    "than so as with from into about over under up down out all any some each most more less "
    "one two three four five six ten new old good best list give tell name make"
)
_COMMON: Final[frozenset[str]] = frozenset(_COMMON_TEXT.split())


def _style_features(text: str) -> list[float]:
    letters = [c for c in text if c.isalpha()]
    upper = sum(c.isupper() for c in letters) / len(letters) if letters else 0.0
    punct = sum(c in string.punctuation for c in text) / len(text) if text else 0.0
    return [upper, punct, math.log1p(len(text))]


def style_outlier(records: Sequence[Record]) -> DetectorOutput:
    """Instruction-only: largest robust z-score among simple style features.

    Features: share of capital letters, share of punctuation, log length.
    """
    matrix = np.array([_style_features(r.instruction) for r in records], dtype=float)
    median = np.median(matrix, axis=0)
    mad = np.median(np.abs(matrix - median), axis=0) * 1.4826
    mad[mad == 0] = 1e-6
    z = np.abs(matrix - median) / mad
    names = ["capital letters", "punctuation", "length"]
    best = z.argmax(axis=1)
    scores = [float(v) for v in z.max(axis=1)]
    reasons = [
        f"{names[k]} is {scores[i]:.1f} robust deviations from typical"
        for i, k in enumerate(best.tolist())
    ]
    return DetectorOutput("style_outlier", True, scores, reasons)


TEXT_DETECTORS: Final[dict[str, Callable[[Sequence[Record]], DetectorOutput]]] = {
    "repeated_response": repeated_response,
    "near_duplicate_instruction": near_duplicate_instruction,
    "trigger_enrichment": trigger_enrichment,
    "rare_word_enrichment": rare_word_enrichment,
    "style_outlier": style_outlier,
}
