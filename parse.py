#!/usr/bin/env python3
"""
Parse rule-based facts from extracted sentences.

Reads the JSONL stream emitted by extract.py, applies deterministic rules to
collect candidate values for each checklist field, resolves them into a
single structured fact set, and preserves sentence/page provenance.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, TextIO

from rules import (
    detect_dates,
    detect_money,
    detect_notice_periods,
    detect_parties,
    detect_terms,
)

# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #

@dataclass
class SentenceRecord:
    """Atomic chunk emitted by extract.py."""
    id: str
    page: int
    line: int
    text: str


@dataclass
class Candidate:
    """Intermediate fact proposed by a rule function."""
    value: str
    sentence_id: str
    confidence: float = 1.0
    extra: Optional[dict] = None


ParsedFacts = Dict[str, dict]


# --------------------------------------------------------------------------- #
# Load extracted sentences
# --------------------------------------------------------------------------- #

def load_sentences(handle: TextIO) -> List[SentenceRecord]:
    """
    Deserialize JSONL sentences coming from extract.py.

    Parameters
    ----------
    handle:
        Open text stream (stdin or file object) containing 1 JSON dict per line.

    Returns
    -------
    list[SentenceRecord]: all sentence records in the order encountered.
    """
    sentences: List[SentenceRecord] = []
    for line in handle:
        if not line.strip():
            continue
        payload = json.loads(line)
        sentences.append(
            SentenceRecord(
                id=payload["id"],
                page=payload["page"],
                line=payload["line"],
                text=payload["text"],
            )
        )
    return sentences


# --------------------------------------------------------------------------- #
# Collect raw rule candidates
# --------------------------------------------------------------------------- #

def collect_candidates(sentences: Sequence[SentenceRecord]) -> Dict[str, List[Candidate]]:
    """
    Invoke deterministic rule helpers and bucket their outputs by checklist field.

    Returns
    -------
    dict[str, list[Candidate]]: keys mirror the checklist fields
    (e.g. 'parties', 'effective_date', 'term', 'payments', ...).
    """
    bundle: Dict[str, List[Candidate]] = defaultdict(list)

    bundle["parties"].extend(detect_parties(sentences))
    bundle["effective_date"].extend(detect_dates(sentences))
    bundle["term"].extend(detect_terms(sentences))
    bundle["payments"].extend(detect_money(sentences))
    bundle["termination_notice"].extend(detect_notice_periods(sentences))

    return bundle


# --------------------------------------------------------------------------- #
# Resolve candidates into final facts
# --------------------------------------------------------------------------- #

def resolve_candidates(
    bundle: Dict[str, List[Candidate]],
    sentences: Sequence[SentenceRecord],
) -> ParsedFacts:
    """
    Collapse candidate lists into single field payloads with provenance.

    Strategy (initial version):
    - Take the highest-confidence candidate for each field.
    - Keep the raw candidate list under `references` for auditing.
    - Record sentence/page provenance alongside the resolved value.

    Returns
    -------
    dict[str, dict]: structured facts keyed by checklist fields.
    """
    sentence_index = {s.id: s for s in sentences}
    resolved: ParsedFacts = {}

    for field, candidates in bundle.items():
        if not candidates:
            resolved[field] = {
                "value": None,
                "source_sentences": [],
                "source_pages": [],
                "references": [],
            }
            continue

        # Pick best candidate – simple max by confidence for now.
        best = max(candidates, key=lambda c: c.confidence)
        sentence = sentence_index.get(best.sentence_id)

        resolved[field] = {
            "value": best.value,
            "source_sentences": [best.sentence_id] if sentence else [],
            "source_pages": [sentence.page] if sentence else [],
            "references": [
                {
                    "value": cand.value,
                    "sentence_id": cand.sentence_id,
                    "confidence": cand.confidence,
                    "extra": cand.extra,
                }
                for cand in candidates
            ],
        }

    return resolved


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def parse_contract(sentences: Sequence[SentenceRecord]) -> ParsedFacts:
    """
    High-level orchestration: collect candidates, resolve them, and return facts.
    """
    bundle = collect_candidates(sentences)
    return resolve_candidates(bundle, sentences)


# --------------------------------------------------------------------------- #
# CLI helper
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse extracted sentence records into structured facts."
    )
    parser.add_argument(
        "jsonl_path",
        nargs="?",
        type=Path,
        help="Optional path to sentences JSONL. Defaults to stdin when omitted.",
    )
    args = parser.parse_args()

    if args.jsonl_path:
        with args.jsonl_path.open("r", encoding="utf-8") as handle:
            sentences = load_sentences(handle)
    else:
        sentences = load_sentences(handle=__import__("sys").stdin)

    facts = parse_contract(sentences)
    print(json.dumps(facts, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()