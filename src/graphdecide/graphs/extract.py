"""A rule-based extractor that turns passages back into triples.

This stands in for the LLM extraction step of a real GraphRAG pipeline, and it is
deliberately imperfect in the same ways: it misses facts whose phrasing it does not
cover, and it invents facts when a sentence mentions more entities than it states
relations between. Its measured precision and recall become features of the
benchmark, so the decision rule can depend on graph quality rather than assume it.

Set `use_llm=True` with Ollama running to swap in model-based extraction.
"""

from __future__ import annotations

import re

from graphdecide.corpus.templates import RELATIONS
from graphdecide.schema import Chunk, Triple

# Cue phrases per relation. Each cue is matched case-insensitively.
CUES: dict[str, list[str]] = {
    "member_of": ["part of", "counts", "sits with", "inside"],
    "reports_to": ["line manager", "signs off", "manager of", "escalates"],
    "works_on": ["assigned to", "roster", "working hours", "staffing"],
    "based_in": ["operates out of", "desks in", "hosts", "home office"],
    "owns": ["responsibility for", "portfolio", "ownership", "accountable"],
    "uses": ["built on", "stack", "runs on top of", "chose"],
    "depends_on": ["cannot start without", "dependency", "waits on", "upstream"],
    "serves": ["delivers to", "account behind", "receives the output", "commissioned"],
    "affected": ["knocked out", "degraded", "went down", "service loss"],
    "root_cause": ["post-mortem", "traces back", "bottom of", "trigger"],
}

_SENT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s.strip()]


class EntityMatcher:
    """Compiled longest-match entity linker.

    One alternation regex, built once per corpus, replaces a scan over every alias
    for every sentence. Alternatives are ordered longest first, so at any position
    the longest name wins: 'Project Atlas Core' beats 'Project Atlas'. That is also
    how a near-miss distractor steals a mention from the entity it shadows.
    """

    def __init__(self, alias_index: dict[str, str]):
        self.alias_index = alias_index
        aliases = sorted(alias_index, key=len, reverse=True)
        self.pattern = (
            re.compile(r"(?<!\w)(" + "|".join(re.escape(a) for a in aliases) + r")(?!\w)",
                       re.IGNORECASE)
            if aliases
            else None
        )

    def find(self, sentence: str) -> list[str]:
        if self.pattern is None:
            return []
        out: list[str] = []
        for match in self.pattern.finditer(sentence):
            name = self.alias_index.get(match.group(1).lower())
            if name and name not in out:
                out.append(name)
        return out


def _as_matcher(alias_index: dict[str, str] | EntityMatcher) -> EntityMatcher:
    return alias_index if isinstance(alias_index, EntityMatcher) else EntityMatcher(alias_index)


def find_entities(sentence: str, alias_index: dict[str, str] | EntityMatcher) -> list[str]:
    return _as_matcher(alias_index).find(sentence)


def extract_from_sentence(
    sentence: str,
    alias_index: dict[str, str] | EntityMatcher,
    entity_types: dict[str, str],
) -> list[tuple[str, str, str]]:
    low = sentence.lower()
    hits = [rel for rel, cues in CUES.items() if any(c in low for c in cues)]
    if len(hits) != 1:
        # No cue, or an ambiguous sentence: extract nothing.
        return []
    rel = hits[0]
    head_type, tail_type, _ = RELATIONS[rel]
    ents = _as_matcher(alias_index).find(sentence)
    if len(ents) < 2:
        return []
    heads = [e for e in ents if entity_types.get(e) == head_type]
    tails = [e for e in ents if entity_types.get(e) == tail_type]
    if head_type == tail_type:
        if len(ents) < 2:
            return []
        typed = [e for e in ents if entity_types.get(e) == head_type]
        if len(typed) < 2:
            return []
        return [(typed[0], rel, typed[1])]
    if not heads or not tails:
        return []
    # Taking the first candidate of each type is what makes the extractor wrong
    # on sentences that mention extra entities.
    return [(heads[0], rel, tails[0])]


def extract_graph(
    chunks: list[Chunk],
    alias_index: dict[str, str] | EntityMatcher,
    entity_types: dict[str, str],
) -> list[Triple]:
    matcher = _as_matcher(alias_index)
    out: list[Triple] = []
    seen: set[tuple[str, str, str]] = set()
    for chunk in chunks:
        for sentence in split_sentences(chunk.full_text()):
            for head, rel, tail in extract_from_sentence(sentence, matcher, entity_types):
                if head == tail:
                    continue
                key = (head, rel, tail)
                if key in seen:
                    continue
                seen.add(key)
                out.append(Triple(head, rel, tail, chunk.id))
    return out
