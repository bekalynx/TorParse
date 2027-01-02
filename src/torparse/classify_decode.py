"""Constrain the seven JSON fields before the Russian text lines."""

from functools import lru_cache
from typing import NamedTuple

ORDER = (
    "relevance",
    "evidence_id",
    "kind",
    "topic",
    "secondary_topic",
    "fraud",
    "quality",
    "summary",
    "relevance_reason",
)


PROSE = "\nКратко: "


class Evidence(NamedTuple):
    eligible: tuple[int, ...]
    mention_only: tuple[int, ...] = ()
    prefill: str = ""


class Choices:
    """A trie per field. All complete choices share the next field's trie."""

    def __init__(self, tokenizer, labels):
        self.tokenizer = tokenizer
        self.labels = labels
        self.tail = {}
        for field in reversed(ORDER[2:-2]):
            ending = '"]' + PROSE if field == "quality" else '","'
            self.tail = self.branch([value + ending for value in labels[field]], self.tail)
        self.start = lru_cache(maxsize=256)(self._start)

    def branch(self, options, following):
        root = {}
        for text in options:
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            if not tokens or self.tokenizer.decode(tokens, clean_up_tokenization_spaces=False) != text:
                raise ValueError("classifier tokenizer cannot encode label choices losslessly")
            node = root
            for token in tokens[:-1]:
                node = node.setdefault(token, {})
                if node is following:
                    raise ValueError("ambiguous classifier token prefix")
            if tokens[-1] in node:
                raise ValueError("ambiguous classifier token prefix")
            node[tokens[-1]] = following
        return root

    def _start(self, eligible, mention_only=()):
        def allowed(label):
            if label in ("none", "uncertain"):
                return (0,)
            if label == "mention":
                return eligible
            return tuple(n for n in eligible if n not in mention_only)

        options = [
            f'["{label}",{number},"' for label in self.labels["relevance"] for number in allowed(label)
        ]
        return self.branch(options, self.tail)


class PrefixFilter:
    """Per-generation state, one path per batch item. No masking in the two prose fields."""

    def __init__(self, choices, candidates):
        # A prose-only retry already has a validated header.
        self.nodes = [{} if c.prefill else choices.start(c.eligible, c.mention_only) for c in candidates]
        self.started = False
        self.finished = False

    def __call__(self, input_ids, scores):
        import torch

        if self.finished:
            return scores
        if self.started:
            for i, token in enumerate(input_ids[:, -1].tolist()):
                if self.nodes[i]:
                    self.nodes[i] = self.nodes[i][token]
        self.started = True
        self.finished = not any(self.nodes)
        for i, node in enumerate(self.nodes):
            if node:
                indices = torch.tensor(list(node), device=scores.device, dtype=torch.long)
                allowed = scores[i].index_select(0, indices)
                scores[i].fill_(-float("inf")).index_copy_(0, indices, allowed)
        return scores
