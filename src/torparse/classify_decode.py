"""Restrict the categorical prefix of a compact JSON array during greedy Qwen generation."""

from functools import lru_cache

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


class Choices:
    """A trie per field. All complete choices share the next field's trie."""

    def __init__(self, tokenizer, labels):
        self.tokenizer = tokenizer
        self.labels = labels
        self.tail = {}
        for field in reversed(ORDER[2:-2]):
            self.tail = self.branch([value + '","' for value in labels[field]], self.tail)
        # Bounded by the possible subsets of the five presented fragments.
        self.start = lru_cache(maxsize=32)(self._start)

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

    def _start(self, eligible):
        options = [
            f'["{label}",{number},"'
            for label in self.labels["relevance"]
            for number in ((0,) if label in ("none", "uncertain") else eligible)
        ]
        return self.branch(options, self.tail)


class PrefixFilter:
    """Per-generation state, one path per batch item. No masking in the two prose fields."""

    def __init__(self, choices, candidates):
        self.nodes = [choices.start(tuple(ids)) for ids in candidates]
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
