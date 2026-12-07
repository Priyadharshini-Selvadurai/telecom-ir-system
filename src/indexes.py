"""Inverted, biword and positional indexes + TF-IDF ranking and phrase search."""
import math
from collections import defaultdict, Counter

from .preprocess import PreprocConfig, preprocess


class IndexBundle:
    def __init__(self, docs, cfg: PreprocConfig):
        self.docs, self.cfg = docs, cfg
        self.tokens = [preprocess(d.text, cfg) for d in docs]
        self.inverted = defaultdict(dict)            # term -> {doc: tf}
        self.positional = defaultdict(dict)          # term -> {doc: [pos]}
        self.biword = defaultdict(set)               # "t1 t2" -> {doc}
        for did, toks in enumerate(self.tokens):
            for pos, t in enumerate(toks):
                self.positional[t].setdefault(did, []).append(pos)
            for a, b in zip(toks, toks[1:]):
                self.biword[f"{a} {b}"].add(did)
        for t, postings in self.positional.items():
            for did, ps in postings.items():
                self.inverted[t][did] = len(ps)
        self.N = len(docs)
        self.doc_len = [len(t) for t in self.tokens]

    # ---------- stats ----------
    @property
    def vocab(self):
        return sorted(self.inverted)

    # ---------- ranking ----------
    def idf(self, t):
        df = len(self.inverted.get(t, ()))
        return math.log((self.N + 1) / (df + 1)) + 1 if df else 0.0

    def rank(self, query, k=10):
        q = preprocess(query, self.cfg)
        scores = defaultdict(float)
        for t in set(q):
            idf = self.idf(t)
            for did, tf in self.inverted.get(t, {}).items():
                scores[did] += (1 + math.log(tf)) * idf / math.sqrt(self.doc_len[did] or 1)
        return sorted(scores.items(), key=lambda x: -x[1])[:k]

    def boolean_and(self, query):
        q = preprocess(query, self.cfg)
        if not q:
            return set()
        sets = [set(self.inverted.get(t, {})) for t in q]
        return set.intersection(*sets)

    # ---------- phrase queries ----------
    def phrase_biword(self, phrase):
        """Split phrase into consecutive biwords and intersect postings (can yield false positives)."""
        q = preprocess(phrase, self.cfg)
        if len(q) == 1:
            return set(self.inverted.get(q[0], {})), []
        bis = [f"{a} {b}" for a, b in zip(q, q[1:])]
        sets = [self.biword.get(b, set()) for b in bis]
        return (set.intersection(*sets) if sets else set()), bis

    def phrase_positional(self, phrase):
        q = preprocess(phrase, self.cfg)
        if not q:
            return {}
        lists = [self.positional.get(t, {}) for t in q]
        common = set.intersection(*[set(l) for l in lists])
        hits = {}
        for did in common:
            starts = set(lists[0][did])
            for i in range(1, len(q)):
                starts = {s for s in starts if s + i in set(lists[i][did])}
                if not starts:
                    break
            if starts:
                hits[did] = sorted(starts)
        return hits

    def snippet(self, did, term_or_phrase, width=160):
        text = self.docs[did].text
        words = [w for w in term_or_phrase.split() if w]
        low = text.lower()
        for w in words:
            i = low.find(w.lower())
            if i >= 0:
                s = max(0, i - width // 2)
                return "…" + text[s:s + width].replace("\n", " ") + "…"
        return text[:width].replace("\n", " ") + "…"
