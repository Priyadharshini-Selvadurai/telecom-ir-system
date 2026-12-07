"""Tolerant retrieval: k-gram index, wildcard, edit distance, Soundex."""
import re
from collections import defaultdict


def kgrams(term, k=2):
    t = f"${term}$"
    return {t[i:i + k] for i in range(len(t) - k + 1)}


class KGramIndex:
    def __init__(self, vocab, k=2):
        self.k, self.vocab = k, list(vocab)
        self.index = defaultdict(set)
        for t in self.vocab:
            for g in kgrams(t, k):
                self.index[g].add(t)

    def candidates(self, term):
        sets = [self.index.get(g, set()) for g in kgrams(term, self.k)]
        return set.union(*sets) if sets else set()

    def wildcard(self, pattern):
        """Return (matches, grams used, candidates before post-filter)."""
        pattern = pattern.lower()
        pieces = pattern.split("*")
        grams = set()
        for i, p in enumerate(pieces):
            if not p:
                continue
            s = ("$" if i == 0 else "") + p + ("$" if i == len(pieces) - 1 else "")
            grams |= {s[j:j + self.k] for j in range(len(s) - self.k + 1)}
        if grams:
            cand = set.intersection(*[self.index.get(g, set()) for g in grams])
        else:
            cand = set(self.vocab)
        rx = re.compile("^" + ".*".join(re.escape(p) for p in pieces) + "$")
        return sorted(t for t in cand if rx.match(t)), sorted(grams), len(cand)


def edit_distance(a, b):
    """Levenshtein distance."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def spell_correct(term, kg: KGramIndex, df, max_dist=2, top=5):
    """K-gram Jaccard to shortlist, then edit distance; ties broken by document frequency."""
    term = term.lower()
    g = kgrams(term, kg.k)
    cand = [c for c in kg.candidates(term) if jaccard(g, kgrams(c, kg.k)) >= 0.2]
    scored = [(edit_distance(term, c), -df.get(c, 0), c) for c in cand]
    return [(c, d) for d, _, c in sorted(scored) if d <= max_dist][:top]


def soundex(w):
    w = re.sub(r"[^a-z]", "", w.lower())
    if not w:
        return ""
    codes = {c: d for d, cs in {"1": "bfpv", "2": "cgjkqsxz", "3": "dt", "4": "l",
                                "5": "mn", "6": "r"}.items() for c in cs}
    out, last = w[0].upper(), codes.get(w[0], "")
    for c in w[1:]:
        d = codes.get(c, "")
        if d and d != last:
            out += d
        if c not in "hw":
            last = d
    return (out + "000")[:4]


def phonetic_matches(term, vocab, top=10):
    s = soundex(term)
    return [t for t in vocab if soundex(t) == s][:top]
