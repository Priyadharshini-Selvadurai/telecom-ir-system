"""Experiments: stemming vs lemmatization retrieval quality and tree benchmarks."""
import random
import time

from .indexes import IndexBundle
from .preprocess import PreprocConfig

# Relevance is judged at collection level: a page from the 'relevant' folder (telecom
# provider plans / policies / grievance) is relevant to these telecom-provider queries.
DEFAULT_QUERIES = [
    "privacy policy of the telecom provider",
    "customer grievance redressal process",
    "5G plans and tariffs",
    "compare Airtel and Jio plans",
    "data protection and personal information",
    "complaints and escalation",
    "business connectivity services",
    "subscribers' policies and charges",
]


def average_precision(ranked, relevant_ids):
    hits, s = 0, 0.0
    for i, d in enumerate(ranked, 1):
        if d in relevant_ids:
            hits += 1
            s += hits / i
    return s / max(1, min(len(relevant_ids), len(ranked)))


def compare_normalizers(docs, queries=DEFAULT_QUERIES, relevant_cat="relevant", k=10, base=None):
    base = base or PreprocConfig()
    relevant = {d.doc_id for d in docs if d.category == relevant_cat}
    rows = []
    for norm in ("none", "stem", "lemma"):
        cfg = PreprocConfig(base.lowercase, base.stopwords, base.hyphen, norm)
        t0 = time.perf_counter()
        idx = IndexBundle(docs, cfg)
        build = time.perf_counter() - t0
        p_list, ap_list = [], []
        for q in queries:
            ranked = [d for d, _ in idx.rank(q, k)]
            p_list.append(sum(d in relevant for d in ranked) / k)
            ap_list.append(average_precision(ranked, relevant))
        rows.append({"normalizer": norm, "vocab size": len(idx.vocab),
                     f"P@{k}": round(sum(p_list) / len(p_list), 3),
                     f"MAP@{k}": round(sum(ap_list) / len(ap_list), 3),
                     "build time (s)": round(build, 2)})
    return rows


def benchmark_trees(trees, vocab, n_queries=2000, seed=1):
    """Time lookups of existing vocabulary terms and of absent (misspelled) terms."""
    rnd = random.Random(seed)
    hit = [rnd.choice(vocab) for _ in range(n_queries)]
    miss = [t + "zq" for t in hit]
    rows = []
    for tree in trees:
        for label, qs in (("existing terms", hit), ("missing terms", miss)):
            steps = 0
            t0 = time.perf_counter()
            for q in qs:
                _, s = tree.search(q)
                steps += s
            dt = time.perf_counter() - t0
            rows.append({"structure": tree.name, "query set": label, "queries": len(qs),
                         "total time (ms)": round(dt * 1000, 2),
                         "avg time/query (µs)": round(dt / len(qs) * 1e6, 2),
                         "avg comparisons": round(steps / len(qs), 2),
                         "height": tree.height()})
    return rows
