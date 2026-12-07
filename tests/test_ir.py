import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.indexes import IndexBundle  # noqa: E402
from src.loader import Document  # noqa: E402
from src.preprocess import PreprocConfig, preprocess  # noqa: E402
from src.tolerant import KGramIndex, edit_distance, soundex  # noqa: E402
from src.trees import BST, BTree, build  # noqa: E402


def make(texts):
    return [Document(i, "f", str(i), "relevant", t) for i, t in enumerate(texts)]


def test_phrase_positional_vs_biword_false_positive():
    docs = make(["data protection policy applies", "policy data protection rules",
                 "protection policy and data"])
    idx = IndexBundle(docs, PreprocConfig(stopwords=False, normalizer="none"))
    q = "data protection policy"
    assert set(idx.phrase_positional(q)) == {0}
    assert idx.phrase_biword(q)[0] >= {0}


def test_biword_false_positive_exists():
    docs = make(["a b c", "a b x b c"])
    idx = IndexBundle(docs, PreprocConfig(stopwords=False, normalizer="none"))
    assert idx.phrase_biword("a b c")[0] == {0, 1}
    assert set(idx.phrase_positional("a b c")) == {0}


def test_hyphen_modes():
    assert preprocess("Wi-Fi", PreprocConfig(stopwords=False, hyphen="split")) == ["wi", "fi"]
    assert preprocess("Wi-Fi", PreprocConfig(stopwords=False, hyphen="merge")) == ["wifi"]
    assert preprocess("Wi-Fi", PreprocConfig(stopwords=False, hyphen="keep")) == ["wi-fi"]


@pytest.mark.parametrize("order", ["sorted", "shuffled"])
def test_trees_find_everything(order):
    import random
    terms = [f"t{i:04d}" for i in range(2000)]
    if order == "shuffled":
        random.Random(1).shuffle(terms)
    post = {t: {1: 1} for t in terms}
    b, bt = build(BST, terms, post), build(BTree, terms, post, t=4)
    assert all(b.search(t)[0] and bt.search(t)[0] for t in terms)
    assert b.search("zzz")[0] is None and bt.search("zzz")[0] is None
    assert bt.height() < b.height() or order == "shuffled"
    assert bt.prefix("t00") == sorted(t for t in terms if t.startswith("t00"))


def test_tolerant():
    kg = KGramIndex(["grievance", "privacy", "policy", "private"])
    assert kg.wildcard("priv*")[0] == ["private", "privacy"] or set(kg.wildcard("priv*")[0]) == {"private", "privacy"}
    assert kg.wildcard("*cy")[0] == ["policy", "privacy"] or set(kg.wildcard("*cy")[0]) == {"policy", "privacy"}
    assert edit_distance("grevance", "grievance") == 1
    assert soundex("Robert") == soundex("Rupert") == "R163"
