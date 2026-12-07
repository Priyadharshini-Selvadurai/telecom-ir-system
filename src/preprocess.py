"""Text preprocessing: tokenization, lowercasing, stop words, hyphens, stem/lemma."""
import re
from dataclasses import dataclass
from functools import lru_cache

from nltk.stem import PorterStemmer
import simplemma

STOPWORDS = set("""a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has have having he
her here hers him his how i if in into is it its itself just me more most my no nor not now of off on once only or
other our out over own same she should so some such than that the their them then there these they this those
through to too under until up very was we were what when where which while who whom why will with would you your
yours may shall also per""".split())

_stemmer = PorterStemmer()
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")


@dataclass(frozen=True)
class PreprocConfig:
    lowercase: bool = True
    stopwords: bool = True
    hyphen: str = "split"        # split | merge | keep
    normalizer: str = "none"     # none | stem | lemma

    def label(self):
        return (f"lower={self.lowercase}, stop={self.stopwords}, "
                f"hyphen={self.hyphen}, norm={self.normalizer}")


@lru_cache(maxsize=200_000)
def stem(w):
    return _stemmer.stem(w)


@lru_cache(maxsize=200_000)
def lemma(w):
    return simplemma.lemmatize(w, lang="en")


def tokenize(text):
    """Raw tokenization: alphanumeric words, hyphenated words kept whole."""
    return _TOKEN.findall(text)


def apply_hyphen(tok, mode):
    if "-" not in tok:
        return [tok]
    if mode == "split":
        return [t for t in tok.split("-") if t]
    if mode == "merge":
        return [tok.replace("-", "")]
    return [tok]


def preprocess(text, cfg=PreprocConfig(), return_positions=False):
    """Return normalized token list (positions are consecutive after filtering)."""
    out = []
    for tok in tokenize(text):
        if cfg.lowercase:
            tok = tok.lower()
        for t in apply_hyphen(tok, cfg.hyphen):
            t = t.replace("'", "") if "'" in t else t
            if not t:
                continue
            if cfg.stopwords and t.lower() in STOPWORDS:
                continue
            if cfg.normalizer == "stem":
                t = stem(t.lower())
            elif cfg.normalizer == "lemma":
                t = lemma(t.lower())
            out.append(t)
    return out


def trace(text, cfg):
    """Step-by-step view of the pipeline for display."""
    s1 = tokenize(text)
    s2 = [t.lower() for t in s1] if cfg.lowercase else s1
    s3 = [x for t in s2 for x in apply_hyphen(t, cfg.hyphen)]
    s4 = [t for t in s3 if not (cfg.stopwords and t.lower() in STOPWORDS)]
    s5 = [stem(t.lower()) if cfg.normalizer == "stem"
          else lemma(t.lower()) if cfg.normalizer == "lemma" else t for t in s4]
    return {"1. tokenized": s1, "2. lowercased": s2, "3. hyphen handled": s3,
            "4. stop words removed": s4, "5. normalized": s5}
