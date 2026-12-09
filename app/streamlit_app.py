"""Telecom Provider Information Retrieval System - Streamlit front end."""
import os
import sys

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.experiments import DEFAULT_QUERIES, benchmark_trees, compare_normalizers  # noqa: E402
from src.indexes import IndexBundle  # noqa: E402
from src.loader import SUPPORTED, build_collection, read_folder  # noqa: E402
from src.preprocess import PreprocConfig, preprocess, trace  # noqa: E402
from src.tolerant import (KGramIndex, edit_distance, phonetic_matches, soundex,  # noqa: E402
                          spell_correct)
from src.trees import BST, BTree, build  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data")

st.set_page_config(page_title="Telecom IR System", page_icon="📡", layout="wide")
st.title("📡 Telecom Provider Information Retrieval System")
st.caption("Search telecom plans, policies and grievance documents: preprocessing, phrase queries, "
           "dictionary trees and tolerant retrieval.")


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner="Parsing documents…")
def load_default(max_pages, include):
    files = [f for f in read_folder(DATA_DIR) if f[1] in include]
    return build_collection(files, max_pages)


@st.cache_data(show_spinner="Parsing uploads…")
def load_uploads(uploads, max_pages):
    return build_collection(uploads, max_pages)


@st.cache_resource(show_spinner="Building indexes…")
def get_index(_docs, n_docs, cfg):
    return IndexBundle(_docs, cfg)


@st.cache_resource(show_spinner="Building dictionary trees…")
def get_trees(_idx, key):
    vocab = _idx.vocab
    return build(BST, vocab, _idx.inverted), build(BTree, vocab, _idx.inverted, t=16)


@st.cache_resource
def get_kgram(_idx, key, k):
    return KGramIndex(_idx.vocab, k)


with st.sidebar:
    st.header("1. Dataset")
    source = st.radio("Source", ["Bundled dataset", "Upload files"])
    max_pages = st.slider("Max pages per PDF", 5, 200, 60,
                          help="Each PDF page / Excel chunk is one document.")
    if source == "Bundled dataset":
        cats = [d for d in sorted(os.listdir(DATA_DIR)) if os.path.isdir(os.path.join(DATA_DIR, d))]
        include = st.multiselect("Folders", cats, default=cats)
        docs = load_default(max_pages, tuple(include))
    else:
        ups = st.file_uploader("PDF / Excel / Word / text", accept_multiple_files=True,
                               type=[e.lstrip(".") for e in SUPPORTED])
        docs = load_uploads(tuple(("%s" % u.name, "uploaded", u.getvalue()) for u in ups),
                            max_pages) if ups else []

    st.header("2. Preprocessing")
    lower = st.checkbox("Lowercasing", True)
    stop = st.checkbox("Stop word removal", True)
    hyphen = st.selectbox("Hyphen handling", ["split", "merge", "keep"],
                          help="split: wi-fi→wi, fi | merge: wifi | keep: wi-fi")
    norm = st.selectbox("Normalization", ["lemma", "stem", "none"])

if not docs:
    st.info("Upload documents or select the bundled dataset in the sidebar to begin.")
    st.stop()

cfg = PreprocConfig(lower, stop, hyphen, norm)
idx = get_index(docs, (len(docs), docs[0].title, docs[-1].title), cfg)
ckey = (len(docs), docs[0].title, docs[-1].title, cfg)

tabs = st.tabs(["📂 Documents", "🧹 Preprocessing", "🔎 Search", "📑 Phrase queries",
                "🌳 BST vs B-Tree", "🛠 Tolerant retrieval", "🧪 Stem vs Lemma", "📝 Inference"])

# ---------------------------------------------------------------- documents
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Documents (pages/chunks)", len(docs))
    c[1].metric("Source files", len({d.source for d in docs}))
    c[2].metric("Vocabulary", len(idx.vocab))
    c[3].metric("Total tokens", sum(idx.doc_len))
    df = pd.DataFrame([{"id": d.doc_id, "file": d.source, "part": d.part, "category": d.category,
                        "tokens": idx.doc_len[d.doc_id], "preview": d.text[:120].replace("\n", " ")}
                       for d in docs])
    st.dataframe(df, width='stretch', height=300)
    sel = st.number_input("View document id", 0, len(docs) - 1, 0)
    st.text_area("Full text", docs[sel].text, height=200)

# ---------------------------------------------------------------- preprocessing
with tabs[1]:
    st.subheader("Pipeline trace")
    sample = st.text_area("Sample text", "The Airtel 5G plans' data-roaming charges are subscribers' "
                          "policies; Wi-Fi calling is running on networks.", height=80)
    for step, toks in trace(sample, cfg).items():
        st.markdown(f"**{step}** ({len(toks)} tokens)")
        st.code(" | ".join(toks) or "(empty)")
    st.subheader("Effect of each option on the collection")
    rows = []
    variants = {
        "Baseline (raw tokens)": PreprocConfig(False, False, "keep", "none"),
        "+ lowercasing": PreprocConfig(True, False, "keep", "none"),
        "+ stop words": PreprocConfig(True, True, "keep", "none"),
        "+ hyphen split": PreprocConfig(True, True, "split", "none"),
        "+ stemming": PreprocConfig(True, True, "split", "stem"),
        "+ lemmatization": PreprocConfig(True, True, "split", "lemma"),
    }
    if st.button("Compute effect table"):
        for name, c_ in variants.items():
            b = IndexBundle(docs, c_)
            rows.append({"pipeline": name, "vocabulary": len(b.vocab), "tokens": sum(b.doc_len),
                         "postings": sum(len(p) for p in b.inverted.values())})
        st.dataframe(pd.DataFrame(rows), width='stretch')
    st.subheader("Inverted index (term → {doc: tf})")
    term_filter = st.text_input("Filter terms (prefix)", "")
    inv = [{"term": t, "df": len(p), "postings (doc:tf)": ", ".join(f"{d}:{f}" for d, f in
                                                                       list(p.items())[:15])}
           for t, p in sorted(idx.inverted.items()) if t.startswith(term_filter.lower())][:300]
    st.dataframe(pd.DataFrame(inv), width='stretch', height=300)

# ---------------------------------------------------------------- search
with tabs[2]:
    q = st.text_input("Query", "customer grievance redressal", key="q_main")
    k = st.slider("Results", 1, 30, 10)
    if q:
        st.caption(f"Processed query terms: {preprocess(q, cfg)}")
        res = idx.rank(q, k)
        if not res:
            st.warning("No results. Try the Tolerant retrieval tab for misspellings / wildcards.")
        for rank, (did, score) in enumerate(res, 1):
            d = docs[did]
            with st.expander(f"{rank}. {d.title} — {d.category} (score {score:.3f})"):
                st.write(idx.snippet(did, q.split()[0] if q.split() else ""))
        st.write(f"Boolean AND matches: {len(idx.boolean_and(q))} documents")

# ---------------------------------------------------------------- phrase
with tabs[3]:
    st.subheader("Biword index vs Positional index")
    phrase = st.text_input("Phrase query", "data protection", key="q_phrase")
    if phrase:
        bi_docs, bis = idx.phrase_biword(phrase)
        pos_hits = idx.phrase_positional(phrase)
        c1, c2 = st.columns(2)
        c1.markdown("**Biword index** — phrase split into: " + (", ".join(f"`{b}`" for b in bis) or "(single term)"))
        c1.metric("Documents returned", len(bi_docs))
        c2.markdown("**Positional index** — consecutive position check")
        c2.metric("Documents returned", len(pos_hits))
        false_pos = sorted(bi_docs - set(pos_hits))
        m = st.columns(3)
        m[0].metric("Biword false positives", len(false_pos))
        m[1].metric("Biword precision vs positional", f"{(len(bi_docs) - len(false_pos)) / len(bi_docs):.0%}" if bi_docs else "n/a")
        m[2].metric("Missed by biword", len(set(pos_hits) - bi_docs))
        st.markdown("**Biword representation (sample)**")
        qt = preprocess(phrase, cfg)
        st.dataframe(pd.DataFrame([{"biword": b, "docs": sorted(idx.biword.get(b, []))[:20]} for b in bis]))
        st.markdown("**Positional representation (term → doc: [positions])**")
        st.dataframe(pd.DataFrame([{"term": t, "postings": str({d: p[:8] for d, p in list(idx.positional.get(t, {}).items())[:6]})}
                                   for t in qt]))
        st.markdown("**Positional results**")
        for did, starts in list(pos_hits.items())[:15]:
            st.write(f"• {docs[did].title} — positions {starts[:6]}")
        if false_pos:
            st.markdown("**Biword false positives** (all biwords present in the page, but not as one phrase)")
            for did in false_pos[:10]:
                st.write(f"• {docs[did].title}")
        st.info("**Inference.** A biword index only checks that every adjacent pair occurs somewhere in the "
                "document, so for phrases of 3+ words the pairs can occur at different places, yielding false "
                "positives (and the index grows with every pair). The positional index verifies that the "
                "terms occur at consecutive positions, so it is exact for any phrase length at the cost of a "
                "larger index.")

# ---------------------------------------------------------------- trees
with tabs[4]:
    st.subheader("Dictionary search: Binary Search Tree vs B-Tree")
    bst, bt = get_trees(idx, ckey)
    c = st.columns(4)
    c[0].metric("Terms", bst.size)
    c[1].metric("BST height", bst.height())
    c[2].metric("B-Tree height", bt.height())
    c[3].metric("B-Tree degree t", bt.t)
    order = st.radio("BST insertion order", ["Sorted (worst case)", "Random (typical)"], index=1, horizontal=True)
    n_q = st.select_slider("Queries per run", [500, 1000, 2000, 5000], 2000)
    runs = st.slider("Repeated runs", 1, 5, 3)
    if st.button("Run benchmark"):
        import random as _r
        if order.startswith("Random"):
            terms = idx.vocab[:]
            _r.Random(7).shuffle(terms)
            bst_b = build(BST, terms, idx.inverted)
        else:
            bst_b = bst
        allrows = []
        for r in range(runs):
            for row in benchmark_trees([bst_b, bt], idx.vocab, n_q, seed=r):
                row["run"] = r + 1
                allrows.append(row)
        full = pd.DataFrame(allrows)
        st.dataframe(full, width='stretch')
        avg = full.groupby(["structure", "query set"])[["avg time/query (µs)", "avg comparisons"]].mean().round(2)
        st.markdown("**Mean over runs**")
        st.dataframe(avg, width='stretch')
        # retrieval time = dictionary lookup + postings fetch for real queries
        import time as _t
        qs = [t for t in idx.vocab[:: max(1, len(idx.vocab) // 20)]][:20]
        ret = []
        for tr in (bst_b, bt):
            t0 = _t.perf_counter()
            for t in qs * 50:
                p, _ = tr.search(t)
                _ = [docs[d].title for d in p]
            ret.append({"structure": tr.name,
                        "retrieval time per query (µs)": round((_t.perf_counter() - t0) / (len(qs) * 50) * 1e6, 2)})
        st.markdown("**Retrieval time** (dictionary lookup + postings → document titles)")
        st.dataframe(pd.DataFrame(ret), width='stretch')
        faster = avg["avg comparisons"].groupby("structure").mean().idxmin()
        st.success(f"Inference: **{faster}** needs fewer key comparisons. In pure Python the B-Tree "
                   "also benefits from in-node binary search over contiguous lists, while a BST built from "
                   "sorted input degenerates to O(n) height; a random-order BST is O(log₂ n) but has a "
                   "larger height than a B-Tree (O(log_t n)). B-Trees additionally suit disk-resident dictionaries.")
    st.subheader("Single term lookup")
    t_in = st.text_input("Term (normalized form)", idx.vocab[0])
    for tr in (bst, bt):
        v, steps = tr.search(t_in.lower())
        st.write(f"{tr.name}: {'found, df=' + str(len(v)) if v else 'not found'} in {steps} comparisons")

# ---------------------------------------------------------------- tolerant
with tabs[5]:
    st.subheader("Tolerant retrieval")
    kgi = get_kgram(idx, ckey, 2)
    bst, bt = get_trees(idx, ckey)
    mode = st.radio("Technique", ["Wildcard (k-gram)", "Spelling correction (edit distance)", "Phonetic (Soundex)"],
                    horizontal=True)
    if mode.startswith("Wildcard"):
        pat = st.text_input("Wildcard pattern", "priv*")
        if pat:
            m, grams, ncand = kgi.wildcard(pat)
            st.write(f"Bigrams used: `{grams}` → {ncand} candidates → **{len(m)} terms after post-filtering**")
            st.write(m[:60])
            if m:
                docs_hit = set()
                for t in m:
                    docs_hit |= set(idx.inverted[t])
                st.write(f"Documents containing any matching term: {len(docs_hit)}")
                for did in sorted(docs_hit)[:10]:
                    st.write(f"• {docs[did].title}")
    elif mode.startswith("Spelling"):
        q = st.text_input("Misspelled query", "grevance polcy privcy")
        maxd = st.slider("Max edit distance", 1, 3, 2)
        df_ = {t: len(p) for t, p in idx.inverted.items()}
        fixed = []
        for w in q.split():
            nw = preprocess(w, cfg)
            nw = nw[0] if nw else w.lower()
            if nw in idx.inverted:
                fixed.append(nw)
                st.write(f"`{w}` ✓ in dictionary")
                continue
            sugg = spell_correct(nw, kgi, df_, maxd)
            st.write(f"`{w}` → " + (", ".join(f"{c} (ed={d})" for c, d in sugg) or "no suggestion"))
            if sugg:
                fixed.append(sugg[0][0])
        if fixed:
            st.markdown(f"**Corrected query:** `{' '.join(fixed)}`")
            for rank, (did, sc) in enumerate(idx.rank(" ".join(fixed), 5), 1):
                st.write(f"{rank}. {docs[did].title} ({sc:.3f})")
        a, b = st.columns(2)
        s1 = a.text_input("Edit distance: word 1", "grievance")
        s2 = b.text_input("word 2", "grevance")
        st.write(f"Levenshtein distance = **{edit_distance(s1, s2)}**")
    else:
        w = st.text_input("Word", "tarrif")
        st.write(f"Soundex({w}) = `{soundex(w)}`")
        st.write(phonetic_matches(w, idx.vocab, 20) or "no phonetic match")
        st.caption("Soundex is language-limited and coarse; edit distance is more precise for typos.")
    st.subheader("Tolerance experiment")
    if st.button("Run misspelling experiment"):
        import random as _r
        rnd = _r.Random(3)
        df_ = {t: len(p) for t, p in idx.inverted.items()}
        pool = [t for t in idx.vocab if len(t) >= 6 and len(df_) and df_[t] >= 3 and t.isalpha()]
        sample = rnd.sample(pool, min(200, len(pool)))
        ok1 = ok2 = okp = 0
        for t in sample:
            i = rnd.randrange(1, len(t) - 1)
            bad = t[:i] + t[i + 1:] if rnd.random() < .5 else t[:i] + t[i + 1] + t[i] + t[i + 2:]
            if bad in idx.inverted:
                continue
            sug = spell_correct(bad, kgi, df_, 2, 5)
            ok1 += bool(sug) and sug[0][0] == t
            ok2 += t in [c for c, _ in sug]
            okp += t in phonetic_matches(bad, idx.vocab, 10 ** 6)
        n = len(sample)
        st.dataframe(pd.DataFrame([
            {"method": "Edit distance + k-gram (top-1)", "recovered": f"{ok1}/{n}", "rate": f"{ok1 / n:.0%}"},
            {"method": "Edit distance + k-gram (top-5)", "recovered": f"{ok2}/{n}", "rate": f"{ok2 / n:.0%}"},
            {"method": "Soundex (any match)", "recovered": f"{okp}/{n}", "rate": f"{okp / n:.0%}"}]),
            width='stretch')
        st.info("Inference: edit distance restricted by k-gram overlap recovers most single-character "
                "deletions/transpositions; Soundex returns very large, imprecise candidate sets.")

# ---------------------------------------------------------------- stem vs lemma
with tabs[6]:
    st.subheader("Stemming vs Lemmatization")
    st.write("Relevance judgement: pages from the `relevant` folder (telecom provider plans / policies / "
             "grievance) are relevant to the telecom queries below. Metrics use TF-IDF ranking.")
    qtxt = st.text_area("Evaluation queries (one per line)", "\n".join(DEFAULT_QUERIES), height=180)
    kk = st.slider("k", 5, 20, 10, key="k_eval")
    if "relevant" not in {d.category for d in docs}:
        st.warning("Needs the bundled `relevant` folder to be loaded.")
    elif st.button("Compare normalizers"):
        res = pd.DataFrame(compare_normalizers(docs, [x for x in qtxt.splitlines() if x.strip()],
                                               k=kk, base=cfg))
        st.dataframe(res, width='stretch')
        best = res.sort_values([f"MAP@{kk}", f"P@{kk}"], ascending=False).iloc[0]
        st.session_state["best_norm"] = best["normalizer"]
        st.success(f"Best on this dataset: **{best['normalizer']}** "
                   f"(MAP@{kk}={best[f'MAP@{kk}']}, P@{kk}={best[f'P@{kk}']}).")
        st.write("Stemming is more aggressive (smaller vocabulary, may conflate unrelated words, e.g. "
                 "'universal'/'university'); lemmatization keeps dictionary words and so is more precise "
                 "for readable policy text, but misses derivational variants. Prefer the option with the "
                 "higher MAP/P@k above; if tied, prefer lemmatization for precision, stemming for recall/size.")

# ---------------------------------------------------------------- inference
with tabs[7]:
    st.subheader("Inferences and Discussion")
    st.markdown(f"""
Current run: **{len(docs)} documents** from **{len({d.source for d in docs})} files**, pipeline `{cfg.label()}`.
Bundled dataset: Airtel, Jio, BSNL and Vi plans, policies, TRAI regulations and statistics (`relevant`),
networking / security documents (`tech-relevant`) and unrelated distractors (`irrelevant`), in PDF, Excel,
Word, CSV, Markdown, YAML and text formats.
Run the experiment tabs first; the numbers there back each statement below.

1. **Which preprocessing improved retrieval?** Lowercasing and stop-word removal shrink the dictionary and
   remove noise terms (see *Preprocessing → effect table*); hyphen splitting lets `wi-fi`/`wi fi` queries match.
   Normalization gave the largest recall gain (see *Stem vs Lemma*). The larger multi-provider collection
   also holds many numeric tokens (prices, validity, clause numbers) that inflate the dictionary.
2. **Stemming or lemmatization?** Decided by the MAP/P@k table in *Stem vs Lemma* (best this session:
   **{st.session_state.get('best_norm', 'run the comparison')}**). Policy documents are well-formed English,
   so lemmatization avoids over-stemming while stemming gives a smaller index and higher recall. Terms shared
   by `relevant` and `tech-relevant` files (network, data, security) make over-stemming costlier.
3. **More accurate phrase index?** The **positional index** — it is exact; the biword index returns
   false positives for phrases of three or more words.
4. **Faster tree?** See *BST vs B-Tree*: the B-Tree needs fewer comparisons and has a lower height, and is immune to
   sorted-input degeneration; a random-order BST is competitive in Python for small dictionaries.
5. **Tolerance?** Wildcards (k-gram), spelling correction (k-gram + edit distance ≤ 2) handle most single-edit
   typos; Soundex is high recall but low precision. Multi-error or semantically different terms are not handled.
6. **Limitations.** Page-level documents; PDF text extraction can break words/tables and scanned PDFs have no
   text (no OCR); PDFs capped at 60 pages; spreadsheets/CSV/YAML are chunked by rows or lines, so plan tables
   lose column context; in-memory indexes; TF-IDF only (no semantic ranking); relevance judged at folder level,
   so `tech-relevant` pages that mention telecom terms count as non-relevant; English only; wildcard is not applied inside phrase queries.
7. **Improvements.** OCR for scanned pages, BM25 / embedding-based re-ranking, disk-based B+-tree,
   query expansion with telecom synonyms (tariff/plan), provider-aware filtering (Airtel/Jio/BSNL/Vi),
   structure-aware parsing of tariff tables, proper relevance judgements, spell-check using
   corpus frequency + context, incremental indexing.
""")
