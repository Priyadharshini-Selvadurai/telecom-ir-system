# Telecom Provider Information Retrieval System

End-to-end Information Retrieval system (Streamlit) for telecom provider documents — plans, privacy
policies, grievance redressal, 5G comparisons. Built for *Information Retrieval (AIMLCZG537/DSECLZG537) – Assignment 1*.
Project layout follows the [telco-customer-churn-prediction](https://github.com/Priyadharshini-Selvadurai/telco-customer-churn-prediction) repo
(`data/`, `app` front end, `requirements.txt`, `.devcontainer/`, README).

## Structure

```
app/streamlit_app.py   Streamlit front end (all workflow runs from here)
src/loader.py          PDF / Excel / Word / text parsing (one page / chunk = one document)
src/preprocess.py      tokenization, lowercasing, stop words, hyphen handling, stemming, lemmatization
src/indexes.py         inverted, biword, positional indexes; TF-IDF ranking; phrase search
src/trees.py           Binary Search Tree and B-Tree dictionaries
src/tolerant.py        k-gram index, wildcard, edit distance, spelling correction, Soundex
src/experiments.py     stemming-vs-lemmatization evaluation, tree benchmarks
data/                  dataset (relevant / tech-relevant / irrelevant folders)
tests/test_ir.py       unit tests
.devcontainer/         dev container config
```

## Dataset

`data/` holds 20 files (PDF + Excel). PDFs are split per page and spreadsheets per 25 rows, giving
**~500 documents** with default settings (≥ 50 required). The folder name is the category;
`relevant/` (Airtel/Jio/BSNL policies, grievance, 5G comparison) is the ground truth for the
stemming-vs-lemmatization evaluation. You can also upload your own PDF/Excel/Word/text files in the sidebar.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

No NLTK data downloads are needed (Porter stemmer is rule-based, lemmatization uses `simplemma`).

## Run

```bash
streamlit run app/streamlit_app.py
```

Run tests: `python -m pytest tests`

## Features (tabs)

| Tab | Assignment part |
|---|---|
| Documents | upload/view collection, stats |
| Preprocessing | pipeline trace, option-by-option effect table, inverted index (B) |
| Search | TF-IDF ranked search and Boolean AND |
| Phrase queries | biword vs positional index, false positives (C) |
| BST vs B-Tree | dictionary build, query/retrieval time tables (D) |
| Tolerant retrieval | wildcard via k-grams, spelling correction, edit distance, Soundex, experiment (E) |
| Stem vs Lemma | P@k / MAP comparison and conclusion (B) |
| Inference | written discussion for all seven questions (G) |

## Sample results (default settings, 496 documents)

| Normalizer | Vocabulary | P@10 | MAP@10 |
|---|---|---|---|
| none | 21,777 | 0.650 | 0.559 |
| stemming | 17,365 | 0.625 | 0.528 |
| lemmatization | 18,598 | 0.662 | 0.564 |

Dictionary lookup (18,598 terms): B-Tree (t=16) height 4, ≈14 comparisons/query; a BST built from sorted terms
degenerates to height 18,598 (≈9,460 comparisons); a randomly-ordered BST is ≈ log₂ n. Re-run in the app for your own numbers.

## Report / submission checklist

Screenshots of each tab, the tables above from your own run in the BITS Virtual Lab, and the Inference tab text go into the report.
