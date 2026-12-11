# Mini MathDB: a math knowledge graph prototype

A small, runnable prototype of the knowledge-graph direction of [MathDB](https://mathdb.com/): statements with a
status, the implications between them, and links the software derives that no single source states.
No accounts, database or secrets are needed.

## Run it

Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install -r requirements-dev.txt` then `pytest -q`.

## Share it with reviewers (free)

1. Push this folder to a public GitHub repository (the PDF and `.streamlit/secrets.toml` are git-ignored).
2. On [share.streamlit.io](https://share.streamlit.io) choose **Create app**, pick the repository, branch `main`,
   main file `app.py`, and deploy. The app reads only the bundled `data/seed_graph.json`.

## Pages

| Page | What it shows |
|---|---|
| Home | Featured problems, recent research, latest derived links |
| Browse | Search and filter; open a problem for its statement, status, Lean field, connections. Shareable `?p=<slug>` links |
| Graph | Interactive graph (click a node, double-click to open it) of concepts and of famous problems |
| Frontier | 2024–2026 results and what the graph derives from them (below) |
| Tags, Data | Tag index; downloads (`graph.json`, CSV, JSONL) |
| Process a document | Upload one PDF/HTML (≤ 5 MB): definitions become concepts and links, with derived links; every item is pending until a person approves it; export as JSON |
| About | Scope and limits |

## How links are derived

- **Definition graph** (`src/definitions.py`): sentences like "a relation that is transitive and irreflexive is called a
  strict partial order" become concepts, properties and "kind of" links; four rules then derive links the text never
  states, each with its reasoning (chain, property subsumption, shared properties, property common to all kinds).
- **Problem graph** (`src/problem_inference.py`): chains of stated implications give new links; if a claimed result
  stands, which problems change status (always conditional); which groups of problems the recent papers newly connect
  (labelled implication or only shared method); how far a result moves an exponent toward a conjecture.

Status values: `open`, `progress`, `reported` (preprint, unverified), `verified` (machine-checked, human review
pending), `solved`, `disproved`.

## Data

- `data/curated_problems.json`: about 22 well-known problems, written by hand from general knowledge.
- `data/recent_papers.json`: 2024–2026 results summarised by hand from public abstracts or announcements, each with a
  link and a review status.
- `data/seed_graph.json`: the generated graph the app loads. Rebuild it after editing the files above:

```bash
python scripts/build_local_seed.py --pdf demo_source/mit_relations_functions.pdf   # with the textbook layer
python scripts/build_local_seed.py                                                 # without it
```

The PDF is the MIT OCW 6.042J textbook *Mathematics for Computer Science* (Lehman, Leighton, Meyer; CC BY-NC-SA 4.0,
[source](https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/pages/readings/)). It is only
needed to rebuild the seed, is not committed, and the app never reads it. `demo_source/sample_definitions.txt` is a
short excerpt used by the "Run the built-in sample" button.

**Check the data before relying on it.** Statements, statuses and Lean fields were written from general knowledge
and public pages; several recent items are unrefereed preprints or machine-checked claims awaiting human review.
Papers change quickly, so re-check each entry against its link.

## Limits

About 60 entities, not 90,000. Extraction is rule-based and finds few links. Derived links are suggestions with
their reasoning shown, and conditional on the claims they rest on. Lean status is a recorded field, not checked here.
`static/vis-network.min.js` is vendored vis-network 9.1.9 (Apache-2.0 / MIT).
