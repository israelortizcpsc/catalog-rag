# Catalog RAG — BUILD.md

A complete, self-contained build spec. Build the whole project end to end, then explain what you did at the end as normal. Don't pause for approval between steps.

**One-liner:** "Find brass sconces under $400 for a coastal project" → grounded, attribute-aware results over a product catalog. **Hybrid retrieval** (hard filters + semantic match) so price/finish constraints are *always* respected — no vector drift into a $900 fixture.

## Non-negotiables
Hard constraints must always hold (assert it in a test); the LLM summarizes/ranks **only retrieved items**, cites SKUs, never invents products or prices; **demo mode works with no key**; reproducible from a fixed seed; clear, well-commented, defensible code. Commit after each step.

## Stack
Python 3.11 · sentence-transformers (**local** embeddings, no API for retrieval) · FAISS or sklearn NearestNeighbors · an LLM for the final grounded summary via a provider interface with **demo mode** · Streamlit · `pyproject.toml`, `ruff`, `pytest`, `Makefile`, GitHub Actions CI.

## Repo structure
```
catalog-rag/
├── README.md                 # verbatim (Files section)
├── BUILD.md
├── .gitignore .env.example pyproject.toml Makefile
├── assets/                   # demo.gif, screen-results.png
├── data/build_catalog.py     # seeded synthetic catalog + precomputed embeddings
├── src/rag/
│   ├── parse.py              # deterministic hard-constraint parser (price ≤ X, finish=brass)
│   ├── retrieve.py           # filters first, then semantic match on the remainder
│   └── answer.py             # grounded summary/ranking + citations + refusal (+ demo stub)
├── app/streamlit_app.py
└── tests/
```

## Build steps (run all, in order)
1. **Scaffold** — tooling, CI, `.gitignore`, `.env.example`. *Acceptance:* `make setup && make test && make lint` green.
2. **Catalog + embeddings** — `data/build_catalog.py`: synthetic catalog (name, collection, category, finish, material, style/use tags, price, room tags); precompute embeddings; seeded. *Acceptance:* `make data`; a test checks catalog shape + embedding dims.
3. **Constraint parser** — `parse.py`: deterministically extract price/finish/category constraints from the query. *Acceptance:* unit tests over example queries.
4. **Hybrid retrieve** — `retrieve.py`: apply hard filters first, then semantic match on the remainder. *Acceptance:* `test_constraints_always_hold` — no result violates a parsed constraint (e.g., nothing over $400 in an "under $400" query).
5. **Grounded answer** — `answer.py`: LLM ranks/summarizes only retrieved items, cites SKUs, refuses when nothing matches; demo-mode stub with canned summaries. *Acceptance:* demo mode works with no key; refusal path tested.
6. **App** — query box → filtered, ranked, cited results. *Acceptance:* `make app` runs keyless.

## Acceptance tests
`test_constraints_always_hold` (the critical one) · `test_parser_extracts` · `test_no_match_refuses` · `test_demo_mode_no_key` · `test_reproducible_catalog`.

---

## Files to create verbatim

### ── BEGIN FILE: README.md ──
# Catalog RAG — grounded product search

> "Find brass sconces under $400 for a coastal project" → grounded, attribute-aware results over a product catalog. **Hybrid retrieval** (hard filters + semantic match) so price and finish constraints are *always* respected — no vector-search drift into a $900 fixture.

🔗 **Live demo:** [your-deploy-url]

![Catalog RAG demo: a natural-language query returning filtered, ranked products](assets/demo.gif)

## What it does
- Parses **hard constraints** (price ≤ X, finish = brass) deterministically
- Uses **local embeddings** for the fuzzy part ("coastal," "warm," "statement")
- LLM summarizes/ranks **only retrieved items**, cites SKUs, never invents products or prices
- Refuses gracefully when nothing matches

![Results with structured filters applied and items cited](assets/screen-results.png)

## Why it's built this way
Pure vector search breaks commerce — hard constraints must hold. Hybrid retrieval keeps filters authoritative and uses semantics only where it helps, closer to how a real commerce-search stack behaves.

## Run it
```bash
make setup
make data    # build synthetic catalog + precompute embeddings (seeded)
make app     # launch (demo mode works with no API key)
```

## Defend-it notes
Why hybrid beats pure vector search for commerce · how this complements a platform like Bloomreach Discovery · what to measure in production (click-through, zero-result rate, relevance judgments).

*Synthetic data, reproducible. Portfolio project; not affiliated with any company.*
### ── END FILE: README.md ──

### ── BEGIN FILE: .env.example ──
# Copy to .env to enable LLM summaries. UNSET → demo mode (retrieval still works locally).
OPENAI_API_KEY=
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_ENDPOINT=
AZURE_OPENAI_DEPLOYMENT=
RAG_DEMO_MODE=true
RAG_SEED=7
### ── END FILE: .env.example ──

### ── BEGIN FILE: .gitignore ──
__pycache__/
*.py[cod]
.venv/
.env
.env.*
!.env.example
*.faiss
.cache/
.pytest_cache/
.ruff_cache/
.DS_Store
### ── END FILE: .gitignore ──

---

## After the build
- **Assets:** a 20–30s GIF (`assets/demo.gif`) — type the brass-sconce query → filtered, ranked, cited results — and one screenshot `screen-results.png`. Real app only.
- **Deploy (not GitHub Pages):** needs server-side Python (embeddings + LLM) → Hugging Face Spaces is a natural fit, or Streamlit Community Cloud / Render / Azure Container Apps. Add an MIT LICENSE, repo topics, and the live URL to the README.
### ── END ──
