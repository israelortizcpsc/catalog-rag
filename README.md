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
