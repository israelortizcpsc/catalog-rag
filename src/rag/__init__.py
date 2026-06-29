"""Catalog RAG: hybrid retrieval (hard filters + local semantic match) with
grounded, citation-bearing LLM summaries.

Public surface:
    - parse.parse_constraints   : NL query -> deterministic hard constraints
    - retrieve.Retriever        : filter-first, then semantic rank
    - answer.summarize          : grounded summary over *retrieved* items only
"""

__version__ = "0.1.0"
