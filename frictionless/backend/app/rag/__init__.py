"""Layer 7 RAG: retrieval over the dispute-rule corpus.

Retrieval fetches; templates state; citations bind. No model in this package
ever generates a fact - see `retriever.py` for the hard-filter-then-rerank
contract and `reasoning_integration.py` for how citations attach to the
template-assembled explanation.
"""
