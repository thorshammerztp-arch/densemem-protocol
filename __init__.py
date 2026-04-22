"""
densemem — AI-Compressed Dense Memory
======================================
Drop-in KV cache compression for LLM inference.
Turns cheap system RAM into high-density memory.

Usage:
    from densemem import DenseCache

    cache = DenseCache(rank=64)
    cache.fit(activations)          # one-time training
    cache.save("model.dense")       # persist compressor
    cache.load("model.dense")       # reload later

    compressed = cache.compress(tensor)     # [tokens, hidden] → [tokens, rank] int8
    restored = cache.decompress(compressed) # [tokens, rank] int8 → [tokens, hidden] float32

    # Drop-in for llama-cpp-python:
    cache = DenseCache.from_model(model)    # auto-fit from model activations
"""

from densemem.cache import DenseCache
from densemem.compressor import Compressor
from densemem.format import DenseFormat
from densemem.pagetable import PageTable, PageEntry, PageState
from densemem.prefetcher import Prefetcher
from densemem.eviction import Evictor
from densemem.folded import FoldedMemory

__version__ = "0.2.0"
__all__ = [
    "DenseCache", "Compressor", "DenseFormat",
    "PageTable", "PageEntry", "PageState",
    "Prefetcher", "Evictor", "FoldedMemory",
]
