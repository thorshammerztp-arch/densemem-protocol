"""
densemem.folded — FoldedMemory Orchestrator
============================================
The top-level class. One interface between the model and memory,
regardless of where data physically lives.

    mem = FoldedMemory(rank=64, vram_mb=8192, ram_mb=32768)
    mem.fit(sample_activations)

    # During inference — each layer, each step:
    mem.store(layer=5, head=0, tokens=(0, 128), tensor=kv_data)
    kv_data = mem.fetch(layer=5, head=0, tokens=(0, 128))
    mem.step(current_layer=5)  # triggers prefetch + eviction

Everything else — compression, page tracking, prefetching,
eviction — is automatic and invisible.
"""

import numpy as np
from typing import Dict, Tuple, Optional, List

from .cache import DenseCache, CompressedBlock
from .pagetable import PageTable, PageState
from .prefetcher import Prefetcher
from .eviction import Evictor


class FoldedMemory:
    """
    Virtual folded memory — makes N GB of RAM act like dense VRAM.

    Manages the full pipeline:
        store()  → compress → page table register → WARM
        fetch()  → check page table → promote if needed → decompress → return
        step()   → prefetch next layers → evict if over budget
    """

    def __init__(self, rank: int = 64,
                 vram_mb: int = 8192,
                 ram_mb: int = 32768,
                 lookahead: int = 2):
        """
        Args:
            rank:      compression rank (higher = better fidelity, less compression)
            vram_mb:   VRAM budget for decompressed (hot) blocks
            ram_mb:    system RAM budget for compressed (warm) blocks
            lookahead: how many layers ahead the prefetcher looks
        """
        self._cache = DenseCache(rank=rank)
        self._page_table = PageTable(
            vram_budget_bytes=vram_mb * 1024 * 1024,
            ram_budget_bytes=ram_mb * 1024 * 1024,
        )
        self._prefetcher = Prefetcher(self._page_table, lookahead=lookahead)
        self._evictor = Evictor(self._page_table)

        # Block storage: block_id → (CompressedBlock | np.ndarray)
        # WARM blocks store CompressedBlock, HOT blocks store decompressed ndarray
        self._store_compressed: Dict[str, CompressedBlock] = {}
        self._store_hot: Dict[str, np.ndarray] = {}

        self._total_stores: int = 0
        self._total_fetches: int = 0
        self._cache_hits: int = 0   # fetched from HOT (no decompress needed)
        self._cache_misses: int = 0  # had to decompress from WARM

    @property
    def fitted(self) -> bool:
        return self._cache.fitted

    def fit(self, activations: np.ndarray, verbose: bool = True) -> dict:
        """Train the compressor from sample activations."""
        return self._cache.fit(activations, verbose=verbose)

    # ── Store ─────────────────────────────────────────────────────────

    def store(self, layer: int, head: int, token_start: int, token_end: int,
              tensor: np.ndarray) -> str:
        """
        Store a KV cache block. Compresses and registers in page table.

        Args:
            layer, head:           which attention layer/head
            token_start, token_end: token range covered
            tensor:                [tokens, hidden_dim] float32

        Returns:
            block_id for later retrieval
        """
        # Compress
        block = self._cache.compress(tensor)

        # Calculate sizes
        decompressed_bytes = tensor.nbytes
        compressed_bytes = block.nbytes

        # Register in page table (starts WARM — in compressed RAM)
        block_id = self._page_table.register(
            layer=layer, head=head,
            token_start=token_start, token_end=token_end,
            compressed_bytes=compressed_bytes,
            decompressed_bytes=decompressed_bytes,
        )

        # Store compressed data and mark WARM
        self._store_compressed[block_id] = block
        page = self._page_table.get(block_id)
        page.state = PageState.WARM
        self._page_table._ram_used += compressed_bytes

        self._total_stores += 1
        return block_id

    # ── Fetch ─────────────────────────────────────────────────────────

    def fetch(self, block_id: str, attention_score: float = 0.0) -> Optional[np.ndarray]:
        """
        Fetch a KV cache block. Decompresses transparently if needed.

        Args:
            block_id:        the id returned by store()
            attention_score: current attention weight on this block (for eviction scoring)

        Returns:
            [tokens, hidden_dim] float32 tensor, or None if block is evicted
        """
        page = self._page_table.get(block_id)
        if not page:
            return None

        self._page_table.touch(block_id, attention_score)
        self._total_fetches += 1

        if page.state == PageState.HOT:
            # Already decompressed in VRAM
            self._cache_hits += 1
            return self._store_hot.get(block_id)

        elif page.state == PageState.WARM:
            # Need to decompress — make room if necessary
            self._cache_misses += 1
            self._promote(block_id)
            return self._store_hot.get(block_id)

        else:
            # EVICTED — data is gone
            return None

    # ── Step (call once per layer) ────────────────────────────────────

    def step(self, current_layer: int, active_block_ids: Optional[List[str]] = None):
        """
        Advance the memory system one inference step.
        Triggers prefetching and eviction.

        Call this once per layer during inference.
        """
        # Prefetch: predict what's needed next
        to_prefetch = self._prefetcher.predict(current_layer, active_block_ids)

        for bid in to_prefetch:
            page = self._page_table.get(bid)
            if page and page.state == PageState.WARM:
                self._promote(bid)

    # ── Internal ──────────────────────────────────────────────────────

    def _promote(self, block_id: str):
        """WARM → HOT: decompress a block into VRAM, evicting if needed."""
        page = self._page_table.get(block_id)
        if not page or page.state != PageState.WARM:
            return

        needed = page.decompressed_bytes

        # Evict if VRAM is full
        if self._page_table.vram_free < needed:
            freed = self._evictor.evict_for(
                needed - self._page_table.vram_free,
                protect_layers=[page.layer],
            )
            # Move evicted blocks back to compressed storage
            for p in self._page_table.warm_blocks():
                bid = p.block_id
                if bid in self._store_hot and p.state == PageState.WARM:
                    # Re-compress the hot data we just demoted
                    # (it was already decompressed, compress it back)
                    tensor = self._store_hot.pop(bid)
                    self._store_compressed[bid] = self._cache.compress(tensor)

        # Now promote
        compressed = self._store_compressed.get(block_id)
        if compressed and self._page_table.promote(block_id):
            tensor = self._cache.decompress(compressed)
            self._store_hot[block_id] = tensor
            # Don't delete from compressed store — keep as backup
            # until we're sure the hot copy is stable

    # ── Stats ─────────────────────────────────────────────────────────

    @property
    def hit_rate(self) -> float:
        total = self._cache_hits + self._cache_misses
        return self._cache_hits / total if total > 0 else 0.0

    def stats(self) -> dict:
        pt = self._page_table.stats()
        return {
            "page_table": pt,
            "prefetcher": self._prefetcher.stats(),
            "evictor": self._evictor.stats(),
            "stores": self._total_stores,
            "fetches": self._total_fetches,
            "hit_rate": f"{self.hit_rate:.1%}",
            "hot_blocks": pt["hot"],
            "warm_blocks": pt["warm"],
        }

    def summary(self) -> str:
        s = self.stats()
        pt = s["page_table"]
        return (
            f"[FoldedMemory] "
            f"VRAM: {pt['vram_used_mb']:.0f}/{pt['vram_budget_mb']:.0f} MB ({pt['vram_util']}) | "
            f"RAM: {pt['ram_used_mb']:.0f}/{pt['ram_budget_mb']:.0f} MB | "
            f"Blocks: {pt['hot']} hot, {pt['warm']} warm | "
            f"Hit rate: {s['hit_rate']} | "
            f"Evictions: {s['evictor']['total_evictions']}"
        )
