"""
densemem.eviction — Attention-Weighted Eviction Policy
=======================================================
When VRAM is full, decides which HOT blocks to demote to WARM.

Strategy:
    Combined score = recency + frequency + attention importance.
    Lowest score gets evicted first.

    NOT pure LRU — a block with high attention weight survives even
    if it hasn't been accessed in a few steps, because attention
    tells us the model actually USES that information.
"""

import time
from typing import List, Optional
from .pagetable import PageTable, PageEntry, PageState


class Evictor:
    """
    Decides which VRAM blocks to compress back to RAM when space is needed.

    Scoring:
        score = w_recency * recency_norm + w_freq * freq_norm + w_attn * attention_score

    Lower score → evict first.
    """

    def __init__(self, page_table: PageTable,
                 w_recency: float = 0.3,
                 w_freq: float = 0.2,
                 w_attn: float = 0.5):
        self.page_table = page_table
        self.w_recency = w_recency
        self.w_freq = w_freq
        self.w_attn = w_attn
        self._eviction_count: int = 0

    def _score(self, page: PageEntry, now: float, max_freq: int) -> float:
        """
        Compute eviction score. Higher = more valuable = keep.
        """
        # Recency: seconds since last access, inverted and normalized to 0-1
        age = now - page.last_access if page.last_access > 0 else 1e6
        recency = 1.0 / (1.0 + age)  # recent → ~1, stale → ~0

        # Frequency: normalized by the max in the current hot set
        freq = page.access_count / max(max_freq, 1)

        # Attention: already 0-1 (EMA of attention weights)
        attn = page.attention_score

        return (self.w_recency * recency +
                self.w_freq * freq +
                self.w_attn * attn)

    def select_victims(self, bytes_needed: int, protect_layers: Optional[List[int]] = None) -> List[str]:
        """
        Choose blocks to evict from VRAM to free `bytes_needed` bytes.

        Args:
            bytes_needed:    how many bytes to free
            protect_layers:  layers that MUST stay hot (e.g., current layer being computed)

        Returns:
            List of block_ids to demote, in eviction order (lowest value first).
        """
        protect = set(protect_layers or [])
        hot = [p for p in self.page_table.hot_blocks() if p.layer not in protect]

        if not hot:
            return []

        now = time.time()
        max_freq = max(p.access_count for p in hot) if hot else 1

        # Score all candidates
        scored = [(self._score(p, now, max_freq), p) for p in hot]
        scored.sort(key=lambda x: x[0])  # lowest score first (least valuable)

        victims = []
        freed = 0
        for _score, page in scored:
            if freed >= bytes_needed:
                break
            victims.append(page.block_id)
            freed += page.decompressed_bytes

        self._eviction_count += len(victims)
        return victims

    def evict_for(self, bytes_needed: int, protect_layers: Optional[List[int]] = None) -> int:
        """
        Actually perform eviction: demote victims from HOT → WARM.

        Returns number of bytes freed.
        """
        victims = self.select_victims(bytes_needed, protect_layers)
        freed = 0
        for bid in victims:
            page = self.page_table.get(bid)
            if page and self.page_table.demote(bid):
                freed += page.decompressed_bytes
        return freed

    def stats(self) -> dict:
        return {
            "total_evictions": self._eviction_count,
            "weights": {
                "recency": self.w_recency,
                "frequency": self.w_freq,
                "attention": self.w_attn,
            },
        }
