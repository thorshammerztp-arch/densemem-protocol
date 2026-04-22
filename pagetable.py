"""
densemem.pagetable — Virtual Memory Page Table
===============================================
Tracks which blocks live where: VRAM (hot), RAM (compressed), or evicted.
Every block has an address, a state, and access metadata.

States:
    HOT       — decompressed in VRAM, ready for attention
    WARM      — compressed in system RAM, fast to restore
    EVICTED   — dropped, must recompute (shouldn't happen in normal operation)
"""

import time
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, Optional, List, Tuple


class PageState(Enum):
    HOT = "hot"         # Decompressed, in VRAM
    WARM = "warm"       # Compressed, in system RAM
    EVICTED = "evicted" # Gone


@dataclass
class PageEntry:
    """One block of KV cache memory."""
    block_id: str                   # "layer_{l}_head_{h}_tokens_{start}_{end}"
    layer: int
    head: int
    token_start: int
    token_end: int
    state: PageState = PageState.EVICTED
    last_access: float = 0.0        # epoch — when attention last read this
    access_count: int = 0           # how many times attention hit this
    compressed_bytes: int = 0       # size when WARM
    decompressed_bytes: int = 0     # size when HOT
    attention_score: float = 0.0    # average attention weight on this block


class PageTable:
    """
    Virtual memory page table for KV cache blocks.

    Tracks every block's location (VRAM vs RAM) and access patterns.
    Provides the data the prefetcher and evictor need to make decisions.
    """

    def __init__(self, vram_budget_bytes: int, ram_budget_bytes: int):
        self.vram_budget = vram_budget_bytes
        self.ram_budget = ram_budget_bytes
        self._pages: Dict[str, PageEntry] = {}
        self._vram_used: int = 0
        self._ram_used: int = 0

    # ── Registration ──────────────────────────────────────────────────────

    def register(self, layer: int, head: int, token_start: int, token_end: int,
                 compressed_bytes: int, decompressed_bytes: int) -> str:
        """Register a new block. Starts as EVICTED."""
        block_id = f"L{layer}_H{head}_T{token_start}-{token_end}"
        self._pages[block_id] = PageEntry(
            block_id=block_id,
            layer=layer,
            head=head,
            token_start=token_start,
            token_end=token_end,
            compressed_bytes=compressed_bytes,
            decompressed_bytes=decompressed_bytes,
        )
        return block_id

    # ── State Transitions ─────────────────────────────────────────────────

    def promote(self, block_id: str) -> bool:
        """WARM → HOT: decompress into VRAM."""
        page = self._pages.get(block_id)
        if not page or page.state == PageState.HOT:
            return False

        needed = page.decompressed_bytes
        if self._vram_used + needed > self.vram_budget:
            return False  # caller must evict first

        if page.state == PageState.WARM:
            self._ram_used -= page.compressed_bytes

        page.state = PageState.HOT
        self._vram_used += needed
        page.last_access = time.time()
        page.access_count += 1
        return True

    def demote(self, block_id: str) -> bool:
        """HOT → WARM: compress back to RAM."""
        page = self._pages.get(block_id)
        if not page or page.state != PageState.HOT:
            return False

        needed = page.compressed_bytes
        if self._ram_used + needed > self.ram_budget:
            return False

        self._vram_used -= page.decompressed_bytes
        self._ram_used += needed
        page.state = PageState.WARM
        return True

    def evict(self, block_id: str) -> bool:
        """Any → EVICTED: drop entirely."""
        page = self._pages.get(block_id)
        if not page:
            return False

        if page.state == PageState.HOT:
            self._vram_used -= page.decompressed_bytes
        elif page.state == PageState.WARM:
            self._ram_used -= page.compressed_bytes

        page.state = PageState.EVICTED
        return True

    def touch(self, block_id: str, attention_score: float = 0.0):
        """Record an access (attention read this block)."""
        page = self._pages.get(block_id)
        if page:
            page.last_access = time.time()
            page.access_count += 1
            # Exponential moving average of attention score
            page.attention_score = 0.7 * page.attention_score + 0.3 * attention_score

    # ── Queries ───────────────────────────────────────────────────────────

    def get(self, block_id: str) -> Optional[PageEntry]:
        return self._pages.get(block_id)

    def hot_blocks(self) -> List[PageEntry]:
        """All blocks currently in VRAM."""
        return [p for p in self._pages.values() if p.state == PageState.HOT]

    def warm_blocks(self) -> List[PageEntry]:
        """All blocks compressed in RAM."""
        return [p for p in self._pages.values() if p.state == PageState.WARM]

    def blocks_for_layer(self, layer: int) -> List[PageEntry]:
        """All blocks belonging to a layer."""
        return [p for p in self._pages.values() if p.layer == layer]

    @property
    def vram_used(self) -> int:
        return self._vram_used

    @property
    def ram_used(self) -> int:
        return self._ram_used

    @property
    def vram_free(self) -> int:
        return self.vram_budget - self._vram_used

    @property
    def ram_free(self) -> int:
        return self.ram_budget - self._ram_used

    @property
    def vram_utilization(self) -> float:
        return self._vram_used / self.vram_budget if self.vram_budget > 0 else 0

    def stats(self) -> dict:
        """Current memory state summary."""
        states = {"hot": 0, "warm": 0, "evicted": 0}
        for p in self._pages.values():
            states[p.state.value] += 1
        return {
            "total_blocks": len(self._pages),
            "hot": states["hot"],
            "warm": states["warm"],
            "evicted": states["evicted"],
            "vram_used_mb": self._vram_used / 1024 / 1024,
            "vram_budget_mb": self.vram_budget / 1024 / 1024,
            "vram_util": f"{self.vram_utilization:.1%}",
            "ram_used_mb": self._ram_used / 1024 / 1024,
            "ram_budget_mb": self.ram_budget / 1024 / 1024,
        }
