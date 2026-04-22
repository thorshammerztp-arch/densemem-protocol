"""
densemem.prefetcher — Predictive Block Prefetcher
==================================================
Predicts which KV cache blocks attention will need next and
decompresses them BEFORE compute arrives — hiding latency.

Strategy:
    Transformer attention moves layer-by-layer. If layer N is computing,
    layer N+1 will need its blocks in ~1 attention step. Prefetch those.

    Also tracks sequential token access within a layer — if tokens 0-127
    just got read, tokens 128-255 are next.
"""

from typing import List, Set, Optional
from .pagetable import PageTable, PageState


class Prefetcher:
    """
    Look-ahead prefetcher for KV cache blocks.

    On every tick, examines the current layer being computed and
    queues the next layer's blocks for decompression. Also prefetches
    sequential token blocks within the same layer.

    Usage:
        prefetcher = Prefetcher(page_table, lookahead=2)
        # Every inference tick:
        blocks_to_decompress = prefetcher.predict(current_layer=5)
    """

    def __init__(self, page_table: PageTable, lookahead: int = 2):
        """
        Args:
            page_table: the PageTable tracking all blocks
            lookahead:  how many layers ahead to prefetch (default 2)
        """
        self.page_table = page_table
        self.lookahead = lookahead
        self._last_layer: int = -1
        self._last_tokens: Set[str] = set()    # block_ids accessed last tick

    def predict(self, current_layer: int, active_block_ids: Optional[List[str]] = None) -> List[str]:
        """
        Predict which blocks should be promoted to VRAM next.

        Args:
            current_layer:    the layer currently computing attention
            active_block_ids: blocks being accessed RIGHT NOW (optional, for sequential prediction)

        Returns:
            List of block_ids that should be decompressed (WARM → HOT).
            Caller is responsible for actually doing the decompression + promotion.
        """
        needed: List[str] = []
        seen: Set[str] = set()

        # ── Layer lookahead ───────────────────────────────────────────
        # If layer 5 is running, prefetch layers 6 and 7
        for offset in range(1, self.lookahead + 1):
            target_layer = current_layer + offset
            for page in self.page_table.blocks_for_layer(target_layer):
                if page.state == PageState.WARM and page.block_id not in seen:
                    needed.append(page.block_id)
                    seen.add(page.block_id)

        # ── Sequential token prediction ───────────────────────────────
        # If we're reading tokens 0-127 on layer N, tokens 128-255 on
        # layer N are likely next (sliding window attention, etc.)
        if active_block_ids:
            for bid in active_block_ids:
                page = self.page_table.get(bid)
                if not page:
                    continue
                # Find the next sequential block on the same layer+head
                next_start = page.token_end
                next_bid = f"L{page.layer}_H{page.head}_T{next_start}-{next_start + (page.token_end - page.token_start)}"
                next_page = self.page_table.get(next_bid)
                if next_page and next_page.state == PageState.WARM and next_bid not in seen:
                    needed.append(next_bid)
                    seen.add(next_bid)

        # ── Frequency boost ───────────────────────────────────────────
        # If a WARM block has high access_count, it probably gets hit often.
        # Opportunistically prefetch high-frequency blocks for current layer.
        for page in self.page_table.blocks_for_layer(current_layer):
            if page.state == PageState.WARM and page.access_count > 3 and page.block_id not in seen:
                needed.append(page.block_id)
                seen.add(page.block_id)

        self._last_layer = current_layer
        if active_block_ids:
            self._last_tokens = set(active_block_ids)

        return needed

    def stats(self) -> dict:
        return {
            "lookahead": self.lookahead,
            "last_layer": self._last_layer,
            "last_active_blocks": len(self._last_tokens),
        }
