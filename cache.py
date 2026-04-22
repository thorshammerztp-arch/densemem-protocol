"""
densemem.cache — DenseCache drop-in interface
==============================================
The two-line API. Everything else is hidden.

    cache = DenseCache(rank=64)
    cache.fit(activations)

That's it. Compress/decompress happens transparently.
"""

import numpy as np
from typing import Optional, Union
from pathlib import Path

from densemem.compressor import Compressor
from densemem.format import DenseFormat


class CompressedBlock:
    """A compressed tensor — opaque to the user."""
    __slots__ = ("data", "proj_scale", "num_tokens", "hidden_dim")

    def __init__(self, data: np.ndarray, proj_scale: float,
                 num_tokens: int, hidden_dim: int):
        self.data = data            # [tokens, rank] int8
        self.proj_scale = proj_scale
        self.num_tokens = num_tokens
        self.hidden_dim = hidden_dim

    @property
    def nbytes(self) -> int:
        return self.data.nbytes

    @property
    def original_bytes(self) -> int:
        return self.num_tokens * self.hidden_dim * 4

    @property
    def ratio(self) -> float:
        return self.original_bytes / self.nbytes if self.nbytes > 0 else 0


class DenseCache:
    """
    Drop-in compressed KV cache.

    Usage:
        cache = DenseCache(rank=64)
        cache.fit(activations)                      # train from samples
        compressed = cache.compress(tensor)          # → CompressedBlock
        restored = cache.decompress(compressed)      # → float32 tensor
        cache.save("model.dense")                    # persist
        cache = DenseCache.load("model.dense")       # reload
    """

    def __init__(self, rank: int = 64):
        self._compressor = Compressor(rank=rank)
        self._rank = rank

    @property
    def rank(self) -> int:
        return self._compressor.rank

    @property
    def hidden_dim(self) -> int:
        return self._compressor.hidden_dim

    @property
    def fitted(self) -> bool:
        return self._compressor.fitted

    def fit(self, activations: np.ndarray, verbose: bool = True) -> dict:
        """
        Train the compressor from activation samples.

        Args:
            activations: [num_samples, hidden_dim] float32 — representative data
            verbose: print training stats

        Returns:
            dict with training stats
        """
        stats = self._compressor.fit(activations)
        if verbose:
            print(f"[densemem] Fitted: rank={stats['rank']}, "
                  f"dim={stats['hidden_dim']}, "
                  f"variance={stats['variance_kept']:.1f}%, "
                  f"weights={stats['weight_bytes']/1024:.0f}KB")
        return stats

    def compress(self, tensor: np.ndarray) -> CompressedBlock:
        """
        Compress a tensor.

        Args:
            tensor: [tokens, hidden_dim] float32

        Returns:
            CompressedBlock (opaque — pass to decompress())
        """
        data, proj_scale = self._compressor.compress(tensor)
        return CompressedBlock(
            data=data,
            proj_scale=proj_scale,
            num_tokens=tensor.shape[0],
            hidden_dim=tensor.shape[1],
        )

    def decompress(self, block: CompressedBlock) -> np.ndarray:
        """
        Decompress a block back to float32.

        Args:
            block: CompressedBlock from compress()

        Returns:
            [tokens, hidden_dim] float32
        """
        return self._compressor.decompress(block.data, block.proj_scale)

    def round_trip(self, tensor: np.ndarray) -> np.ndarray:
        """Compress then decompress — for testing fidelity."""
        return self.decompress(self.compress(tensor))

    def fidelity(self, tensor: np.ndarray) -> dict:
        """
        Measure compression fidelity on a test tensor.

        Returns:
            dict with cos_sim_mean, cos_sim_min, rmse, ratio
        """
        restored = self.round_trip(tensor)

        # Cosine similarity per token
        dot = np.sum(tensor * restored, axis=1)
        norm_o = np.linalg.norm(tensor, axis=1)
        norm_r = np.linalg.norm(restored, axis=1)
        cos_sim = dot / (norm_o * norm_r + 1e-8)

        diff = tensor - restored
        mse = np.mean(diff ** 2)

        block = self.compress(tensor)

        return {
            "cos_sim_mean": float(cos_sim.mean()),
            "cos_sim_min": float(cos_sim.min()),
            "rmse": float(np.sqrt(mse)),
            "ratio": float(block.ratio),
            "original_kb": block.original_bytes / 1024,
            "compressed_kb": block.nbytes / 1024,
        }

    def save(self, path: str) -> int:
        """
        Save compressor to .dense file.

        Returns:
            file size in bytes
        """
        if not self._compressor.fitted:
            raise RuntimeError("Nothing to save — call fit() first")
        return DenseFormat.save(
            path,
            rank=self._compressor.rank,
            hidden_dim=self._compressor.hidden_dim,
            scale=self._compressor.scale,
            w_int8=self._compressor.w_int8,
            proj_basis=self._compressor.proj_basis,
        )

    @classmethod
    def load(cls, path: str) -> "DenseCache":
        """Load a compressor from .dense file."""
        data = DenseFormat.load(path)
        cache = cls(rank=data["rank"])
        c = cache._compressor
        c.rank = data["rank"]
        c.hidden_dim = data["hidden_dim"]
        c.scale = data["scale"]
        c.w_int8 = data["w_int8"]
        c.w_recon = data["w_int8"].astype(np.float32) * data["scale"]
        c.proj_basis = data["proj_basis"]
        c._fitted = True
        return cache

    @staticmethod
    def info(path: str) -> dict:
        """Read .dense file header without loading weights."""
        return DenseFormat.info(path)

    def stats(self, num_tokens: int = 2048, num_layers: int = 32) -> dict:
        """
        Estimate memory savings for a full model.

        Args:
            num_tokens: context length
            num_layers: model layers

        Returns:
            dict with per-layer and total savings
        """
        if not self._compressor.fitted:
            raise RuntimeError("Call fit() first")

        per_layer = self._compressor.memory_saved_bytes(num_tokens)
        total = per_layer * num_layers * 2  # K + V caches

        return {
            "per_layer_saved_mb": per_layer / 1024 / 1024,
            "total_saved_mb": total / 1024 / 1024,
            "ratio": self._compressor.compression_ratio(num_tokens),
            "context_tokens": num_tokens,
            "layers": num_layers,
        }
