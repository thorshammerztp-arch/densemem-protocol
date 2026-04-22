"""
densemem.compressor — Core math engine
=======================================
PCA low-rank projection + INT8 quantization.
The math that makes 128GB act like 24GB.
"""

import numpy as np
from typing import Tuple, Optional


class Compressor:
    """
    Learns a low-rank projection from activation samples,
    then compresses/decompresses tensors through it.

    The transform:
        compress:   [tokens, hidden] → project → quantize → [tokens, rank] int8
        decompress: [tokens, rank] int8 → dequantize → reconstruct → [tokens, hidden] float32

    Fidelity target: cosine similarity ≥ 0.999
    """

    def __init__(self, rank: int = 64):
        self.rank = rank
        self.hidden_dim: int = 0
        self.scale: float = 0.0
        self.proj_basis: Optional[np.ndarray] = None   # [rank, hidden] — projection
        self.w_int8: Optional[np.ndarray] = None        # [rank, hidden] — quantized weights
        self.w_recon: Optional[np.ndarray] = None        # [rank, hidden] — float reconstruction
        self._fitted = False

    @property
    def fitted(self) -> bool:
        return self._fitted

    def fit(self, activations: np.ndarray) -> dict:
        """
        Train compressor from activation samples.

        Args:
            activations: [num_samples, hidden_dim] float32

        Returns:
            dict with training stats (variance_kept, etc.)
        """
        if activations.ndim != 2:
            raise ValueError(f"Expected 2D [samples, hidden], got {activations.shape}")

        self.hidden_dim = activations.shape[1]
        rank = min(self.rank, activations.shape[0], self.hidden_dim)

        # Center and SVD
        mean = activations.mean(axis=0)
        centered = activations - mean

        U, S, Vt = np.linalg.svd(centered, full_matrices=False)

        # Keep top-k components
        self.proj_basis = Vt[:rank].astype(np.float32)  # [rank, hidden]
        S_r = S[:rank]

        # Scaled projection for reconstruction
        w_proj = (self.proj_basis.T * np.sqrt(S_r)).T  # [rank, hidden]

        # INT8 quantization
        abs_max = np.abs(w_proj).max()
        self.scale = float(abs_max / 127.0) if abs_max > 0 else 1.0
        self.w_int8 = np.clip(
            np.round(w_proj / self.scale), -128, 127
        ).astype(np.int8)
        self.w_recon = self.w_int8.astype(np.float32) * self.scale

        self._fitted = True
        self.rank = rank

        return {
            "rank": rank,
            "hidden_dim": self.hidden_dim,
            "variance_kept": float(S_r.sum() / S.sum() * 100),
            "scale": self.scale,
            "weight_bytes": self.w_int8.nbytes,
        }

    def compress(self, tensor: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Compress: [tokens, hidden] float32 → [tokens, rank] int8 + scale

        Returns:
            (compressed_int8, projection_scale)
        """
        if not self._fitted:
            raise RuntimeError("Call fit() first")

        projected = tensor.astype(np.float32) @ self.proj_basis.T  # [tokens, rank]

        proj_max = np.abs(projected).max()
        proj_scale = float(proj_max / 127.0) if proj_max > 0 else 1.0
        compressed = np.clip(
            np.round(projected / proj_scale), -128, 127
        ).astype(np.int8)

        return compressed, proj_scale

    def decompress(self, compressed: np.ndarray, proj_scale: float) -> np.ndarray:
        """
        Decompress: [tokens, rank] int8 → [tokens, hidden] float32
        """
        if not self._fitted:
            raise RuntimeError("Call fit() first")

        proj_float = compressed.astype(np.float32) * proj_scale
        return proj_float @ self.w_recon  # [tokens, hidden]

    def compression_ratio(self, num_tokens: int) -> float:
        """Calculate compression ratio for a given token count."""
        original = num_tokens * self.hidden_dim * 4  # float32
        compressed = num_tokens * self.rank * 1  # int8
        overhead = self.w_int8.nbytes  # one-time weight cost
        return original / (compressed + overhead)

    def memory_saved_bytes(self, num_tokens: int) -> int:
        """Bytes saved for a given token count."""
        original = num_tokens * self.hidden_dim * 4
        compressed = num_tokens * self.rank * 1 + self.w_int8.nbytes
        return original - compressed
