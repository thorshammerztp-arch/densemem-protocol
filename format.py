"""
densemem.format — Binary format spec for .dense files
======================================================
Standard format so any runtime can read/write dense memory.

File layout (.dense):
    HEADER (16 bytes):
        magic:      4 bytes  "DNSM"
        version:    u16      format version (1)
        rank:       u16      compression rank
        hidden_dim: i32      original hidden dimension
        scale:      f32      quantization scale factor

    WEIGHTS (rank × hidden_dim bytes):
        w_int8:     i8[]     reconstruction weights, row-major [rank, hidden_dim]

    PROJECTION BASIS (rank × hidden_dim × 4 bytes):
        proj_basis: f32[]    projection basis, row-major [rank, hidden_dim]
"""

import struct
import numpy as np
from pathlib import Path

MAGIC = b"DNSM"
FORMAT_VERSION = 1
HEADER_SIZE = 16  # 4 + 2 + 2 + 4 + 4


class DenseFormat:
    """Read/write .dense compressor files."""

    @staticmethod
    def save(path: str, rank: int, hidden_dim: int, scale: float,
             w_int8: np.ndarray, proj_basis: np.ndarray) -> int:
        """
        Save compressor to .dense file.

        Returns:
            file size in bytes
        """
        path = Path(path)
        with open(path, "wb") as f:
            # Header
            f.write(MAGIC)
            f.write(struct.pack("<HHif", FORMAT_VERSION, rank, hidden_dim, scale))
            # Weights
            f.write(w_int8.tobytes())
            # Projection basis
            f.write(proj_basis.astype(np.float32).tobytes())

        return path.stat().st_size

    @staticmethod
    def load(path: str) -> dict:
        """
        Load compressor from .dense file.

        Returns:
            dict with rank, hidden_dim, scale, w_int8, proj_basis
        """
        with open(path, "rb") as f:
            # Header
            magic = f.read(4)
            if magic != MAGIC:
                raise ValueError(f"Not a .dense file (magic: {magic!r})")

            version, rank, hidden_dim, scale = struct.unpack("<HHif", f.read(12))
            if version > FORMAT_VERSION:
                raise ValueError(f"Unsupported format version: {version}")

            # Weights
            w_bytes = rank * hidden_dim
            w_int8 = np.frombuffer(f.read(w_bytes), dtype=np.int8).reshape(rank, hidden_dim)

            # Projection basis
            p_bytes = rank * hidden_dim * 4
            proj_basis = np.frombuffer(f.read(p_bytes), dtype=np.float32).reshape(rank, hidden_dim)

        return {
            "version": version,
            "rank": rank,
            "hidden_dim": hidden_dim,
            "scale": scale,
            "w_int8": w_int8.copy(),
            "proj_basis": proj_basis.copy(),
        }

    @staticmethod
    def info(path: str) -> dict:
        """Read just the header — no large arrays loaded."""
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != MAGIC:
                raise ValueError(f"Not a .dense file (magic: {magic!r})")
            version, rank, hidden_dim, scale = struct.unpack("<HHif", f.read(12))

        w_bytes = rank * hidden_dim
        p_bytes = rank * hidden_dim * 4
        total = HEADER_SIZE + w_bytes + p_bytes

        return {
            "version": version,
            "rank": rank,
            "hidden_dim": hidden_dim,
            "scale": scale,
            "weight_bytes": w_bytes,
            "basis_bytes": p_bytes,
            "total_bytes": total,
            "total_kb": total / 1024,
        }
