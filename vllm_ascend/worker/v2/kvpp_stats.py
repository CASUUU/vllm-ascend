# SPDX-License-Identifier: Apache-2.0
"""Host-side diagnostics for a single full-attention KVPP group."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class BroadcastStats:
    """Rank-local payload and elapsed microseconds for one measured forward."""

    active: int
    capacity: int
    calls: int = 0
    payload: int = 0
    broadcast_us: float = 0.0
    host_wait_us: float = 0.0

    def add(self, payload: int, broadcast_us: float, host_wait_us: float) -> None:
        self.calls += 1
        self.payload += payload
        self.broadcast_us += broadcast_us
        self.host_wait_us += host_wait_us

    @property
    def active_bytes(self) -> float:
        return self.payload * self.active / self.capacity


def count_history_blocks(
    history: np.ndarray,
    block_size: int,
    capacity: int,
    read_table: Callable[[int], np.ndarray],
) -> tuple[int, int] | None:
    """Return unique physical blocks and logical references, rejecting incomplete samples."""
    result = history_block_ids(history, block_size, capacity, read_table)
    return None if result is None else (result[0].size, result[1])


def history_block_ids(
    history: np.ndarray,
    block_size: int,
    capacity: int,
    read_table: Callable[[int], np.ndarray],
) -> tuple[np.ndarray, int] | None:
    """Return sorted physical IDs and the number of references before deduplication."""
    if capacity <= 0 or block_size <= 0 or np.any(history < 0):
        return None
    counts = (history.astype(np.int64) + block_size - 1) // block_size
    width = int(counts.max(initial=0))
    if not width:
        return np.empty(0, dtype=np.int64), 0

    # The gathered rows already follow batch order. Trailing columns may
    # contain newly allocated blocks, lookahead slots or stale padding.
    table = read_table(width)
    if table.shape != (len(counts), width):
        return None
    ids = table[np.arange(width) < counts[:, None]]
    # Block zero is the reserved null block in vLLM's block pool.
    if np.any(ids <= 0) or np.any(ids >= capacity):
        return None
    return np.unique(ids), ids.size
