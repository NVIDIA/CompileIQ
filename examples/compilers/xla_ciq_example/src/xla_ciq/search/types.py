"""Shared search request/result types."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from xla_ciq.xla.ptx_header import PtxKernelHeader


@dataclass(frozen=True)
class SearchRequest:
    input_path: Path
    source_bytes: bytes
    # Fingerprint, kernel name, launch dimensions, argument shapes, and TMA
    # layouts read from XLA's `// GpuKernelSpec:` PTX header.
    header: PtxKernelHeader
    arch: str
    # Major.minor, the form CompileIQ search spaces are released under.
    cuda_version: str
    generations: int = 5
    pool_size: int = 32
    normalize: bool = False
    init_with_true_random_threshold: float = 0.9
    timing_trials: int = 10
    task_timeout: float = 30.0
    num_workers: int = 1
    # Pin by default so CompileIQ does not list GitHub releases (rate-limited).
    search_space_tag: str = "search-spaces-2026.08.14"
    # Floor for per-argument launch buffers; the header's largest argument
    # size is used when it is larger.
    min_arg_bytes: int = 0
    # Optional JSON of TMA descriptor layouts for parameters the header does
    # not describe; a layout that differs from the header's is refused.
    tensor_map_path: Path | None = None
    # Jointly search legal CUtensorMap box/swizzle values with the PTXAS ACF space.
    sweep_tensor_map_tiles: bool = False

    @property
    def kernel_name(self) -> str:
        return self.header.kernel_name


@dataclass(frozen=True)
class SearchResult:
    acf_bytes: bytes
    notes: list[str]
    score: float | None = None
    baseline_ms: float | None = None


class SearchError(RuntimeError):
    """Raised when a real or mock search cannot produce an ACF."""


class UnlaunchableShapeError(SearchError):
    """Raised when a kernel cannot be launched safely by this example.

    The kernel cannot be timed on this GPU, so callers should skip it rather
    than treat it as a search failure.
    """
