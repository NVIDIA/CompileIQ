"""Shared pytest helpers.

PTX fixtures under tests/fixtures are synthetic. Their headers follow the
format XLA writes since openxla/xla#53032, but they were written by hand, not
dumped from an XLA build.
"""

from __future__ import annotations

from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"
DUMP_DIR = FIXTURES / "xla_dump"
DEMO_PTX = DUMP_DIR / "module_0001.fusion_demo.sm_90a.ptx"
OTHER_PTX = DUMP_DIR / "module_0002.fusion_other.sm_90a.ptx"
NO_HEADER_PTX = FIXTURES / "sample.ptx"
# Unescaped form of the fixture's `// Fingerprint: fusion_demo\001\"v1\"`.
DEMO_FINGERPRINT = 'fusion_demo\x01"v1"'


def demo_spec(name: str = "fusion_demo", extra: str = "") -> str:
    """Single-line GpuKernelSpec text for a two-argument f32 kernel."""
    return (
        f'name: "{name}" launch_dimensions {{ block_counts {{ coordinates '
        "{ x: 4 y: 1 z: 1 } } thread_counts_per_block { coordinates "
        "{ x: 256 y: 1 z: 1 } } } kernel_arguments { args { shape { "
        "element_type: F32 dimensions: 1024 } } args { shape { element_type: "
        f"F32 dimensions: 2048 }} written: true }} }} {extra}"
    )


def with_header(escaped_fingerprint: str, spec: str, body: str = "") -> str:
    return f"// Fingerprint: {escaped_fingerprint}\n// GpuKernelSpec: {spec}\n{body}"


def populate_argv(*args: str) -> list[str]:
    """Build populate argv with --mock for deterministic unit tests."""
    return ["bundle", "populate", *args, "--mock"]
