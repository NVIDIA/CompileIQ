"""Shared pytest helpers.

PTX fixtures under tests/fixtures are synthetic. Their headers follow the
format XLA writes since openxla/xla#53032, but they were written by hand, not
dumped from an XLA build. The fingerprints imitate the two shapes XLA builds
(xla/codegen/emitters/computation_fingerprint.cc and the Triton custom-call
path in xla/service/gpu/thunk_emitter.cc): an argument fingerprint in
parentheses followed by either multi-line fused HLO text or a JSON backend
config, so the escaped header line carries `\\n` and `\\"`.
"""

from __future__ import annotations

from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"
DUMP_DIR = FIXTURES / "xla_dump"
DEMO_PTX = DUMP_DIR / "module_0001.fusion_demo.sm_90a.ptx"
OTHER_PTX = DUMP_DIR / "module_0002.fusion_other.sm_90a.ptx"
NO_HEADER_PTX = FIXTURES / "sample.ptx"
# DEMO_PTX: fused-computation style key (multi-line HLO text).
DEMO_FINGERPRINT = (
    "(0x16,1x16wm)fused_concatenate {\n"
    "  tmp_0 = f32[1024]{0} parameter(0)\n"
    "  tmp_1 = f32[2048]{0} concatenate(tmp_0, tmp_0), dimensions={0}\n"
    "  ROOT tmp_2 = f32[2048]{0} negate(tmp_1)\n"
    "}"
)
# The same key as it appears on the `// Fingerprint:` line.
DEMO_ESCAPED = (
    "(0x16,1x16wm)fused_concatenate {\\n"
    "  tmp_0 = f32[1024]{0} parameter(0)\\n"
    "  tmp_1 = f32[2048]{0} concatenate(tmp_0, tmp_0), dimensions={0}\\n"
    "  ROOT tmp_2 = f32[2048]{0} negate(tmp_1)\\n"
    "}"
)
# OTHER_PTX: Triton custom-call style key (JSON backend config).
OTHER_FINGERPRINT = (
    '(0x16,1x16wm){"name":"fusion_other","grid_x":4,"grid_y":1,"grid_z":1,'
    '"num_stages":3,"num_warps":8}'
)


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
