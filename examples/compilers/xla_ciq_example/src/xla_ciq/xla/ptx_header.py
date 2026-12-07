"""Read the kernel header that XLA prepends to dumped PTX.

Since openxla/xla#53032, XLA writes two comment lines at the top of each
dumped PTX file whose kernel has a `GpuKernelSpec`:

    // Fingerprint: <absl::CEscape(kernel_fingerprint)>
    // GpuKernelSpec: <GpuKernelSpecProto in single-line protobuf text format>
    <ptx>

The fingerprint is the key XLA looks up in a `CompileIqDb`. It is C-escaped
in the comment, so the database key is the *unescaped* string. The spec
carries the kernel name, launch dimensions, dynamic shared memory, argument
shapes, and TMA descriptors, which replaces the earlier parsing of
`thunk_sequence.txt` and HLO text from the XLA dump.

Files without a header (kernels without a spec, or XLA builds that predate
the change) return `None` from `parse_ptx_header`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google.protobuf import text_format

from xla_ciq import gpu_kernel_spec_subset_pb2 as spec_pb2
from xla_ciq.xla.tensor_map import TensorMapError, TensorMapSpec

FINGERPRINT_PREFIX = "// Fingerprint: "
SPEC_PREFIX = "// GpuKernelSpec: "
HEADER_SOURCE = "header:GpuKernelSpec"

GpuKernelSpecProto = spec_pb2.GpuKernelSpecProto

# Bytes per element as laid out in device memory. Sub-byte types are counted
# as one byte each: XLA stores them unpacked unless a layout says otherwise,
# and the layout is not read here, so this errs toward larger buffers.
_ELEMENT_BYTES = {
    "PRED": 1,
    "S1": 1,
    "S2": 1,
    "S4": 1,
    "S8": 1,
    "S16": 2,
    "S32": 4,
    "S64": 8,
    "U1": 1,
    "U2": 1,
    "U4": 1,
    "U8": 1,
    "U16": 2,
    "U32": 4,
    "U64": 8,
    "F16": 2,
    "F32": 4,
    "BF16": 2,
    "F64": 8,
    "F8E5M2": 1,
    "F8E4M3": 1,
    "F8E4M3FN": 1,
    "F8E4M3B11FNUZ": 1,
    "F8E3M4": 1,
    "F8E5M2FNUZ": 1,
    "F8E4M3FNUZ": 1,
    "F4E2M1FN": 1,
    "F8E8M0FNU": 1,
    "F6E3M2FN": 1,
    "F6E2M3FN": 1,
    "C64": 8,
    "C128": 16,
}

# CUtensorMap data types are chosen from the element width, which is all the
# TMA descriptor records.
_TMA_DTYPE_BY_ELEMENT_SIZE = {1: "u8", 2: "u16", 4: "u32", 8: "u64"}
_TMA_SWIZZLE_BYTES = {
    spec_pb2.TmaDescriptorProto.SWIZZLE_NONE: 0,
    spec_pb2.TmaDescriptorProto.SWIZZLE_BYTES32: 32,
    spec_pb2.TmaDescriptorProto.SWIZZLE_BYTES64: 64,
    spec_pb2.TmaDescriptorProto.SWIZZLE_BYTES128: 128,
}

_SIMPLE_ESCAPES = {
    "a": 0x07,
    "b": 0x08,
    "f": 0x0C,
    "n": 0x0A,
    "r": 0x0D,
    "t": 0x09,
    "v": 0x0B,
    "\\": 0x5C,
    "?": 0x3F,
    "'": 0x27,
    '"': 0x22,
}
_CESCAPE = {0x0A: "\\n", 0x0D: "\\r", 0x09: "\\t", 0x22: '\\"', 0x27: "\\'", 0x5C: "\\\\"}
_OCTAL = "01234567"
_HEX = "0123456789abcdefABCDEF"


class PtxHeaderError(ValueError):
    """Raised when a PTX header is present but malformed."""


@dataclass(frozen=True)
class LaunchConfig:
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_memory_bytes: int = 0
    source: str = ""

    @property
    def block_size(self) -> int:
        x, y, z = self.block
        return x * y * z


@dataclass(frozen=True)
class KernelArgument:
    index: int
    shape: str | None
    nbytes: int | None
    written: bool = False


@dataclass(frozen=True)
class PtxKernelHeader:
    """Fingerprint and kernel spec read from one dumped PTX file."""

    fingerprint: str
    spec: Any  # GpuKernelSpecProto
    source: str = ""

    @property
    def escaped_fingerprint(self) -> str:
        return c_escape(self.fingerprint)

    @property
    def kernel_name(self) -> str:
        return self.spec.name

    @property
    def launch(self) -> LaunchConfig:
        dims = self.spec.launch_dimensions
        return LaunchConfig(
            grid=_dim3(dims.block_counts.coordinates),
            block=_dim3(dims.thread_counts_per_block.coordinates),
            shared_memory_bytes=int(self.spec.scratch_bytes)
            if self.spec.HasField("scratch_bytes")
            else 0,
            source=f"{self.source or 'PTX'} GpuKernelSpec",
        )

    @property
    def cluster_dims(self) -> tuple[int, int, int] | None:
        dims = self.spec.launch_dimensions
        if not dims.HasField("cluster_dims"):
            return None
        return _dim3(dims.cluster_dims.coordinates)

    @property
    def uses_cluster_launch(self) -> bool:
        cluster = self.cluster_dims
        return cluster is not None and cluster != (1, 1, 1)

    @property
    def arguments(self) -> tuple[KernelArgument, ...]:
        out = []
        for index, arg in enumerate(self.spec.kernel_arguments.args):
            shape, nbytes = _shape_token_and_nbytes(arg.shape)
            out.append(
                KernelArgument(index=index, shape=shape, nbytes=nbytes, written=arg.written)
            )
        return tuple(out)

    @property
    def footprint_nbytes(self) -> int:
        """Largest argument buffer in bytes, or 0 when no size is known."""
        sizes = [arg.nbytes for arg in self.arguments if arg.nbytes]
        return max(sizes, default=0)

    def tensor_map_results(self) -> dict[int, TensorMapSpec | TensorMapError]:
        """Per argument index, the converted TMA layout or why it failed.

        XLA records the exact descriptor it builds at run time, so converted
        layouts are authoritative seeds rather than guesses.
        """
        if not self.spec.HasField("tma_metadata"):
            return {}
        out: dict[int, TensorMapSpec | TensorMapError] = {}
        for index, desc in sorted(self.spec.tma_metadata.arg_index_to_tma_info.items()):
            try:
                out[int(index)] = tensor_map_from_descriptor(desc, index=int(index))
            except TensorMapError as exc:
                out[int(index)] = exc
        return out

    def tensor_maps(self) -> dict[int, TensorMapSpec]:
        """TMA layouts keyed by argument index; raises on any unusable one."""
        out: dict[int, TensorMapSpec] = {}
        for index, result in self.tensor_map_results().items():
            if isinstance(result, TensorMapError):
                raise result
            out[index] = result
        return out

    def as_dict(self) -> dict[str, Any]:
        launch = self.launch
        maps = {
            str(i): ({"error": str(r)} if isinstance(r, TensorMapError) else r.to_dict())
            for i, r in self.tensor_map_results().items()
        }
        return {
            "source": self.source,
            "kernel_name": self.kernel_name,
            "fingerprint": self.fingerprint,
            "escaped_fingerprint": self.escaped_fingerprint,
            "grid": list(launch.grid),
            "block": list(launch.block),
            "shared_memory_bytes": launch.shared_memory_bytes,
            "cluster_dims": list(self.cluster_dims) if self.cluster_dims else None,
            "use_pdl": bool(self.spec.use_pdl),
            "arguments": [
                {
                    "index": a.index,
                    "shape": a.shape,
                    "nbytes": a.nbytes,
                    "written": a.written,
                }
                for a in self.arguments
            ],
            "tensor_maps": maps,
        }


def c_unescape(text: str) -> str:
    """Invert `absl::CEscape` and decode the result as UTF-8.

    Accepts the escapes `absl::CUnescape` accepts for byte strings: simple
    escapes, 1 to 3 octal digits, and `\\x` with 1 or 2 hex digits.
    `absl::CEscape` itself only emits simple and 3-digit octal escapes.
    """
    out = bytearray()
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch != "\\":
            out.extend(ch.encode("utf-8"))
            i += 1
            continue
        if i + 1 >= n:
            raise PtxHeaderError("fingerprint ends with a dangling backslash")
        nxt = text[i + 1]
        if nxt in _SIMPLE_ESCAPES:
            out.append(_SIMPLE_ESCAPES[nxt])
            i += 2
        elif nxt in _OCTAL:
            j = i + 1
            while j < n and j < i + 4 and text[j] in _OCTAL:
                j += 1
            value = int(text[i + 1 : j], 8)
            if value > 0xFF:
                raise PtxHeaderError(f"octal escape out of range: \\{text[i + 1 : j]}")
            out.append(value)
            i = j
        elif nxt == "x":
            j = i + 2
            while j < n and j < i + 4 and text[j] in _HEX:
                j += 1
            if j == i + 2:
                raise PtxHeaderError("\\x escape without hex digits")
            out.append(int(text[i + 2 : j], 16))
            i = j
        else:
            raise PtxHeaderError(f"unsupported escape sequence: \\{nxt}")
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError as exc:
        # CompileIqDb keys are proto3 strings, which must be valid UTF-8.
        raise PtxHeaderError(
            f"unescaped fingerprint is not valid UTF-8 and cannot be a CompileIqDb key: {exc}"
        ) from exc


def c_escape(value: str) -> str:
    """Escape like `absl::CEscape`: simple escapes, then octal for non-printables."""
    out: list[str] = []
    for byte in value.encode("utf-8"):
        if byte in _CESCAPE:
            out.append(_CESCAPE[byte])
        elif 0x20 <= byte < 0x7F:
            out.append(chr(byte))
        else:
            out.append(f"\\{byte:03o}")
    return "".join(out)


def parse_ptx_header(text: str, *, source: str = "") -> PtxKernelHeader | None:
    """Return the header of a dumped PTX text, or None when it has none.

    Only the first two lines are considered, which is where XLA writes the
    header. A `// Fingerprint:` line that is not immediately followed by a
    `// GpuKernelSpec:` line is reported as malformed rather than ignored.
    """
    lines = text.split("\n", 2)
    first = lines[0].removesuffix("\r")
    label = FINGERPRINT_PREFIX.rstrip()
    if not first.startswith(label):
        return None
    where = f" in {source}" if source else ""
    escaped = first[len(label) :]
    if escaped and not escaped.startswith(" "):
        raise PtxHeaderError(f"malformed fingerprint line{where}: {first!r}")
    # Strip exactly the separator space: CEscape leaves spaces unescaped, so
    # any further leading or trailing space belongs to the fingerprint.
    fingerprint = c_unescape(escaped[1:])
    if not fingerprint:
        raise PtxHeaderError(f"empty kernel fingerprint{where}")

    second = lines[1].removesuffix("\r") if len(lines) > 1 else ""
    if not second.startswith(SPEC_PREFIX):
        raise PtxHeaderError(
            f"expected '{SPEC_PREFIX.strip()}' on the line after the fingerprint{where}"
        )
    spec = GpuKernelSpecProto()
    try:
        # Fields this example does not declare (buffer slices, layouts,
        # argument positions) are skipped rather than rejected.
        text_format.Parse(second[len(SPEC_PREFIX) :], spec, allow_unknown_field=True)
    except text_format.ParseError as exc:
        raise PtxHeaderError(f"cannot parse GpuKernelSpec{where}: {exc}") from exc
    if not spec.name:
        raise PtxHeaderError(f"GpuKernelSpec has no kernel name{where}")
    if not spec.HasField("launch_dimensions"):
        raise PtxHeaderError(f"GpuKernelSpec has no launch dimensions{where}")
    return PtxKernelHeader(fingerprint=fingerprint, spec=spec, source=source)


def read_ptx_header(path: Path) -> PtxKernelHeader | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise PtxHeaderError(f"cannot read {path}: {exc}") from exc
    return parse_ptx_header(text, source=str(path))


def require_ptx_header(path: Path) -> PtxKernelHeader:
    """Read a header or explain why this PTX cannot be keyed for XLA."""
    header = read_ptx_header(path)
    if header is None:
        raise PtxHeaderError(
            f"{path} has no '// Fingerprint:' header. Dump PTX with an XLA build "
            "that includes openxla/xla#53032, with --xla_dump_to=<dir> and "
            "--xla_dump_emitter_re=ptx; "
            "XLA writes the header only for kernels that have a GpuKernelSpec"
        )
    return header


def tensor_map_from_descriptor(desc: Any, *, index: int) -> TensorMapSpec:
    """Convert a `TmaDescriptorProto` into this example's `TensorMapSpec`.

    XLA stores the arguments of `cuTensorMapEncodeTiled` directly, so the
    dimension order is already CUDA's innermost-first order.
    """
    where = f"tma_metadata[{index}]"
    dtype = _TMA_DTYPE_BY_ELEMENT_SIZE.get(int(desc.element_size))
    if dtype is None:
        raise TensorMapError(f"{where}: unsupported element_size {desc.element_size}")
    if desc.interleave != spec_pb2.TmaDescriptorProto.INTERLEAVE_NONE:
        raise TensorMapError(f"{where}: interleaved layouts are not supported")
    swizzle = _TMA_SWIZZLE_BYTES.get(desc.swizzle)
    if swizzle is None:
        raise TensorMapError(f"{where}: unknown swizzle {desc.swizzle}")
    spec = TensorMapSpec(
        dtype=dtype,
        dims=tuple(int(d) for d in desc.global_dims),
        box=tuple(int(b) for b in desc.box_dims),
        element_strides=tuple(int(s) for s in desc.element_strides),
        swizzle_bytes=swizzle,
        source=HEADER_SOURCE,
    )
    strides = tuple(int(s) for s in desc.global_strides)
    if strides and strides != spec.strides:
        # TensorMapSpec derives dense strides; a padded layout cannot be
        # expressed yet, so refuse it instead of launching with wrong strides.
        raise TensorMapError(
            f"{where}: global_strides {strides} are not the dense strides "
            f"{spec.strides} this example can encode"
        )
    spec.validate()
    return spec


def _dim3(coords: Any) -> tuple[int, int, int]:
    return (int(coords.x), int(coords.y), int(coords.z))


def _shape_token_and_nbytes(shape: Any) -> tuple[str | None, int | None]:
    name = spec_pb2.PrimitiveType.Name(shape.element_type)
    if name not in _ELEMENT_BYTES:
        return None, None
    dims = [int(d) for d in shape.dimensions]
    numel = 1
    for d in dims:
        numel *= d
    token = f"{name.lower()}[{','.join(str(d) for d in dims)}]"
    return token, numel * _ELEMENT_BYTES[name]
