from __future__ import annotations

import pytest

from xla_ciq.search.kernel_launch import prepare_launch
from xla_ciq.search.types import UnlaunchableShapeError
from xla_ciq.xla.ptx_header import (
    HEADER_SOURCE,
    PtxHeaderError,
    c_escape,
    c_unescape,
    parse_ptx_header,
    read_ptx_header,
    require_ptx_header,
)
from xla_ciq.xla.tensor_map import TensorMapError

from tests.conftest import (
    DEMO_ESCAPED,
    DEMO_FINGERPRINT,
    DEMO_PTX,
    NO_HEADER_PTX,
    demo_spec,
    with_header,
)
from tests.test_ptx_meta import TMA_STORE_PTX

BODY = NO_HEADER_PTX.read_text()


# --- fingerprint escaping ---------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "plain-fingerprint",
        "with space and trailing space ",
        " leading space",
        'quote"single\'back\\slash',
        "newline\nand\ttab\rcr",
        "ctrl\x01\x1f\x7f",
        "non-ascii é 中",
        "\\001 looks escaped but is literal",
    ],
)
def test_escape_round_trip(raw):
    escaped = c_escape(raw)
    assert "\n" not in escaped and "\r" not in escaped
    assert escaped.isascii()
    assert c_unescape(escaped) == raw


def test_escape_matches_absl_cescape_output():
    # absl::CEscape uses simple escapes for \n \r \t " ' \\ and 3-digit octal
    # for other non-printable bytes, including each byte of a UTF-8 sequence.
    assert c_escape('a"b\n\x01é') == 'a\\"b\\n\\001\\303\\251'


@pytest.mark.parametrize(
    ("escaped", "raw"),
    [
        ("\\x41\\x7e", "A~"),
        ("\\0", "\x00"),
        ("\\101\\1012", "AA2"),
        ("\\?\\a\\b\\f\\v", "?\a\b\f\v"),
    ],
)
def test_unescape_accepts_other_cunescape_forms(escaped, raw):
    assert c_unescape(escaped) == raw


@pytest.mark.parametrize(
    ("escaped", "match"),
    [
        ("dangling\\", "dangling backslash"),
        ("\\q", "unsupported escape"),
        ("\\x", "without hex digits"),
        ("\\777", "out of range"),
        ("\\377", "not valid UTF-8"),
    ],
)
def test_unescape_rejects_bad_input(escaped, match):
    with pytest.raises(PtxHeaderError, match=match):
        c_unescape(escaped)


# --- header parsing ---------------------------------------------------------


def test_fixture_header_is_unescaped_and_parsed():
    header = read_ptx_header(DEMO_PTX)
    assert header is not None
    assert header.fingerprint == DEMO_FINGERPRINT
    assert header.escaped_fingerprint == DEMO_ESCAPED
    assert header.fingerprint.count("\n") == 4
    assert header.kernel_name == "fusion_demo"
    launch = header.launch
    assert launch.grid == (4, 1, 1)
    assert launch.block == (256, 1, 1)
    assert launch.shared_memory_bytes == 0
    assert [a.shape for a in header.arguments] == ["f32[1024]", "f32[2048]"]
    assert [a.written for a in header.arguments] == [False, True]
    assert header.footprint_nbytes == 8192
    assert header.tensor_maps() == {}


def test_header_fingerprint_keeps_inner_spaces():
    # with_header adds the separator space; the fingerprint itself starts
    # with two spaces and ends with one.
    text = with_header("  two leading, one trailing ", demo_spec(), BODY)
    assert parse_ptx_header(text).fingerprint == "  two leading, one trailing "


def test_header_accepts_crlf_line_endings():
    text = with_header("fp", demo_spec(), BODY).replace("\n", "\r\n")
    header = parse_ptx_header(text)
    assert header.fingerprint == "fp"
    assert header.kernel_name == "fusion_demo"


def test_header_only_file_parses():
    header = parse_ptx_header(f"// Fingerprint: fp\n// GpuKernelSpec: {demo_spec()}")
    assert header.kernel_name == "fusion_demo"


def test_shared_memory_and_unknown_fields():
    spec = demo_spec(
        extra=(
            "scratch_bytes: 49152 use_pdl: true future_field: 7 "
            "future_message { nested { deeper: \"x\" } }"
        )
    )
    header = parse_ptx_header(with_header("fp", spec))
    assert header.launch.shared_memory_bytes == 49152
    assert header.spec.use_pdl


@pytest.mark.parametrize(
    "text",
    [
        BODY,
        "",
        "// some other comment\n// Fingerprint: fp\n// GpuKernelSpec: " + demo_spec(),
        "\n// Fingerprint: fp\n// GpuKernelSpec: " + demo_spec(),
        BODY + "\n// Fingerprint: fp\n// GpuKernelSpec: " + demo_spec(),
    ],
)
def test_missing_header_returns_none(text):
    assert parse_ptx_header(text) is None


def test_require_header_explains_missing_header():
    assert read_ptx_header(NO_HEADER_PTX) is None
    with pytest.raises(PtxHeaderError, match="openxla/xla#53032"):
        require_ptx_header(NO_HEADER_PTX)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        # A raw newline in the fingerprint would split the header; XLA never
        # writes that because CEscape turns it into \n.
        ("// Fingerprint: fp\nrest\n// GpuKernelSpec: " + demo_spec(), "GpuKernelSpec"),
        ("// Fingerprint: fp\n\n// GpuKernelSpec: " + demo_spec(), "GpuKernelSpec"),
        ("// Fingerprint: fp\n" + BODY, "GpuKernelSpec"),
        ("// Fingerprint: fp", "GpuKernelSpec"),
        ("// Fingerprint: \n// GpuKernelSpec: " + demo_spec(), "empty kernel fingerprint"),
        ("// Fingerprint:\n// GpuKernelSpec: " + demo_spec(), "empty kernel fingerprint"),
        ("// Fingerprint:fp\n// GpuKernelSpec: " + demo_spec(), "malformed"),
        ("// Fingerprint: fp\\\n// GpuKernelSpec: " + demo_spec(), "dangling"),
        ("// Fingerprint: fp\n// GpuKernelSpec: name: ", "cannot parse"),
        ("// Fingerprint: fp\n// GpuKernelSpec: name: \"k\"", "launch dimensions"),
        (
            "// Fingerprint: fp\n// GpuKernelSpec: launch_dimensions { }",
            "no kernel name",
        ),
    ],
)
def test_malformed_header_is_an_error(text, match):
    with pytest.raises(PtxHeaderError, match=match):
        parse_ptx_header(text)


def test_spec_wrapped_over_two_lines_is_rejected():
    spec = demo_spec()
    head, tail = spec[:40], spec[40:]
    with pytest.raises(PtxHeaderError, match="cannot parse"):
        parse_ptx_header(f"// Fingerprint: fp\n// GpuKernelSpec: {head}\n{tail}\n")


# --- launch and TMA metadata ------------------------------------------------

TMA_SPEC = (
    'name: "tma_store" launch_dimensions { block_counts { coordinates { x: 2 y: 1 z: 1 } } '
    "thread_counts_per_block { coordinates { x: 128 y: 1 z: 1 } } } "
    "kernel_arguments { args { shape { element_type: BF16 dimensions: 8 dimensions: 2048 } } "
    "args { shape { element_type: BF16 dimensions: 8 dimensions: 2048 } written: true } } "
    "tma_metadata { arg_index_to_tma_info { key: 1 value { element_size: 2 "
    "global_dims: 2048 global_dims: 8 global_strides: 4096 box_dims: 64 box_dims: 8 "
    "element_strides: 1 element_strides: 1 swizzle: SWIZZLE_BYTES128 } } }"
)


def test_tma_metadata_becomes_an_authoritative_layout():
    header = parse_ptx_header(with_header("fp", TMA_SPEC, TMA_STORE_PTX))
    spec = header.tensor_maps()[1]
    assert spec.dims == (2048, 8)
    assert spec.box == (64, 8)
    assert spec.swizzle_bytes == 128
    assert spec.element_size == 2
    assert spec.source == HEADER_SOURCE


def test_non_dense_tma_strides_are_rejected():
    spec = TMA_SPEC.replace("global_strides: 4096", "global_strides: 8192")
    header = parse_ptx_header(with_header("fp", spec, TMA_STORE_PTX))
    assert isinstance(header.tensor_map_results()[1], TensorMapError)
    with pytest.raises(TensorMapError, match="dense"):
        header.tensor_maps()


def test_prepare_launch_uses_header_layout_and_footprint():
    # The rank-5 fixture PTX needs a rank-5 layout, so a rank-2 header layout
    # is reported as a gap rather than launched.
    header = parse_ptx_header(with_header("fp", TMA_SPEC, TMA_STORE_PTX))
    prepared = prepare_launch(header=header, ptx_text=TMA_STORE_PTX)
    assert prepared.launch.grid == (2, 1, 1)
    assert prepared.footprint_nbytes == 8 * 2048 * 2
    assert prepared.footprint_token == "u8[32768]"
    assert not prepared.plan.is_complete
    assert any("rank 5 in PTX" in note for note in prepared.plan.notes)


def test_prepare_launch_rejects_block_that_contradicts_reqntid():
    spec = TMA_SPEC.replace("x: 128", "x: 64")
    header = parse_ptx_header(with_header("fp", spec, TMA_STORE_PTX))
    # Skipped as unlaunchable, so one such kernel does not abort a whole run.
    with pytest.raises(UnlaunchableShapeError, match="reqntid"):
        prepare_launch(header=header, ptx_text=TMA_STORE_PTX)


def test_cluster_launch_is_skipped_as_unlaunchable():
    spec = demo_spec().replace(
        "} } } kernel_arguments",
        "} } cluster_dims { coordinates { x: 2 y: 1 z: 1 } } } kernel_arguments",
        1,
    )
    header = parse_ptx_header(with_header("fp", spec, BODY))
    assert header.cluster_dims == (2, 1, 1)
    with pytest.raises(UnlaunchableShapeError, match="cluster"):
        prepare_launch(header=header, ptx_text=BODY)


def test_trivial_cluster_is_not_a_cluster_launch():
    spec = demo_spec().replace(
        "} } } kernel_arguments",
        "} } cluster_dims { coordinates { x: 1 y: 1 z: 1 } } } kernel_arguments",
        1,
    )
    header = parse_ptx_header(with_header("fp", spec, BODY))
    assert not header.uses_cluster_launch
    assert prepare_launch(header=header, ptx_text=BODY).plan.is_complete


def test_sub_byte_and_tuple_arguments():
    spec = (
        'name: "k" launch_dimensions { } kernel_arguments { '
        "args { shape { element_type: S4 dimensions: 10 } } "
        "args { shape { element_type: TUPLE } } }"
    )
    header = parse_ptx_header(with_header("fp", spec))
    assert [(a.shape, a.nbytes) for a in header.arguments] == [("s4[10]", 10), (None, None)]
    assert header.footprint_nbytes == 10
