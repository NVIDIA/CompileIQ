"""A CompileIqDb result must be measured with the TMA layout XLA builds."""

from __future__ import annotations

import json
import sys
import types

import pytest

from xla_ciq.cli import main
from xla_ciq.db import load_db, new_db, save_db, upsert_acf
from xla_ciq.search import compileiq_runtime
from xla_ciq.search.compileiq_runtime import (
    CompileIqRuntimeEngine,
    _require_header_layouts,
)
from xla_ciq.search.types import SearchError
from xla_ciq.xla.ptx_header import parse_ptx_header
from xla_ciq.xla.tensor_map import TensorMapSpec

from tests.conftest import with_header
from tests.test_ptx_meta import TMA_LOAD_PTX

# tma_load: param 0 is a rank-1 descriptor, param 1 a pointer, .reqntid 32.
TMA_LOAD_SPEC = (
    'name: "tma_load" launch_dimensions { block_counts { coordinates '
    "{ x: 1 y: 1 z: 1 } } thread_counts_per_block { coordinates "
    "{ x: 32 y: 1 z: 1 } } } kernel_arguments { "
    "args { shape { element_type: F32 dimensions: 1024 } } "
    "args { shape { element_type: F32 dimensions: 1024 } written: true } } "
    "tma_metadata { arg_index_to_tma_info { key: 0 value { element_size: 4 "
    "global_dims: 1024 box_dims: 64 element_strides: 1 } } }"
)
HEADER_LAYOUT = TensorMapSpec(
    dtype="f32", dims=(1024,), box=(64,), element_strides=(1,), swizzle_bytes=0
)


def _header(spec: str = TMA_LOAD_SPEC):
    return parse_ptx_header(with_header("fp", spec, TMA_LOAD_PTX))


def _write_kernel(tmp_path):
    ptx = tmp_path / "module_0001.tma_load.sm_90a.ptx"
    ptx.write_text(with_header("tma\\nload", TMA_LOAD_SPEC, TMA_LOAD_PTX))
    return ptx


def _write_overrides(tmp_path, *, box: int, swizzle: int = 0):
    path = tmp_path / "maps.json"
    path.write_text(
        json.dumps(
            {
                "tma_load": {
                    "params": {
                        "0": {
                            "dtype": "f32",
                            "dims": [1024],
                            "box": [box],
                            "swizzle_bytes": swizzle,
                        }
                    }
                }
            }
        )
    )
    return path


@pytest.fixture
def real_engine_without_gpu(monkeypatch):
    """Run the real engine up to the CUDA probe, with CompileIQ faked out."""
    for name in ("compileiq", "compileiq.ciq", "compileiq.search_spaces",
                 "compileiq.search_spaces.compilers", "compileiq.types"):
        module = types.ModuleType(name)
        module.Search = module.PtxasSearchSpace = module.SearchConfiguration = object
        module.WorkerTypes = types.SimpleNamespace(ISOLATED="isolated")
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(CompileIqRuntimeEngine, "_require_deps", staticmethod(lambda: None))
    probes = []

    def no_launch(**kwargs):
        probes.append(kwargs)
        return None  # "no safe launch": the kernel is skipped, not tuned

    monkeypatch.setattr(compileiq_runtime, "probe_launch", no_launch)
    monkeypatch.setattr(
        "xla_ciq.commands.populate.get_search_engine",
        lambda mock=False: CompileIqRuntimeEngine(),
    )
    return probes


def test_override_that_changes_a_header_descriptor_is_refused_before_search(
    tmp_path, capsys, real_engine_without_gpu
):
    # Tile sweeping is off, so the seed-winner check never runs; the header
    # check must still stop the search before anything is measured or written.
    db = tmp_path / "db.pb"
    existing = new_db()
    upsert_acf(existing, fingerprint="other", gpu_arch="sm_90a",
               cuda_version="13.5", content=b"kept")
    save_db(db, existing)
    before = db.read_bytes()

    ptx = _write_kernel(tmp_path)
    maps = _write_overrides(tmp_path, box=32)
    code = main(
        ["bundle", "populate", str(db), "--input", str(ptx), "--real",
         "--tensor-maps", str(maps), "--cuda-version", "13.5"]
    )
    err = capsys.readouterr().err
    assert code == 1
    assert "differs from the descriptor XLA builds" in err
    assert "header=dims=(1024,),box=(64,)" in err
    assert "measured=dims=(1024,),box=(32,)" in err
    assert "CompileIqDb not modified" in err
    assert real_engine_without_gpu == []
    assert db.read_bytes() == before


def test_override_that_repeats_the_header_layout_reaches_the_launch(
    tmp_path, capsys, real_engine_without_gpu
):
    db = tmp_path / "db.pb"
    ptx = _write_kernel(tmp_path)
    maps = _write_overrides(tmp_path, box=64)
    code = main(
        ["bundle", "populate", str(db), "--input", str(ptx), "--real",
         "--tensor-maps", str(maps), "--cuda-version", "13.5"]
    )
    err = capsys.readouterr().err
    assert code == 0
    assert "skipped_unlaunchable: kernel=tma_load" in err
    assert len(real_engine_without_gpu) == 1
    assert not load_db(db).control_files


def test_measured_layout_must_match_header_after_search():
    # The second gate runs after the search; a swizzle settled differently
    # (for example by the probe) is refused as well.
    header = _header()
    _require_header_layouts(header, {0: HEADER_LAYOUT})
    swizzled = TensorMapSpec(
        dtype="f32", dims=(1024,), box=(64,), element_strides=(1,), swizzle_bytes=32
    )
    with pytest.raises(SearchError, match="swizzle=32B"):
        _require_header_layouts(header, {0: swizzled})
    with pytest.raises(SearchError, match="measured=<missing>"):
        _require_header_layouts(header, {})


def test_default_element_strides_and_dtype_spelling_still_match():
    # The header spells a 4-byte element as u32 and lists element strides;
    # an equivalent override need not.
    header = _header()
    same = TensorMapSpec(dtype="f32", dims=(1024,), box=(64,), swizzle_bytes=0)
    _require_header_layouts(header, {0: same})


def test_parameters_without_a_header_descriptor_may_be_overridden():
    spec = TMA_LOAD_SPEC.replace(
        "tma_metadata { arg_index_to_tma_info { key: 0 value { element_size: 4 "
        "global_dims: 1024 box_dims: 64 element_strides: 1 } } }",
        "",
    )
    header = _header(spec)
    other = TensorMapSpec(dtype="f32", dims=(1024,), box=(16,), swizzle_bytes=0)
    _require_header_layouts(header, {0: other})


def test_unsupported_header_descriptor_cannot_be_overridden_for_the_db():
    header = _header(
        TMA_LOAD_SPEC.replace(
            "element_strides: 1", "element_strides: 1 interleave: INTERLEAVE_BYTES16"
        )
    )
    with pytest.raises(SearchError, match="no override can reproduce it"):
        _require_header_layouts(header, {0: HEADER_LAYOUT})
