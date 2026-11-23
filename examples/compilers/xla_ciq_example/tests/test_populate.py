from __future__ import annotations

from pathlib import Path

import pytest

from xla_ciq.cli import main
from xla_ciq.commands.populate import _beats_baseline
from xla_ciq.db import find_acf, load_db
from xla_ciq.search.types import SearchResult

from tests.conftest import (
    DEMO_ESCAPED,
    DEMO_FINGERPRINT,
    DEMO_PTX,
    DUMP_DIR,
    NO_HEADER_PTX,
    OTHER_FINGERPRINT,
    OTHER_PTX,
    populate_argv,
)


def _populate(db: Path, *extra: str) -> int:
    return main(populate_argv(str(db), "--input", str(DEMO_PTX), *extra))


def test_populate_writes_compileiq_db_keyed_by_unescaped_fingerprint(tmp_path, capsys):
    db = tmp_path / "compileiq.db.pb"
    assert _populate(db) == 0
    captured = capsys.readouterr()
    assert "MOCK:" in captured.err
    assert "added: kernel=fusion_demo" in captured.out
    # Printed escaped so a terminal shows the same text as the PTX comment.
    assert f"fingerprint={DEMO_ESCAPED} " in captured.out
    assert "\n  tmp_0" not in captured.out

    loaded = load_db(db)
    assert loaded.format_version == 0
    assert list(loaded.control_files) == [DEMO_FINGERPRINT]
    (acf,) = loaded.control_files[DEMO_FINGERPRINT].files
    assert acf.gpu_arch == "sm_90a"
    assert acf.cuda_version == "13.5.0"
    assert acf.content.startswith(b"MOCK-ACF-v2\n")


def test_populate_normalizes_cuda_version_and_arch(tmp_path):
    db = tmp_path / "db.pb"
    assert _populate(db, "--cuda-version", "13.6.0", "--arch", "sm_100a") == 0
    (acf,) = load_db(db).control_files[DEMO_FINGERPRINT].files
    assert (acf.gpu_arch, acf.cuda_version) == ("sm_100a", "13.6.0")


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--cuda-version", "13.5.1", "non-zero patch"),
        ("--cuda-version", "13", "expected X.Y"),
        ("--arch", "90a", "ptxas target name"),
    ],
)
def test_populate_rejects_values_xla_would_never_match(tmp_path, capsys, option, value, message):
    db = tmp_path / "db.pb"
    assert _populate(db, option, value) == 2
    assert message in capsys.readouterr().err
    assert not db.exists()


def test_populate_text_format_when_suffix_says_so(tmp_path):
    db = tmp_path / "compileiq.textproto"
    assert _populate(db) == 0
    text = db.read_text()
    assert 'key: "(0x16,1x16wm)fused_concatenate {\\n' in text
    assert 'cuda_version: "13.5.0"' in text
    assert find_acf(load_db(db), DEMO_FINGERPRINT, gpu_arch="sm_90a", cuda_version="13.5")


def test_populate_preserves_without_replace(tmp_path, capsys):
    db = tmp_path / "db.pb"
    assert _populate(db) == 0
    first = load_db(db)
    capsys.readouterr()

    assert _populate(db) == 0
    captured = capsys.readouterr()
    assert "preserved:" in captured.out
    assert "search skipped" in captured.err
    assert "--replace" in captured.err
    assert "MOCK:" not in captured.err
    assert load_db(db) == first


def test_populate_replace(tmp_path, capsys):
    db = tmp_path / "db.pb"
    assert _populate(db) == 0
    assert _populate(db, "--replace") == 0
    assert "replaced:" in capsys.readouterr().out
    assert len(load_db(db).control_files[DEMO_FINGERPRINT].files) == 1


def test_populate_adds_a_second_arch_and_version_under_one_fingerprint(tmp_path):
    db = tmp_path / "db.pb"
    assert _populate(db) == 0
    assert _populate(db, "--arch", "sm_100a") == 0
    assert _populate(db, "--cuda-version", "13.6") == 0
    files = load_db(db).control_files[DEMO_FINGERPRINT].files
    assert sorted((f.gpu_arch, f.cuda_version) for f in files) == [
        ("sm_100a", "13.5.0"),
        ("sm_90a", "13.5.0"),
        ("sm_90a", "13.6.0"),
    ]


def test_populate_from_dump_dir_skips_ptx_without_header(tmp_path, capsys):
    db = tmp_path / "db.pb"
    assert main(populate_argv(str(db), "--dump-dir", str(DUMP_DIR))) == 0
    captured = capsys.readouterr()
    assert "no GpuKernelSpec header, skipped" in captured.err
    assert "module_0003.no_spec" in captured.err
    assert sorted(load_db(db).control_files) == sorted([DEMO_FINGERPRINT, OTHER_FINGERPRINT])


def test_populate_kernel_name_filter(tmp_path, capsys):
    db = tmp_path / "db.pb"
    argv = populate_argv(str(db), "--dump-dir", str(DUMP_DIR), "--kernel-name", "fusion_other")
    assert main(argv) == 0
    assert list(load_db(db).control_files) == [OTHER_FINGERPRINT]

    argv = populate_argv(str(db), "--dump-dir", str(DUMP_DIR), "--kernel-name", "nope")
    assert main(argv) == 2
    assert "nope" in capsys.readouterr().err


def test_populate_searches_a_repeated_fingerprint_once(tmp_path, capsys):
    copy = tmp_path / "copy.ptx"
    copy.write_text(DEMO_PTX.read_text())
    db = tmp_path / "db.pb"
    argv = populate_argv(str(db), "--input", str(DEMO_PTX), "--input", str(copy))
    assert main(argv) == 0
    captured = capsys.readouterr()
    assert captured.err.count("MOCK: kernel=fusion_demo") == 1
    assert "searched once" in captured.err


def test_populate_requires_a_header(tmp_path, capsys):
    db = tmp_path / "db.pb"
    assert main(populate_argv(str(db), "--input", str(NO_HEADER_PTX))) == 2
    err = capsys.readouterr().err
    assert "no '// Fingerprint:' header" in err
    assert not db.exists()


def test_populate_requires_an_input(tmp_path, capsys):
    db = tmp_path / "db.pb"
    assert main(populate_argv(str(db))) == 2
    assert "--input" in capsys.readouterr().err


def test_populate_rejects_missing_and_non_ptx_input(tmp_path):
    db = tmp_path / "db.pb"
    assert main(populate_argv(str(db), "--input", str(tmp_path / "missing.ptx"))) == 2
    mlir = tmp_path / "kernel.mlir"
    mlir.write_text("module {}")
    assert main(populate_argv(str(db), "--input", str(mlir))) == 2
    assert not db.exists()


@pytest.mark.parametrize(
    ("removed_option", "value"),
    [
        ("--golden", "reference.bin"),
        ("--tolerance", "1e-3"),
        ("--timeout", "60"),
        ("--shapes", "f32[1]"),
        ("--block-size", "256"),
    ],
)
def test_populate_rejects_removed_options(tmp_path, capsys, removed_option, value):
    db = tmp_path / "db.pb"
    code = _populate(db, removed_option, value)
    captured = capsys.readouterr()
    assert code == 2
    assert "No such option" in captured.err
    assert removed_option in captured.err
    assert not db.exists()


def test_beats_baseline_policy():
    assert _beats_baseline(1.0, 0.9) is True
    assert _beats_baseline(1.0, 1.0) is False
    assert _beats_baseline(1.0, 1.1) is False
    assert _beats_baseline(None, 0.5) is True


def test_populate_defaults_to_mock(tmp_path, capsys):
    db = tmp_path / "db.pb"
    assert main(["bundle", "populate", str(db), "--input", str(DEMO_PTX)]) == 0
    assert db.is_file()
    assert "MOCK:" in capsys.readouterr().err


class _FixedEngine:
    def __init__(self, result: SearchResult):
        self.result = result
        self.requests = []

    def run(self, request):
        self.requests.append(request)
        return self.result


def _use_engine(monkeypatch, engine) -> None:
    monkeypatch.setattr(
        "xla_ciq.commands.populate.get_search_engine", lambda mock=False: engine
    )


def test_populate_passes_header_and_major_minor_to_search(tmp_path, monkeypatch):
    engine = _FixedEngine(SearchResult(acf_bytes=b"acf", notes=[]))
    _use_engine(monkeypatch, engine)
    assert _populate(tmp_path / "db.pb", "--cuda-version", "13.5.0") == 0
    (request,) = engine.requests
    assert request.kernel_name == "fusion_demo"
    assert request.header.fingerprint == DEMO_FINGERPRINT
    assert request.cuda_version == "13.5"


def test_populate_skips_acf_when_slower_than_baseline(tmp_path, monkeypatch, capsys):
    _use_engine(
        monkeypatch,
        _FixedEngine(SearchResult(acf_bytes=b"slower", notes=[], score=1.2, baseline_ms=1.0)),
    )
    db = tmp_path / "db.pb"
    assert _populate(db) == 0
    captured = capsys.readouterr()
    assert "no_gain:" in captured.err
    assert "skipped_no_gain:" in captured.out
    assert not load_db(db).control_files


def test_populate_removes_existing_entry_when_new_search_has_no_gain(
    tmp_path, monkeypatch, capsys
):
    db = tmp_path / "db.pb"
    assert _populate(db) == 0
    _use_engine(
        monkeypatch,
        _FixedEngine(SearchResult(acf_bytes=b"slower", notes=[], score=1.2, baseline_ms=1.0)),
    )
    assert _populate(db, "--replace") == 0
    assert "removed_no_gain:" in capsys.readouterr().out
    assert not load_db(db).control_files


def test_populate_keep_slower_acf(tmp_path, monkeypatch):
    _use_engine(
        monkeypatch,
        _FixedEngine(SearchResult(acf_bytes=b"slower", notes=[], score=1.2, baseline_ms=1.0)),
    )
    db = tmp_path / "db.pb"
    assert _populate(db, "--keep-slower-acf") == 0
    acf = find_acf(load_db(db), DEMO_FINGERPRINT, gpu_arch="sm_90a", cuda_version="13.5")
    assert acf.content == b"slower"


def test_unlaunchable_kernel_is_left_out(tmp_path, monkeypatch, capsys):
    from xla_ciq.search.types import UnlaunchableShapeError

    class Unlaunchable:
        def run(self, request):
            if request.kernel_name == "fusion_other":
                raise UnlaunchableShapeError("cluster launch")
            return SearchResult(acf_bytes=b"acf", notes=[])

    _use_engine(monkeypatch, Unlaunchable())
    db = tmp_path / "db.pb"
    argv = populate_argv(str(db), "--input", str(DEMO_PTX), "--input", str(OTHER_PTX))
    assert main(argv) == 0
    assert "skipped_unlaunchable: kernel=fusion_other" in capsys.readouterr().err
    assert list(load_db(db).control_files) == [DEMO_FINGERPRINT]


def test_non_seed_tma_winner_leaves_existing_db_unchanged(tmp_path, monkeypatch, capsys):
    from xla_ciq.search.compileiq_runtime import _require_seed_equivalent_winner
    from xla_ciq.xla.tensor_map import TensorMapSpec

    db = tmp_path / "db.pb"
    assert _populate(db) == 0
    before = db.read_bytes()
    capsys.readouterr()

    seed = TensorMapSpec(dtype="f32", dims=(64,), box=(16,), swizzle_bytes=0)
    winner = TensorMapSpec(dtype="f32", dims=(64,), box=(32,), swizzle_bytes=0)

    class NonSeedWinnerEngine:
        def run(self, request):
            _require_seed_equivalent_winner(
                seed_maps={0: seed},
                winning_maps={0: winner},
                sweep_indices=(0,),
            )
            raise AssertionError("non-seed winner unexpectedly accepted")

    _use_engine(monkeypatch, NonSeedWinnerEngine())
    code = main(
        ["bundle", "populate", str(db), "--input", str(DEMO_PTX), "--replace",
         "--sweep-tensor-map-tiles"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "winner=box=(32,),swizzle=0B" in captured.err
    assert "CompileIqDb not modified" in captured.err
    assert db.read_bytes() == before


def test_seed_equivalent_tma_winner_is_stored(tmp_path, monkeypatch):
    from xla_ciq.search.compileiq_runtime import _require_seed_equivalent_winner
    from xla_ciq.xla.tensor_map import TensorMapSpec

    seed = TensorMapSpec(dtype="f32", dims=(64,), box=(16,), swizzle_bytes=0)

    class SeedEquivalentWinnerEngine:
        def run(self, request):
            _require_seed_equivalent_winner(
                seed_maps={0: seed}, winning_maps={0: seed}, sweep_indices=(0,)
            )
            return SearchResult(acf_bytes=b"seed-equivalent-acf", notes=[])

    _use_engine(monkeypatch, SeedEquivalentWinnerEngine())
    db = tmp_path / "db.pb"
    assert main(
        ["bundle", "populate", str(db), "--input", str(DEMO_PTX), "--sweep-tensor-map-tiles"]
    ) == 0
    acf = find_acf(load_db(db), DEMO_FINGERPRINT, gpu_arch="sm_90a", cuda_version="13.5")
    assert acf.content == b"seed-equivalent-acf"
