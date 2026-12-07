from __future__ import annotations

import sys
from pathlib import Path

import pytest

from xla_ciq import compileiq_db_pb2
from xla_ciq.db import (
    DbError,
    db_problems,
    decode_db,
    encode_db,
    find_acf,
    load_db,
    major_minor,
    new_db,
    normalize_cuda_version,
    remove_acf,
    require_supported_cuda_version,
    save_db,
    upsert_acf,
    validate_gpu_arch,
)

SCHEMA = Path(__file__).parents[1] / "schemas" / "compileiq_db.proto"
FP = 'fusion_demo\x01"v1"'


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("13.5", "13.5"),
        ("13.5.0", "13.5"),
        ("13.5.1", "13.5"),
        (" 13.10 ", "13.10"),
        ("14.0.2", "14.0"),
    ],
)
def test_cuda_version_is_stored_as_major_minor(value, expected):
    assert normalize_cuda_version(value) == expected


@pytest.mark.parametrize("value", ["13", "13.x", "", "v13.5", "13.5.1.2"])
def test_cuda_version_rejects_malformed_versions(value):
    with pytest.raises(DbError):
        normalize_cuda_version(value)


def test_major_minor_for_search_spaces():
    assert major_minor("13.5.0") == "13.5"
    assert major_minor("13.5") == "13.5"


@pytest.mark.parametrize("arch", ["sm_90a", "sm_100a", "sm_120f", "sm_80"])
def test_gpu_arch_accepts_ptxas_target_names(arch):
    assert validate_gpu_arch(arch) == arch


@pytest.mark.parametrize(
    "arch", ["90a", "compute_90a", "SM_90A", "sm90a", "", "sm_\u0669\u0660a"]
)
def test_gpu_arch_rejects_other_spellings(arch):
    with pytest.raises(DbError):
        validate_gpu_arch(arch)


@pytest.mark.parametrize("stored", ["sm_90a\n", "sm_\u0669\u0660a"])
def test_inspect_rejects_arch_xla_cannot_match(stored):
    db = new_db()
    db.control_files[FP].files.add(content=b"x", gpu_arch=stored, cuda_version="13.5")
    assert any("not a ptxas target name" in p for p in db_problems(db))


def test_target_cuda_version_must_be_13_5_or_newer():
    assert require_supported_cuda_version("13.5.2") == "13.5"
    assert require_supported_cuda_version("14.0") == "14.0"
    with pytest.raises(DbError, match="below 13.5"):
        require_supported_cuda_version("13.4")


def test_inspect_flags_entries_below_13_5():
    db = new_db()
    db.control_files[FP].files.add(content=b"x", gpu_arch="sm_90a", cuda_version="13.4")
    assert any("below 13.5" in p for p in db_problems(db))


def test_unwritable_destination_is_a_db_error(tmp_path):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    with pytest.raises(DbError, match="cannot write CompileIqDb"):
        save_db(blocker / "db.pb", new_db())


def test_writer_uses_xla_field_values():
    db = new_db()
    assert upsert_acf(
        db, fingerprint=FP, gpu_arch="sm_90a", cuda_version="13.5", content=b"acf"
    ) == "added"
    acf = db.control_files[FP].files[0]
    assert acf.cuda_version == "13.5"
    assert acf.gpu_arch == "sm_90a"
    assert acf.content == b"acf"
    assert db.format_version == 0


@pytest.mark.parametrize("suffix", [".pb", ".bin", ".textproto", ".pbtxt", ".txt"])
def test_round_trip_text_and_binary(tmp_path, suffix):
    db = new_db()
    upsert_acf(db, fingerprint=FP, gpu_arch="sm_90a", cuda_version="13.5", content=b"\x00\xffA")
    upsert_acf(db, fingerprint=FP, gpu_arch="sm_100a", cuda_version="13.5", content=b"B")
    upsert_acf(db, fingerprint="other", gpu_arch="sm_90a", cuda_version="13.6", content=b"C")
    path = tmp_path / f"db{suffix}"
    save_db(path, db)
    raw = path.read_bytes()
    if suffix in {".textproto", ".pbtxt", ".txt"}:
        assert raw.decode("utf-8").startswith("control_files {")
    loaded = load_db(path)
    assert loaded == db
    assert find_acf(loaded, FP, gpu_arch="sm_100a", cuda_version="13.5.0").content == b"B"


def test_reads_hand_written_text_proto():
    text = b"""
format_version: 0
control_files {
  key: "fusion_demo\\001\\"v1\\""
  value {
    files { content: "acf-bytes" gpu_arch: "sm_90a" cuda_version: "13.5" }
  }
}
"""
    db = decode_db(text)
    assert find_acf(db, FP, gpu_arch="sm_90a", cuda_version="13.5").content == b"acf-bytes"


def test_empty_file_is_an_empty_db():
    db = decode_db(b"")
    assert db.format_version == 0
    assert not db.control_files


def test_rejects_unsupported_format_version():
    db = compileiq_db_pb2.CompileIqDb(format_version=1)
    with pytest.raises(DbError, match="format_version"):
        decode_db(db.SerializeToString())
    with pytest.raises(DbError, match="format_version"):
        decode_db(b"format_version: 2\n")
    with pytest.raises(DbError, match="refusing"):
        encode_db(db)


def test_rejects_garbage():
    with pytest.raises(DbError, match="text or binary"):
        decode_db(b"\xff\xff\xff\xff")


def test_find_acf_uses_first_match_like_xla():
    db = new_db()
    files = db.control_files[FP].files
    files.add(content=b"first", gpu_arch="sm_90a", cuda_version="13.5")
    files.add(content=b"second", gpu_arch="sm_90a", cuda_version="13.5")
    files.add(content=b"other-arch", gpu_arch="sm_100a", cuda_version="13.5")
    assert find_acf(db, FP, gpu_arch="sm_90a", cuda_version="13.5").content == b"first"
    assert find_acf(db, FP, gpu_arch="sm_90a", cuda_version="13.5.2").content == b"first"
    assert find_acf(db, FP, gpu_arch="sm_90a", cuda_version="13.6") is None
    assert find_acf(db, FP, gpu_arch="sm_89", cuda_version="13.5") is None
    assert find_acf(db, "missing", gpu_arch="sm_90a", cuda_version="13.5") is None
    assert any("only uses the first" in p for p in db_problems(db))


def test_find_acf_does_not_match_an_x_y_z_entry():
    # XLA compares against "13.5" (openxla/xla af18050), so an entry stored as
    # "13.5.0", which XLA at 4eb573d matched, never applies.
    db = new_db()
    db.control_files[FP].files.add(content=b"x", gpu_arch="sm_90a", cuda_version="13.5.0")
    assert find_acf(db, FP, gpu_arch="sm_90a", cuda_version="13.5") is None
    assert any("not X.Y" in p for p in db_problems(db))
    with pytest.raises(DbError, match="not X.Y"):
        encode_db(db)


def test_preserve_replace_and_remove():
    db = new_db()
    kw = {"fingerprint": FP, "gpu_arch": "sm_90a", "cuda_version": "13.5"}
    assert upsert_acf(db, content=b"one", **kw) == "added"
    assert upsert_acf(db, content=b"two", **kw) == "preserved"
    assert find_acf(db, FP, gpu_arch="sm_90a", cuda_version="13.5").content == b"one"
    assert upsert_acf(db, content=b"two", replace=True, **kw) == "replaced"
    assert len(db.control_files[FP].files) == 1
    assert find_acf(db, FP, gpu_arch="sm_90a", cuda_version="13.5").content == b"two"

    upsert_acf(db, fingerprint=FP, gpu_arch="sm_100a", cuda_version="13.5", content=b"b")
    assert remove_acf(db, **kw)
    assert [f.gpu_arch for f in db.control_files[FP].files] == ["sm_100a"]
    assert not remove_acf(db, **kw)
    assert remove_acf(db, fingerprint=FP, gpu_arch="sm_100a", cuda_version="13.5.0")
    assert FP not in db.control_files


def test_upsert_rejects_empty_values():
    db = new_db()
    with pytest.raises(DbError):
        upsert_acf(db, fingerprint="", gpu_arch="sm_90a", cuda_version="13.5", content=b"x")
    with pytest.raises(DbError):
        upsert_acf(db, fingerprint=FP, gpu_arch="sm_90a", cuda_version="13.5", content=b"")


def test_atomic_save_leaves_no_temp_file(tmp_path):
    path = tmp_path / "nested" / "db.pb"
    save_db(path, new_db())
    assert path.is_file()
    assert [p.name for p in path.parent.iterdir()] == ["db.pb"]


def test_concurrent_saves_use_distinct_temp_files(tmp_path, monkeypatch):
    import os

    path = tmp_path / "db.pb"
    sources: list[Path] = []
    real_replace = os.replace

    def recording_replace(src, dst):
        sources.append(Path(src))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", recording_replace)
    save_db(path, new_db())
    save_db(path, new_db())
    assert len(set(sources)) == 2
    assert all(src.parent == tmp_path for src in sources)
    assert all(src.name != path.name + ".tmp" for src in sources)


def test_failed_save_removes_its_temp_file_and_keeps_the_old_db(tmp_path, monkeypatch):
    import os

    path = tmp_path / "db.pb"
    db = new_db()
    upsert_acf(db, fingerprint=FP, gpu_arch="sm_90a", cuda_version="13.5", content=b"old")
    save_db(path, db)
    before = path.read_bytes()

    def failing_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(DbError, match=r"cannot write CompileIqDb .*disk full"):
        save_db(path, new_db())
    assert [p.name for p in tmp_path.iterdir()] == ["db.pb"]
    assert path.read_bytes() == before


@pytest.mark.skipif(sys.platform == "win32", reason="Windows chmod sets only the read-only flag")
def test_save_keeps_the_existing_file_mode(tmp_path):
    path = tmp_path / "db.pb"
    save_db(path, new_db())
    path.chmod(0o640)
    save_db(path, new_db())
    assert path.stat().st_mode & 0o777 == 0o640


@pytest.mark.parametrize("stored", ["013.05", "13.05", "13.5.0", "13.5.1", "13.5 "])
def test_inspect_rejects_noncanonical_stored_cuda_version(stored):
    db = new_db()
    acf = db.control_files[FP].files.add()
    acf.content = b"x"
    acf.gpu_arch = "sm_90a"
    acf.cuda_version = stored
    problems = db_problems(db)
    assert any("never matches" in p and repr(stored) in p for p in problems)
    with pytest.raises(DbError, match="refusing to write"):
        encode_db(db)


def test_inspect_accepts_canonical_stored_cuda_version():
    db = new_db()
    upsert_acf(db, fingerprint=FP, gpu_arch="sm_90a", cuda_version="13.5", content=b"x")
    assert db.control_files[FP].files[0].cuda_version == "13.5"
    assert db_problems(db) == []


def test_vendored_schema_matches_upstream_field_numbers():
    # Guards against accidental edits to the vendored copy.
    text = SCHEMA.read_text()
    assert "xla/stream_executor/cuda/compileiq_db.proto" in text
    assert "4eb573dcd4857ee03095c34154a3727ef88b51fe" in text
    db_fields = compileiq_db_pb2.CompileIqDb.DESCRIPTOR.fields_by_name
    assert db_fields["format_version"].number == 1
    assert db_fields["control_files"].number == 3
    acf_fields = compileiq_db_pb2.AdvancedControlFile.DESCRIPTOR.fields_by_name
    assert acf_fields["content"].number == 1
    assert acf_fields["gpu_arch"].number == 2
    assert acf_fields["cuda_version"].number == 3
    assert compileiq_db_pb2.CompileIqDb.DESCRIPTOR.full_name == "xla.gpu.CompileIqDb"
