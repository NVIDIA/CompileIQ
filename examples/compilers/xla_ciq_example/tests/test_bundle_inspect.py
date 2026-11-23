from __future__ import annotations

import json

from xla_ciq.cli import main
from xla_ciq.db import content_sha256, new_db, save_db, upsert_acf

from tests.conftest import DEMO_FINGERPRINT


def _seed(path) -> None:
    db = new_db()
    upsert_acf(db, fingerprint=DEMO_FINGERPRINT, gpu_arch="sm_90a", cuda_version="13.5",
               content=b"acf-bytes")
    upsert_acf(db, fingerprint=DEMO_FINGERPRINT, gpu_arch="sm_100a", cuda_version="13.5",
               content=b"acf-100")
    save_db(path, db)


def test_bundle_inspect_text(tmp_path, capsys):
    path = tmp_path / "db.pb"
    _seed(path)
    assert main(["bundle", "inspect", str(path)]) == 0
    out = capsys.readouterr().out
    assert "format_version: 0" in out
    assert "fingerprints: 1" in out
    assert "control_files: 2" in out
    assert 'fingerprint=fusion_demo\\001\\"v1\\"' in out
    assert "gpu_arch=sm_90a cuda_version=13.5.0 acf_bytes=9" in out
    assert "problem:" not in out


def test_bundle_inspect_json(tmp_path, capsys):
    path = tmp_path / "db.textproto"
    _seed(path)
    assert main(["bundle", "inspect", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["format_version"] == 0
    (entry,) = payload["entries"]
    assert entry["fingerprint"] == DEMO_FINGERPRINT
    assert entry["escaped_fingerprint"] == 'fusion_demo\\001\\"v1\\"'
    assert entry["files"][0] == {
        "gpu_arch": "sm_90a",
        "cuda_version": "13.5.0",
        "acf_bytes": 9,
        "content_sha256": content_sha256(b"acf-bytes"),
    }
    assert payload["problems"] == []


def test_bundle_inspect_reports_entries_xla_would_skip(tmp_path, capsys):
    path = tmp_path / "db.textproto"
    path.write_text(
        'control_files { key: "k" value { files { content: "x" gpu_arch: "sm_90a" '
        'cuda_version: "13.5" } } }\n'
    )
    assert main(["bundle", "inspect", str(path)]) == 1
    assert "not X.Y.0" in capsys.readouterr().out


def test_bundle_inspect_missing_and_unsupported(tmp_path, capsys):
    assert main(["bundle", "inspect", str(tmp_path / "missing.pb")]) == 2
    bad = tmp_path / "v1.textproto"
    bad.write_text("format_version: 1\n")
    assert main(["bundle", "inspect", str(bad)]) == 1
    assert "format_version" in capsys.readouterr().err
