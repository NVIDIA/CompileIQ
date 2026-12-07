from __future__ import annotations

import json

from xla_ciq.cli import main
from xla_ciq.db import content_sha256, new_db, save_db, upsert_acf

from tests.conftest import DEMO_ESCAPED, DEMO_FINGERPRINT, DEMO_PTX, NO_HEADER_PTX, OTHER_PTX

ACF = b"MOCK-ACF-for-evaluate"


def _seed(path, *, arch: str = "sm_90a", version: str = "13.5") -> None:
    db = new_db()
    upsert_acf(db, fingerprint=DEMO_FINGERPRINT, gpu_arch=arch, cuda_version=version, content=ACF)
    save_db(path, db)


def test_bundle_evaluate_mock_selects_by_header_fingerprint(tmp_path, capsys):
    path = tmp_path / "db.pb"
    _seed(path)
    code = main(["bundle", "evaluate", str(path), "--input", str(DEMO_PTX), "--mock", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] == 1
    (entry,) = payload["entries"]
    assert entry["ok"] is True
    assert entry["kernel_name"] == "fusion_demo"
    assert entry["fingerprint"] == DEMO_ESCAPED
    assert entry["cuda_version"] == "13.5"
    assert entry["content_sha256"] == content_sha256(ACF)


def test_bundle_evaluate_reports_kernels_without_an_acf(tmp_path, capsys):
    path = tmp_path / "db.pb"
    _seed(path)
    argv = ["bundle", "evaluate", str(path), "--input", str(DEMO_PTX),
            "--input", str(OTHER_PTX), "--json"]
    assert main(argv) == 1
    payload = json.loads(capsys.readouterr().out)
    assert [e["ok"] for e in payload["entries"]] == [True, False]
    assert "without one" in payload["entries"][1]["error"]


def test_bundle_evaluate_matches_arch_and_version_like_xla(tmp_path, capsys):
    path = tmp_path / "db.pb"
    _seed(path, arch="sm_100a")
    assert main(["bundle", "evaluate", str(path), "--input", str(DEMO_PTX)]) == 1
    assert "[FAIL]" in capsys.readouterr().out
    assert main(
        ["bundle", "evaluate", str(path), "--input", str(DEMO_PTX), "--arch", "sm_100a"]
    ) == 0
    assert main(
        ["bundle", "evaluate", str(path), "--input", str(DEMO_PTX), "--arch", "sm_100a",
         "--cuda-version", "13.6"]
    ) == 1


def test_bundle_evaluate_rejects_ptx_without_header(tmp_path, capsys):
    path = tmp_path / "db.pb"
    _seed(path)
    assert main(["bundle", "evaluate", str(path), "--input", str(NO_HEADER_PTX)]) == 2
    assert "Fingerprint" in capsys.readouterr().err


def test_bundle_evaluate_rejects_bad_options(tmp_path):
    path = tmp_path / "db.pb"
    _seed(path)
    base = ["bundle", "evaluate", str(path), "--input", str(DEMO_PTX)]
    assert main([*base, "--rounds", "0"]) == 2
    assert main([*base, "--cuda-version", "13"]) == 2
    assert main([*base, "--cuda-version", "13.4"]) == 2
    assert main(["bundle", "evaluate", str(tmp_path / "nope.pb"), "--input", str(DEMO_PTX)]) == 2
