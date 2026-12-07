from __future__ import annotations

import json

from xla_ciq.cli import main

from tests.conftest import DEMO_ESCAPED, DEMO_FINGERPRINT, DEMO_PTX, DUMP_DIR


def test_cli_xla_inspect_json(capsys):
    assert main(["xla", "inspect", str(DUMP_DIR), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    names = [k["kernel_name"] for k in payload["kernels"]]
    assert names == ["fusion_demo", "fusion_other"]
    demo = payload["kernels"][0]
    assert demo["fingerprint"] == DEMO_FINGERPRINT
    assert demo["grid"] == [4, 1, 1]
    assert demo["block"] == [256, 1, 1]
    assert demo["arguments"][1] == {
        "index": 1, "shape": "f32[2048]", "nbytes": 8192, "written": True
    }
    assert [p.endswith("module_0003.no_spec.sm_90a.ptx") for p in payload["without_header"]] == [
        True
    ]


def test_cli_xla_inspect_text_single_file(capsys):
    assert main(["xla", "inspect", str(DEMO_PTX)]) == 0
    out = capsys.readouterr().out
    assert "kernel: fusion_demo" in out
    assert f"fingerprint: {DEMO_ESCAPED}\n" in out
    assert "launch: grid=(4, 1, 1) block=(256, 1, 1) shared_memory_bytes=0" in out


def test_cli_xla_inspect_kernel_filter(capsys):
    assert main(["xla", "inspect", str(DUMP_DIR), "--kernel-name", "fusion_other", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [k["kernel_name"] for k in payload["kernels"]] == ["fusion_other"]
    assert main(["xla", "inspect", str(DUMP_DIR), "--kernel-name", "missing"]) == 2


def test_cli_xla_inspect_reports_malformed_header(tmp_path, capsys):
    bad = tmp_path / "bad.ptx"
    bad.write_text("// Fingerprint: fp\n.version 8.0\n")
    assert main(["xla", "inspect", str(tmp_path)]) == 1
    assert "GpuKernelSpec" in capsys.readouterr().err


def test_cli_xla_inspect_skips_directories_named_ptx(tmp_path, capsys):
    (tmp_path / "cache.ptx").mkdir()
    (tmp_path / "kernel.ptx").write_text(DEMO_PTX.read_text())
    assert main(["xla", "inspect", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [k["kernel_name"] for k in payload["kernels"]] == ["fusion_demo"]
    assert payload["errors"] == []


def test_cli_xla_inspect_kernel_miss_keeps_parse_errors(tmp_path, capsys):
    bad = tmp_path / "bad.ptx"
    bad.write_text("// Fingerprint: fp\n.version 8.0\n")
    assert main(["xla", "inspect", str(tmp_path), "--kernel-name", "fusion_demo"]) == 2
    err = capsys.readouterr().err
    assert "bad.ptx" in err and "GpuKernelSpec" in err
    assert "no PTX header for kernel 'fusion_demo'" in err


def test_cli_xla_inspect_missing_path(tmp_path):
    assert main(["xla", "inspect", str(tmp_path / "missing")]) == 2
