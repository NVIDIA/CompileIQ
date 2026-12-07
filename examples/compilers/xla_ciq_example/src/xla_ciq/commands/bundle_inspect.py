"""Implement `xla-ciq bundle inspect` for an XLA CompileIqDb."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from xla_ciq.db import DbError, content_sha256, db_problems, load_db
from xla_ciq.xla.ptx_header import c_escape


def run_bundle_inspect(*, db_path: Path, as_json: bool = False) -> int:
    if not db_path.is_file():
        print(f"error: CompileIqDb not found: {db_path}", file=sys.stderr)
        return 2
    try:
        message = load_db(db_path)
    except DbError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    entries = []
    for fingerprint, files in sorted(message.control_files.items()):
        rows = []
        for acf in files.files:
            payload = bytes(acf.content)
            rows.append(
                {
                    "gpu_arch": acf.gpu_arch,
                    "cuda_version": acf.cuda_version,
                    "acf_bytes": len(payload),
                    "content_sha256": content_sha256(payload),
                }
            )
        entries.append(
            {
                "fingerprint": fingerprint,
                "escaped_fingerprint": c_escape(fingerprint),
                "files": rows,
            }
        )
    problems = db_problems(message)

    summary = {
        "path": str(db_path),
        "format_version": int(message.format_version),
        "fingerprints": len(entries),
        "control_files": sum(len(e["files"]) for e in entries),
        "entries": entries,
        "problems": problems,
    }

    if as_json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(f"compileiq_db: {db_path}")
        print(f"format_version: {summary['format_version']}")
        print(f"fingerprints: {summary['fingerprints']}")
        print(f"control_files: {summary['control_files']}")
        if not entries:
            print("(empty)")
        for entry in entries:
            print(f"  fingerprint={entry['escaped_fingerprint']}")
            for row in entry["files"]:
                print(
                    f"    gpu_arch={row['gpu_arch']} cuda_version={row['cuda_version']} "
                    f"acf_bytes={row['acf_bytes']} content_sha256={row['content_sha256']}"
                )
        for problem in problems:
            print(f"problem: {problem}")
    # Entries XLA would reject or never select make the file unfit to ship.
    return 1 if problems else 0
