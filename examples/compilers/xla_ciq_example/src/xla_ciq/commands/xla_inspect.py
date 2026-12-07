"""Implement `xla-ciq xla inspect`: list XLA kernel headers in dumped PTX."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from xla_ciq.xla.ptx_header import PtxHeaderError, read_ptx_header


def run_xla_inspect(
    *,
    path: Path,
    kernel_name: str | None = None,
    as_json: bool = False,
) -> int:
    if path.is_dir():
        ptx_files = sorted(p for p in path.rglob("*.ptx") if p.is_file())
    elif path.is_file():
        ptx_files = [path]
    else:
        print(f"error: not a PTX file or directory: {path}", file=sys.stderr)
        return 2

    kernels: list[dict] = []
    without_header: list[str] = []
    errors: list[dict] = []
    for ptx in ptx_files:
        try:
            header = read_ptx_header(ptx)
        except PtxHeaderError as exc:
            errors.append({"source": str(ptx), "error": str(exc)})
            continue
        if header is None:
            without_header.append(str(ptx))
            continue
        if kernel_name is not None and header.kernel_name != kernel_name:
            continue
        kernels.append(header.as_dict())

    if kernel_name is not None and not kernels:
        # A malformed or unreadable candidate may be the kernel asked for.
        for error in errors:
            print(f"error: {error['source']}: {error['error']}", file=sys.stderr)
        print(f"error: no PTX header for kernel {kernel_name!r} under {path}", file=sys.stderr)
        return 2

    if as_json:
        print(
            json.dumps(
                {
                    "path": str(path),
                    "kernels": kernels,
                    "without_header": without_header,
                    "errors": errors,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 1 if errors else 0

    if not kernels:
        print(f"no PTX files with a GpuKernelSpec header under {path}")
    for kernel in kernels:
        print(f"kernel: {kernel['kernel_name']}")
        print(f"  ptx: {kernel['source']}")
        print(f"  fingerprint: {kernel['escaped_fingerprint']}")
        print(
            f"  launch: grid={tuple(kernel['grid'])} block={tuple(kernel['block'])} "
            f"shared_memory_bytes={kernel['shared_memory_bytes']}"
        )
        if kernel["cluster_dims"]:
            print(f"  cluster_dims: {tuple(kernel['cluster_dims'])}")
        for arg in kernel["arguments"]:
            written = " written" if arg["written"] else ""
            print(f"  arg[{arg['index']}]: {arg['shape']} nbytes={arg['nbytes']}{written}")
        for index, spec in kernel["tensor_maps"].items():
            print(f"  tensor_map[{index}]: {spec}")
        print()
    for ptx in without_header:
        print(f"no header: {ptx}")
    for err in errors:
        print(f"error: {err['source']}: {err['error']}", file=sys.stderr)
    return 1 if errors else 0
