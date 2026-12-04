"""Command-line entry point for the XLA-CIQ experiment."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from xla_ciq import __version__
from xla_ciq.commands.bundle_evaluate import run_bundle_evaluate
from xla_ciq.commands.bundle_inspect import run_bundle_inspect
from xla_ciq.commands.populate import run_populate
from xla_ciq.commands.xla_inspect import run_xla_inspect


_CUDA_VERSION_HELP = (
    "CUDA major.minor of the libnvptxcompiler XLA will use (13.5 or newer). "
    "Stored as X.Y, which is the only form XLA matches; a patch is dropped"
)
_ARCH_HELP = "ptxas target name XLA reports for the GPU, e.g. sm_90a or sm_100a"


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="xla-ciq")
def cli() -> None:
    """Experimental producer for XLA's CompileIqDb (CompileIQ reference example)."""


@cli.group("bundle")
def bundle_group() -> None:
    """Create, inspect, and re-measure an XLA CompileIqDb."""


@bundle_group.command("populate")
@click.argument("db_path", metavar="DB", type=click.Path(path_type=Path))
@click.option(
    "--input",
    "inputs",
    multiple=True,
    type=click.Path(path_type=Path),
    help=(
        "Dumped PTX file with XLA's '// Fingerprint:' and '// GpuKernelSpec:' "
        "header. Repeat for several kernels"
    ),
)
@click.option(
    "--dump-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="XLA dump directory; every *.ptx with a header is tuned",
)
@click.option(
    "--kernel-name",
    "kernel_names",
    multiple=True,
    help="Only tune these kernels (GpuKernelSpec name). Repeatable",
)
@click.option("--arch", default="sm_90a", show_default=True, help=_ARCH_HELP)
@click.option("--cuda-version", default="13.5", show_default=True, help=_CUDA_VERSION_HELP)
@click.option(
    "--replace",
    is_flag=True,
    help="Replace an existing ACF for the same fingerprint, arch, and CUDA version",
)
@click.option(
    "--keep-slower-acf",
    is_flag=True,
    help=(
        "Store ACF even when re-measured tuned timing is not faster than baseline; "
        "default is to leave the kernel without an entry"
    ),
)
@click.option(
    "--mock/--real",
    default=True,
    show_default=True,
    help="Use deterministic mock mode or explicitly opt into synthetic GPU timing",
)
@click.option("--generations", default=5, show_default=True, type=int, help="Search generations")
@click.option(
    "--pool-size",
    default=32,
    show_default=True,
    type=int,
    help="Candidates evaluated per generation",
)
@click.option(
    "--normalize",
    is_flag=True,
    help="Normalize scores inside CompileIQ (multi-GPU / multi-machine)",
)
@click.option(
    "--init-random-threshold",
    default=0.9,
    show_default=True,
    type=float,
    help="Fraction of seed-high/seed-low sampling at search init",
)
@click.option(
    "--timing-trials",
    default=10,
    show_default=True,
    type=int,
    help="Timed CUDA launches per candidate (after warmup)",
)
@click.option(
    "--task-timeout",
    default=30.0,
    show_default=True,
    type=float,
    help=(
        "CompileIQ per-objective timeout in seconds; this is not an overall "
        "search deadline"
    ),
)
@click.option(
    "--num-workers",
    default=1,
    show_default=True,
    type=int,
    help="CompileIQ worker processes (1 recommended for stable single-GPU timing)",
)
@click.option(
    "--search-space-tag",
    default="search-spaces-2026.08.14",
    show_default=True,
    help=(
        "CompileIQ search-space release tag "
        "(pinning avoids resolver variability and rate limits)"
    ),
)
@click.option(
    "--min-arg-bytes",
    default=0,
    show_default=True,
    type=int,
    help=(
        "Floor for each launch buffer in bytes. The largest argument size in "
        "the GpuKernelSpec header is used when it is larger"
    ),
)
@click.option(
    "--tensor-maps",
    "tensor_map_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=(
        "JSON of TMA descriptor layouts, keyed by kernel then parameter index, "
        "for parameters the GpuKernelSpec header does not describe. A layout "
        "that differs from the header's is refused, because XLA builds the "
        "header's descriptor"
    ),
)
@click.option(
    "--sweep-tensor-map-tiles/--no-sweep-tensor-map-tiles",
    default=False,
    show_default=True,
    help=(
        "Jointly search legal CUtensorMap box/swizzle values with the PTXAS ACF "
        "space (CompileIQ multi-config). A winner must match the seed layout, "
        "because XLA builds descriptors itself"
    ),
)
@click.pass_context
def populate_command(
    ctx: click.Context,
    db_path: Path,
    inputs: tuple[Path, ...],
    dump_dir: Path | None,
    kernel_names: tuple[str, ...],
    arch: str,
    cuda_version: str,
    replace: bool,
    keep_slower_acf: bool,
    mock: bool,
    generations: int,
    pool_size: int,
    normalize: bool,
    init_random_threshold: float,
    timing_trials: int,
    task_timeout: float,
    num_workers: int,
    search_space_tag: str,
    min_arg_bytes: int,
    tensor_map_path: Path | None,
    sweep_tensor_map_tiles: bool,
) -> None:
    """Search ACFs for dumped XLA kernels and write them to a CompileIqDb.

    DB is written as binary protobuf, or as text format when it ends in
    .txt, .textproto, or .pbtxt. XLA reads either through
    --xla_gpu_compileiq_db_path.
    """
    code = run_populate(
        db_path=db_path,
        inputs=inputs,
        dump_dir=dump_dir,
        kernel_names=kernel_names,
        arch=arch,
        cuda_version=cuda_version,
        replace=replace,
        keep_slower_acf=keep_slower_acf,
        mock=mock,
        generations=generations,
        pool_size=pool_size,
        normalize=normalize,
        init_with_true_random_threshold=init_random_threshold,
        timing_trials=timing_trials,
        task_timeout=task_timeout,
        num_workers=num_workers,
        search_space_tag=search_space_tag,
        min_arg_bytes=min_arg_bytes,
        tensor_map_path=tensor_map_path,
        sweep_tensor_map_tiles=sweep_tensor_map_tiles,
    )
    ctx.exit(code)


@bundle_group.command("inspect")
@click.argument("db_path", metavar="DB", type=click.Path(path_type=Path))
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Emit machine-readable JSON",
)
@click.pass_context
def bundle_inspect_command(
    ctx: click.Context,
    db_path: Path,
    as_json: bool,
) -> None:
    """Summarize a CompileIqDb and report entries XLA could not use."""
    code = run_bundle_inspect(db_path=db_path, as_json=as_json)
    ctx.exit(code)


@bundle_group.command("evaluate")
@click.argument("db_path", metavar="DB", type=click.Path(path_type=Path))
@click.option(
    "--input",
    "inputs",
    multiple=True,
    required=True,
    type=click.Path(path_type=Path),
    help="Dumped PTX with an XLA header; its fingerprint selects the ACF. Repeatable",
)
@click.option("--arch", default="sm_90a", show_default=True, help=_ARCH_HELP)
@click.option("--cuda-version", default="13.5", show_default=True, help=_CUDA_VERSION_HELP)
@click.option(
    "--timing-trials",
    default=10,
    show_default=True,
    type=int,
    help="Timed CUDA launches per measurement round (after warmup)",
)
@click.option(
    "--rounds",
    default=5,
    show_default=True,
    type=int,
    help="Independent measurement rounds (median/stdev across rounds)",
)
@click.option(
    "--mock/--real",
    default=True,
    show_default=True,
    help="Check selection in mock mode or explicitly opt into synthetic GPU timing",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Emit machine-readable JSON",
)
@click.option(
    "--min-arg-bytes",
    default=0,
    show_default=True,
    type=int,
    help="Floor for each launch buffer in bytes",
)
@click.option(
    "--tensor-maps",
    "tensor_map_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="JSON of TMA descriptor layouts that override the GpuKernelSpec header",
)
@click.pass_context
def bundle_evaluate_command(
    ctx: click.Context,
    db_path: Path,
    inputs: tuple[Path, ...],
    arch: str,
    cuda_version: str,
    timing_trials: int,
    rounds: int,
    mock: bool,
    as_json: bool,
    min_arg_bytes: int,
    tensor_map_path: Path | None,
) -> None:
    """Select ACFs the way XLA does and optionally compare synthetic timing."""
    code = run_bundle_evaluate(
        db_path=db_path,
        inputs=inputs,
        arch=arch,
        cuda_version=cuda_version,
        timing_trials=timing_trials,
        rounds=rounds,
        mock=mock,
        as_json=as_json,
        min_arg_bytes=min_arg_bytes,
        tensor_map_path=tensor_map_path,
    )
    ctx.exit(code)


@cli.group("xla")
def xla_group() -> None:
    """XLA artifact helpers."""


@xla_group.command("inspect")
@click.argument("path", type=click.Path(path_type=Path))
@click.option(
    "--kernel-name",
    default=None,
    help="Restrict output to one kernel (GpuKernelSpec name)",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Emit machine-readable JSON",
)
@click.pass_context
def xla_inspect_command(
    ctx: click.Context,
    path: Path,
    kernel_name: str | None,
    as_json: bool,
) -> None:
    """Show fingerprints and kernel specs from dumped PTX headers.

    PATH is a dumped .ptx file or an XLA dump directory.
    """
    code = run_xla_inspect(
        path=path,
        kernel_name=kernel_name,
        as_json=as_json,
    )
    ctx.exit(code)


def main(argv: list[str] | None = None) -> int:
    """Entry point used by the in-place module command and tests."""
    try:
        result = cli.main(args=argv, prog_name="xla-ciq", standalone_mode=False)
        return int(result or 0)
    except click.exceptions.Exit as exc:
        return int(exc.exit_code)
    except click.ClickException as exc:
        exc.show()
        return int(exc.exit_code)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        return 1


if __name__ == "__main__":
    sys.exit(main())
