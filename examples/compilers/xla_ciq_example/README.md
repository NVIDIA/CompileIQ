# XLA-CIQ Experimental Reference Example

This directory contains experimental reference code for producing a
`CompileIqDb`, the file XLA reads through `--xla_gpu_compileiq_db_path` to
apply PTXAS Advanced Control Files (ACFs) to individual kernels. It uses
CompileIQ to search ACFs for kernels taken from an XLA dump.

It illustrates one way an integration might read XLA artifacts, invoke
CompileIQ, and write XLA's database format. It is not a supported XLA
integration, and the XLA side of the format is owned by XLA.

## How it fits with XLA

XLA's CompileIQ support (openxla/xla commit `4eb573d`) loads a `CompileIqDb`
when it compiles PTX with libnvptxcompiler. For each kernel it looks up the
kernel fingerprint and applies the first ACF whose `gpu_arch` and
`cuda_version` match, passing `--apply-controls=<tmpfile>` to the compiler.

Since openxla/xla#53032, XLA also writes a two-line header at the top of each
dumped PTX file whose kernel has a `GpuKernelSpec`:

```text
// Fingerprint: <C-escaped kernel fingerprint>
// GpuKernelSpec: <GpuKernelSpecProto in single-line text format>
```

This example reads that header instead of parsing other dump files. The
fingerprint, unescaped, becomes the database key. The spec supplies the kernel
name, launch dimensions, dynamic shared memory, argument shapes, and TMA
descriptor layouts used for synthetic timing.

## Scope and boundaries

This example includes:

- `python -m xla_ciq.cli bundle populate`, which invokes either a
  deterministic mock or the CompileIQ search adapter and writes a
  `CompileIqDb`;
- `python -m xla_ciq.cli bundle inspect`, which summarizes a `CompileIqDb` and
  reports entries XLA would reject or never select;
- `python -m xla_ciq.cli bundle evaluate`, which selects ACFs the way XLA does
  and can re-measure them; and
- `python -m xla_ciq.cli xla inspect`, which shows the headers in dumped PTX.

The `bundle` command group name is kept from earlier versions of this example;
the file it reads and writes is now XLA's `CompileIqDb`.

`xla_ciq.search.compileiq_runtime` implements the example's search interface
through the parent CompileIQ checkout. CompileIQ supplies search primitives; it
does not define XLA's file format or consumer behavior. See
[`workflow.md`](workflow.md) for the producer flow and failure behavior.

### Changes from the earlier bundle format

Earlier versions wrote an example-specific `XlaCiqTuningBundle` keyed by a
provisional SHA-256 fingerprint, and recovered shapes and launch dimensions
from `thunk_sequence.txt` and HLO text in the dump. Those are removed:

- the database is XLA's `CompileIqDb`, and the old bundle format is no longer
  read;
- keys are XLA's own kernel fingerprints, so `--shapes` is gone (each dumped
  kernel is one entry);
- launch metadata comes from the PTX header, so `--block-size` is gone and
  `--dump-dir` now means "tune every PTX file with a header under this
  directory"; and
- per-entry timing metadata is no longer stored, because `CompileIqDb` has no
  field for it. `populate` prints timing to stderr instead.

## Requirements

- Python 3.11, 3.12, or 3.13
- The parent CompileIQ checkout and its normal runtime dependencies
- Click and protobuf for mock and inspection commands
- CUDA Python, a CUDA Toolkit installation, and a compatible NVIDIA GPU for
  illustrative real timing

To produce a database XLA will apply, you also need:

- an XLA build at or after openxla/xla commit `4eb573d` (it includes the
  PTX header from openxla/xla#53032);
- libnvptxcompiler from CUDA 13.5 or newer. With an older library, XLA
  reports that it does not support ACFs when a database is configured; and
- XLA flags that select libnvptxcompiler rather than nvJitLink.

The deterministic mock path does not require CompileIQ, CUDA, or a GPU.

## Set up the example

```bash
# From examples/compilers/xla_ciq_example
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ../../..
python -m pip install -r requirements-dev.txt
export PYTHONPATH="$PWD/src"
```

For the real timing path, also install `requirements-real.txt`. This source
layout is run in place; there is no wheel or installed `xla-ciq` executable.

## Quick start with the mock adapter

Mock mode is the default. Passing `--mock` below makes that choice explicit.
The fixtures under `tests/fixtures` are synthetic PTX files with hand-written
headers.

```bash
python -m xla_ciq.cli xla inspect tests/fixtures/xla_dump

python -m xla_ciq.cli bundle populate ./compileiq_db.pb \
  --dump-dir tests/fixtures/xla_dump \
  --arch sm_90a \
  --cuda-version 13.5 \
  --mock

python -m xla_ciq.cli bundle inspect ./compileiq_db.pb --json

python -m xla_ciq.cli bundle evaluate ./compileiq_db.pb \
  --input tests/fixtures/xla_dump/module_0001.fusion_demo.sm_90a.ptx \
  --mock \
  --json
```

A database path ending in `.txt`, `.textproto`, or `.pbtxt` is written as
protobuf text format; any other path is written as binary. XLA reads either.

## Producing a database for XLA

1. Dump PTX from an XLA build at or after `4eb573d`, for example with
   `--xla_dump_to=<dump-dir>`. Check that the `.ptx` files start with
   `// Fingerprint:` (`xla inspect <dump-dir>` lists them).
2. Run `bundle populate` with `--arch` set to the ptxas target name XLA uses
   for the GPU (for example `sm_90a` on H100) and `--cuda-version` set to the
   libnvptxcompiler major.minor XLA will load (for example `13.5`).
3. Run XLA with:

```bash
--xla_gpu_enable_libnvjitlink=false
--xla_gpu_enable_libnvptxcompiler=true
--xla_gpu_compileiq_db_path=<path to the database>
```

### The `X.Y.0` rule for `cuda_version`

XLA compares each entry's `cuda_version` with
`SemanticVersion{major, minor, 0}.ToString()` built from libnvptxcompiler's
reported version. The library reports only major and minor, so the comparison
value always ends in `.0`: CUDA 13.5 matches `"13.5.0"`, never `"13.5"` or
`"13.5.1"`. This example accepts `--cuda-version 13.5` or `13.5.0`, always
stores `"13.5.0"`, rejects a non-zero patch, and `bundle inspect` flags any
entry that does not have the `X.Y.0` form.

`gpu_arch` must equal XLA's `GetPtxAsTargetName()` for the device, such as
`sm_90a` or `sm_100a`.

## Illustrative real timing

Real execution must be selected explicitly with `--real`. It requires
CompileIQ, `ptxas`, a compatible NVIDIA GPU, and PTX with an XLA header.

```bash
python -m xla_ciq.cli bundle populate ./compileiq_db.pb \
  --input <dump-dir>/<module>.ptx \
  --arch sm_90a \
  --cuda-version 13.5 \
  --real \
  --task-timeout 30
```

The real path is a synthetic timing probe. It launches with the grid, block,
and shared memory from the header, creates zero-filled, independent buffers
for pointer parameters sized from the largest kernel argument, and does not
compare kernel outputs with expected results. Scalar value parameters and
thread block cluster launches are rejected. Do not treat a generated ACF as
correctness-validated or production-ready. Every CompileIQ candidate uses an
isolated worker so a timeout or CUDA fault cannot contaminate a later
candidate.

The `ptxas` used for timing should be the same CUDA release as the
libnvptxcompiler XLA will load, since an ACF is tuned for one compiler
version.

`--task-timeout` is CompileIQ's per-objective timeout. It is not an overall
search deadline.

Tensor Memory Accelerator (TMA) descriptor layouts come from the header's
`tma_metadata`, which records the descriptors XLA builds. XLA builds TMA
descriptors itself and a `CompileIqDb` carries only ACF bytes, so `bundle
populate` refuses a search whose measured layout differs from the header's.
`--tensor-maps` can supply layouts for parameters the header does not
describe; to time a different layout for a header descriptor, use it with
`bundle evaluate`, which does not write the database. Tile sweeping
(`--sweep-tensor-map-tiles`) is retained as an experiment under the same rule:
a winner whose box or swizzle differs from the seed is rejected before the
database is written.

Review all command options with:

```bash
python -m xla_ciq.cli --help
python -m xla_ciq.cli bundle populate --help
python -m xla_ciq.cli bundle inspect --help
python -m xla_ciq.cli bundle evaluate --help
python -m xla_ciq.cli xla inspect --help
```

## Schemas

`schemas/compileiq_db.proto` is vendored verbatim from openxla/xla
(`xla/stream_executor/cuda/compileiq_db.proto` at commit
`4eb573dcd4857ee03095c34154a3727ef88b51fe`):

```proto
message AdvancedControlFile {
  bytes content = 1;
  string gpu_arch = 2;
  string cuda_version = 3;
}
message AdvancedControlFiles { repeated AdvancedControlFile files = 1; }
message CompileIqDb {
  int32 format_version = 1;
  map<string, AdvancedControlFiles> control_files = 3;
}
```

`schemas/gpu_kernel_spec_subset.proto` declares the subset of XLA's
`GpuKernelSpecProto` that this example reads from the PTX header, with field
names and numbers copied from the same commit. Undeclared fields are skipped
when the header is parsed.

The checked-in Python bindings are generated with `grpcio-tools==1.83.1`:

```bash
./scripts/generate_proto.sh
```

## Validation

```bash
PYTHONPATH=src python -m ruff check src tests
PYTHONPATH=src python -m pytest -q
./scripts/generate_proto.sh
git diff --exit-code
```

The parent repository CI runs the mock tests and checks that the protobuf
bindings are reproducible. These checks are unit tests over synthetic PTX
fixtures. They do not exercise a real XLA build, CUDA 13.5, a GPU, real
CompileIQ search, or XLA applying the database.

## License

This example is covered by the repository's root `LICENSE`. The vendored
protobuf definitions under `schemas/` come from openxla/xla, which is licensed
under the Apache License 2.0. Dependencies retain their respective licenses.
