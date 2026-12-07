# XLA-CIQ Experimental Reference Example

This directory contains experimental reference code for producing a
`CompileIqDb`, the file XLA reads through `--xla_gpu_compileiq_db_path` to
apply PTXAS Advanced Control Files (ACFs) to individual kernels. It uses
CompileIQ to search ACFs for kernels taken from an XLA dump.

It illustrates one way an integration might read XLA artifacts, invoke
CompileIQ, and write XLA's database format. It is not a supported XLA
integration, and the XLA side of the format is owned by XLA. It has been
unit-tested against synthetic PTX fixtures only; it has not been run end to
end against an XLA build with CUDA 13.5 on a GPU, and it carries no
compatibility promise or roadmap commitment.

## How it fits with XLA

XLA's CompileIQ support (openxla/xla commit `4eb573d`, with major.minor
version matching from commit `af18050`) loads a `CompileIqDb`
when it compiles PTX with libnvptxcompiler. XLA reads the database as text or
binary protobuf and requires `format_version == 0`. For each kernel it looks
up the kernel fingerprint and applies the first ACF whose `gpu_arch` equals
`GetPtxAsTargetName()` (for example `sm_90a`) and whose `cuda_version`
equals the linked libnvptxcompiler's major.minor (for example `13.5`), passing `--apply-controls=<tmpfile>` to
the compiler. Kernels without a matching entry compile without an ACF.

Since openxla/xla#53032, XLA also writes a two-line header at the top of each
dumped PTX file whose kernel has a `GpuKernelSpec`:

```text
// Fingerprint: <absl::CEscape(kernel_fingerprint)>
// GpuKernelSpec: <GpuKernelSpecProto in single-line text format>
<ptx>
```

This example reads that header instead of parsing other dump files. The
fingerprint, unescaped, becomes the database key. The spec supplies the kernel
name, launch dimensions, dynamic shared memory, argument shapes, and TMA
descriptor layouts used for synthetic timing.

| Concern | Owner |
| --- | --- |
| Search algorithms and compiler search-space primitives | Parent CompileIQ package |
| Kernel fingerprint and the PTX header format | XLA (openxla/xla#53032) |
| `CompileIqDb` schema, lookup, and applying an ACF | XLA (openxla/xla commits `4eb573d` and `af18050`) |
| Reading the header, synthetic timing, writing the database | This example |
| Correctness of tuned kernels | Not checked by this example |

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
does not define XLA's file format or consumer behavior.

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

- Python 3.11, 3.12, 3.13, or 3.14
- The parent CompileIQ checkout and its normal runtime dependencies
- Click and protobuf for mock and inspection commands
- For illustrative real timing: CUDA Python, a compatible NVIDIA GPU, and a
  CUDA Toolkit whose `ptxas` is on `PATH`. That `ptxas` should be the same
  CUDA major.minor release as the libnvptxcompiler XLA was built with, since
  an ACF is tuned for one compiler version.

To produce a database XLA will apply, you also need:

- an XLA build at or after openxla/xla commit `af18050`, which matches
  `cuda_version` on major.minor (it also includes the PTX header from
  openxla/xla#53032 and the database support from `4eb573d`);
- that XLA build compiled with libnvptxcompiler support, which open-source
  builds leave off by default. Enable it with the Bazel option
  `--//xla/stream_executor/cuda:enable_libnvptxcompiler_support=true`
  (when XLA is built inside another project, such as JAX, set the same
  option on XLA's repository). Without it, XLA rejects
  `--xla_gpu_enable_libnvptxcompiler=true` when it parses `XLA_FLAGS`, so even
  the dump in step 1 fails;
- CUDA 13.5 or newer for that build. libnvptxcompiler is linked into XLA when
  it is built, so its version is the build's CUDA version; for a hermetic
  CUDA build, set `--repo_env=HERMETIC_CUDA_VERSION` to a 13.5 release (XLA's
  default at `af18050` is 13.4.1). CUDA 13.3 added `--apply-controls` to the
  `ptxas` and `nvcc` binaries, but the libnvptxcompiler library that XLA
  calls accepts it only from 13.5. With an older library, every kernel compile
  fails with "Current libnvptxcompiler does not support ACF." while a database
  is configured; and
- XLA flags that select libnvptxcompiler rather than nvJitLink (see
  [step 3](#3-run-xla-with-the-database)).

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
It exercises header parsing and database writing without CompileIQ or a GPU.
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

The format follows the database path's suffix. The examples use `.pb`, which
is written as binary protobuf; a path ending in `.txt`, `.textproto`, or
`.pbtxt` is written as protobuf text format instead, which is easier to read
and diff. Any other suffix is written as binary. XLA reads either format.

## Producing a database for XLA

### 1. Dump PTX and inspect the headers

Run your program with an XLA build at or after `af18050` and these flags.
XLA writes PTX files to the dump directory only when
`--xla_dump_emitter_re` is set, and the libnvptxcompiler flags match the
ones used in [step 3](#3-run-xla-with-the-database), so the dumped kernels
are compiled the same way as when XLA applies the database. If XLA stops at
startup because it cannot set `xla_gpu_enable_libnvptxcompiler`, the build
lacks libnvptxcompiler support (see [Requirements](#requirements)):

```bash
export XLA_FLAGS="--xla_dump_to=<dump-dir> --xla_dump_emitter_re=ptx \
  --xla_gpu_enable_libnvjitlink=false --xla_gpu_enable_libnvptxcompiler=true"
```

Then check what the example will read:

```bash
python -m xla_ciq.cli xla inspect <dump-dir>
python -m xla_ciq.cli xla inspect <dump-dir>/<module>.ptx --json
```

Inspection lists each kernel's fingerprint (shown C-escaped, as in the PTX
comment), launch dimensions, shared memory, argument shapes, and TMA
layouts, plus files without a header. A `// Fingerprint:` line that is not
followed by a `// GpuKernelSpec:` line is reported as an error.

Not every kernel in a program can be tuned:

- only kernels XLA compiles from PTX have a PTX file. Operations XLA hands
  to a library, such as a GEMM run by cuBLAS or a convolution run by cuDNN,
  produce no PTX and cannot be tuned here;
- XLA writes the header only for kernels that have a `GpuKernelSpec`; and
- the real timing path rejects kernels with scalar value parameters and
  kernels launched with thread block clusters (see
  [Illustrative real timing](#illustrative-real-timing)).

### 2. Populate the database

Run `bundle populate` with `--arch` set to the ptxas target name XLA uses for
the GPU (for example `sm_90a` on H100) and `--cuda-version` set to the
libnvptxcompiler major.minor XLA was built with (for example `13.5`; versions
below 13.5 are refused, since XLA applies no ACFs with them). Both
`populate` and `evaluate` default to `--arch sm_90a` and
`--cuda-version 13.5`, so set them explicitly for any other GPU or CUDA
release. Real timing requires an explicit `--real` flag (see
[Illustrative real timing](#illustrative-real-timing)):

```bash
python -m xla_ciq.cli bundle populate ./compileiq_db.pb \
  --input <dump-dir>/<module>.ptx \
  --arch sm_90a \
  --cuda-version 13.5 \
  --generations 5 \
  --pool-size 32 \
  --task-timeout 30 \
  --num-workers 1 \
  --real
```

Kernels can be chosen with `--input <file.ptx>` (repeatable), `--dump-dir`
(every PTX file with a header), and `--kernel-name` (repeatable filter by the
spec's kernel name).

For each kernel, the example:

1. unescapes the fingerprint; the unescaped string is the database key;
2. launches with the header's grid, block, and shared memory, after checking
   the block against any PTX `.reqntid` (a kernel whose block contradicts it
   is skipped);
3. sizes zero-filled pointer buffers from the largest argument in the header
   (raised by `--min-arg-bytes`), with extra headroom found by an
   out-of-process probe;
4. builds TMA descriptors from the header's `tma_metadata`, the same ones XLA
   builds (see [TMA descriptor layouts](#tma-descriptor-layouts));
5. searches PTXAS controls through CompileIQ with the search space for
   `--cuda-version`'s major.minor, and re-measures the winner; and
6. stores the ACF under the fingerprint with `gpu_arch` from `--arch` and
   `cuda_version` written as `X.Y`.

An existing entry for the same fingerprint, `gpu_arch`, and `cuda_version` is
preserved by default; `--replace` replaces it. Entries for other
architectures or CUDA versions under the same fingerprint are kept. A
re-measured winner that is not faster than the baseline is not stored (and
an existing entry for that combination is removed) unless
`--keep-slower-acf` is set. Two PTX files with the same fingerprint are
searched once.

### 3. Run XLA with the database

XLA applies ACFs only when it compiles PTX with libnvptxcompiler, so the
database flag needs the same two compiler flags as the dump in step 1:

```bash
export XLA_FLAGS="--xla_gpu_enable_libnvjitlink=false \
  --xla_gpu_enable_libnvptxcompiler=true \
  --xla_gpu_compileiq_db_path=<path to the database>"
```

To check which kernels will get an ACF, and to re-measure them, see
[Check selection and re-measure](#check-selection-and-re-measure).

### Matching rules: the `X.Y` rule and `gpu_arch`

XLA compares each entry's `cuda_version` with `"<major>.<minor>"` built from
libnvptxcompiler's reported version: CUDA 13.5 matches `"13.5"`, never
`"13.5.0"` or `"13.5.1"`. The library reports only major and minor, and the
compiler accepts an ACF tuned with any patch release of the same
major.minor, so the patch is not recorded. A patch release can change code
generation, though, so re-measure after a patch upgrade (see
[Check selection and re-measure](#check-selection-and-re-measure)).

This example accepts `--cuda-version 13.5` or `13.5.x`, always stores
`"13.5"`, and `bundle inspect` flags any entry that does not have the `X.Y`
form. XLA builds before commit `af18050` compared against `"13.5.0"` instead,
so a database written by this example needs an XLA build that includes it.

`gpu_arch` must equal XLA's `GetPtxAsTargetName()` for the device, such as
`sm_90a` or `sm_100a`.

## Illustrative real timing

Real execution must be selected explicitly with `--real`. It requires
CompileIQ, `ptxas`, a compatible NVIDIA GPU, and PTX with an XLA header.

The real path is a synthetic timing probe. It launches with the grid, block,
and shared memory from the header, creates zero-filled, independent buffers
for pointer parameters sized from the largest kernel argument, and does not
compare kernel outputs with expected results. Scalar value parameters and
thread block cluster launches are rejected. Do not treat a generated ACF as
correctness-validated or production-ready. Every CompileIQ candidate uses an
isolated worker so a timeout or CUDA fault cannot contaminate a later
candidate.

The `ptxas` used for timing should be the same CUDA release as the
libnvptxcompiler XLA was built with, since an ACF is tuned for one compiler
version.

`--task-timeout` is CompileIQ's per-objective timeout. It is not an overall
search deadline.

## TMA descriptor layouts

The header's `tma_metadata` records the Tensor Memory Accelerator (TMA)
descriptors XLA builds at run time (element size, global dimensions and
strides, box, element strides, swizzle), so TMA kernels usually need nothing
extra. A `CompileIqDb` carries only ACF bytes, and XLA builds the descriptors
itself, so `bundle populate` always times a kernel with the header's
descriptors: an ACF timed with any other descriptor would be applied by XLA to
a launch it was never timed with.

`--tensor-maps <file.json>` supplies a layout per kernel and parameter index.
In `bundle populate` it fills in parameters the header does not describe. An
entry for a parameter the header does describe may only repeat the header's
layout, and the header's descriptor is launched either way. Any dtype with the
header's element size counts as a repeat, since XLA encodes the descriptor's
data type from the element size alone (`UINT8` to `UINT64`). An entry that
changes the dimensions, box, element strides, swizzle, or element size stops
populate with an error. To time a different layout, pass `--tensor-maps` to
`bundle evaluate`, which never writes the database. Header descriptors with
interleaving or non-dense strides are not supported by the synthetic launcher,
so populate skips those kernels.

Tile sweeping (`--sweep-tensor-map-tiles`) is retained as an experiment. It
searches legal box and swizzle settings jointly with PTXAS controls for
hand-written layouts only; header layouts are never swept, and a kernel whose
layouts all come from the header is searched over PTXAS controls alone. A
winner whose box or swizzle differs from the seed is rejected before the
database is written. A seed-equivalent winner is stored.

## Inspect the database

```bash
python -m xla_ciq.cli bundle inspect ./compileiq_db.pb
python -m xla_ciq.cli bundle inspect ./compileiq_db.pb --json
```

Inspection lists each fingerprint and its `(gpu_arch, cuda_version)` entries
with content sizes and SHA-256 digests. It exits non-zero and lists problems
when an entry is one XLA would never select: a `cuda_version` not in `X.Y`
form or below 13.5, an unrecognized `gpu_arch`, empty content, or a duplicate
`(gpu_arch, cuda_version)` that the first entry shadows.

## Check selection and re-measure

```bash
python -m xla_ciq.cli bundle evaluate ./compileiq_db.pb \
  --input tests/fixtures/xla_dump/module_0001.fusion_demo.sm_90a.ptx \
  --mock \
  --json
```

Evaluation reads the fingerprint from each input's header and selects an ACF
with XLA's rule for `--arch` and `--cuda-version`. A kernel with no matching
entry is reported as failed, since XLA would compile it without an ACF. With
`--real`, it compares synthetic launch timing with and without the ACF, using
the same GPU requirements as `populate --real`:

```bash
python -m xla_ciq.cli bundle evaluate ./compileiq_db.pb \
  --input <dump-dir>/<module>.ptx \
  --arch sm_90a \
  --cuda-version 13.5 \
  --rounds 5 \
  --timing-trials 10 \
  --real
```

It does not validate kernel outputs.

## Failure and write behavior

- A missing or malformed header, invalid `--arch`, or a `--cuda-version`
  XLA would never match fails before search.
- PTX files without a header are skipped when found through `--dump-dir`,
  and rejected when passed with `--input`.
- A database with `format_version` other than 0 is rejected.
- A scalar parameter or a cluster launch is rejected or skipped before a
  real launch.
- A kernel that cannot be launched safely is left out of the database.
- A search error stops the invocation without writing the database.
- Database writes use a temporary file followed by replacement, and refuse
  to write entries XLA could not select.
- Real GPU, output correctness, and XLA applying the database are outside CI.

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
