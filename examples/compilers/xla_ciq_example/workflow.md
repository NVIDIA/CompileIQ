# XLA-CIQ Experimental Producer Workflow

This document describes an illustrative producer flow for XLA's
`CompileIqDb`. The example calls CompileIQ through an adapter and owns only
the reading, timing, and serialization performed by this source tree.

## Responsibility map

| Concern | Owner |
| --- | --- |
| Search algorithms and compiler search-space primitives | Parent CompileIQ package |
| Kernel fingerprint and the PTX header format | XLA (openxla/xla#53032) |
| `CompileIqDb` schema, lookup, and applying an ACF | XLA (openxla/xla commit `4eb573d`) |
| Reading the header, synthetic timing, writing the database | This example |
| Correctness of tuned kernels | Not checked by this example |

## Prerequisites on the XLA side

- An XLA build at or after commit `4eb573d`, which includes the PTX header.
- libnvptxcompiler from CUDA 13.5 or newer.
- XLA flags at compile time:

```bash
--xla_gpu_enable_libnvjitlink=false
--xla_gpu_enable_libnvptxcompiler=true
--xla_gpu_compileiq_db_path=<path to the database>
```

XLA reads the database as text or binary protobuf, requires
`format_version == 0`, and for each kernel applies the first ACF under its
fingerprint whose `gpu_arch` equals `GetPtxAsTargetName()` (for example
`sm_90a`) and whose `cuda_version` equals `"<major>.<minor>.0"` for the loaded
libnvptxcompiler. Kernels without a matching entry compile without an ACF.

## 1. Dump PTX and inspect the headers

Dump PTX from the XLA program to tune, for example with
`--xla_dump_to=<dump-dir>`. XLA prepends a header to each PTX file whose
kernel has a `GpuKernelSpec`:

```text
// Fingerprint: <absl::CEscape(kernel_fingerprint)>
// GpuKernelSpec: <GpuKernelSpecProto in single-line text format>
<ptx>
```

Inspect what the example will read:

```bash
export PYTHONPATH="$PWD/src"
python -m xla_ciq.cli xla inspect <dump-dir>
python -m xla_ciq.cli xla inspect <dump-dir>/<module>.ptx --json
```

Inspection lists each kernel's fingerprint (shown C-escaped, as in the PTX
comment), launch dimensions, shared memory, argument shapes, and TMA
layouts, plus files without a header. A `// Fingerprint:` line that is not
followed by a `// GpuKernelSpec:` line is reported as an error.

## 2. Populate a database

Mock mode is the default. It exercises header parsing and database writing
without CompileIQ or a GPU:

```bash
python -m xla_ciq.cli bundle populate ./compileiq_db.pb \
  --dump-dir tests/fixtures/xla_dump \
  --mock
```

Kernels can be chosen with `--input <file.ptx>` (repeatable), `--dump-dir`
(every PTX file with a header), and `--kernel-name` (repeatable filter by the
spec's kernel name).

Real timing requires an explicit `--real` flag:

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

For each kernel, the example:

1. unescapes the fingerprint; the unescaped string is the database key;
2. launches with the header's grid, block, and shared memory, after checking
   the block against any PTX `.reqntid`;
3. sizes zero-filled pointer buffers from the largest argument in the header
   (raised by `--min-arg-bytes`), with extra headroom found by an
   out-of-process probe;
4. seeds TMA descriptors from the header's `tma_metadata`, and refuses to
   store a result measured with any other layout for those descriptors;
5. searches PTXAS controls through CompileIQ with the search space for
   `--cuda-version`'s major.minor, and re-measures the winner; and
6. stores the ACF under the fingerprint with `gpu_arch` from `--arch` and
   `cuda_version` written as `X.Y.0`.

The real path does not compare kernel outputs with expected results, and it
rejects scalar value parameters and thread block cluster launches. The
measurements and ACFs are illustrative and are not correctness-validated.

An existing entry for the same fingerprint, `gpu_arch`, and `cuda_version` is
preserved by default; `--replace` replaces it. Entries for other
architectures or CUDA versions under the same fingerprint are kept. A
re-measured winner that is not faster than the baseline is not stored (and
an existing entry for that combination is removed) unless
`--keep-slower-acf` is set. Two PTX files with the same fingerprint are
searched once.

### The `X.Y.0` rule

libnvptxcompiler reports only its major and minor version, and XLA compares
`cuda_version` with `SemanticVersion{major, minor, 0}.ToString()`. An entry
must therefore read `"13.5.0"` for CUDA 13.5; `"13.5"` or `"13.5.1"` never
matches. `--cuda-version` accepts `13.5` or `13.5.0` and rejects a non-zero
patch.

## 3. TMA descriptor layouts

The header records the descriptors XLA builds at run time (element size,
global dimensions and strides, box, element strides, swizzle), so TMA kernels
usually need nothing extra. `--tensor-maps <file.json>` supplies a layout
per kernel and parameter index. In `bundle populate` it may only fill in
parameters the header does not describe, or repeat the header's layout: an
ACF measured with a different descriptor would be applied by XLA to a launch
it was never timed with, so populate stops with an error instead. To time a
different layout, pass `--tensor-maps` to `bundle evaluate`, which never
writes the database. Header descriptors with interleaving or non-dense
strides are not supported by the synthetic launcher, so populate skips those
kernels.

Tile sweeping (`--sweep-tensor-map-tiles`) searches legal box and swizzle
settings jointly with PTXAS controls. XLA builds descriptors itself and the
database holds only ACF bytes, so a winner whose box or swizzle differs from
the seed is rejected before the database is written. A seed-equivalent winner
is stored.

## 4. Inspect the database

```bash
python -m xla_ciq.cli bundle inspect ./compileiq_db.pb
python -m xla_ciq.cli bundle inspect ./compileiq_db.pb --json
```

Inspection lists each fingerprint and its `(gpu_arch, cuda_version)` entries
with content sizes and SHA-256 digests. It exits non-zero and lists problems
when an entry is one XLA would never select: a `cuda_version` not in `X.Y.0`
form, an unrecognized `gpu_arch`, empty content, or a duplicate
`(gpu_arch, cuda_version)` that the first entry shadows.

## 5. Check selection and re-measure

```bash
python -m xla_ciq.cli bundle evaluate ./compileiq_db.pb \
  --input tests/fixtures/xla_dump/module_0001.fusion_demo.sm_90a.ptx \
  --mock \
  --json
```

Evaluation reads the fingerprint from each input's header and selects an ACF
with XLA's rule for `--arch` and `--cuda-version`. A kernel with no matching
entry is reported as failed, since XLA would compile it without an ACF. With
`--real`, it compares synthetic launch timing with and without the ACF. It
does not validate kernel outputs.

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

## Example status

This source is an experimental reference example. It has been unit-tested
against synthetic PTX fixtures only; it has not been run end to end against
an XLA build with CUDA 13.5 on a GPU. It provides no supported XLA
integration, compatibility promise, or roadmap commitment.
