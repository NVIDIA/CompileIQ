#!/usr/bin/env bash
# Regenerate Python bindings for the vendored XLA protos in schemas/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
python -m grpc_tools.protoc \
  -I "$ROOT/schemas" \
  --python_out="$ROOT/src/xla_ciq" \
  "$ROOT/schemas/compileiq_db.proto" \
  "$ROOT/schemas/gpu_kernel_spec_subset.proto"
echo "Wrote $ROOT/src/xla_ciq/compileiq_db_pb2.py"
echo "Wrote $ROOT/src/xla_ciq/gpu_kernel_spec_subset_pb2.py"
