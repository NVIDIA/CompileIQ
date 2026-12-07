"""Read and write XLA's `CompileIqDb`.

The schema is vendored from openxla/xla in `schemas/compileiq_db.proto`.
XLA loads the file named by `--xla_gpu_compileiq_db_path` as text or binary
protobuf, requires `format_version == 0`, looks up the kernel fingerprint,
and applies the first `AdvancedControlFile` whose fields match:

- `cuda_version == "<major>.<minor>"` of the loaded libnvptxcompiler, for
  example `"13.5"` (openxla/xla commit af18050). The library reports only
  major and minor, and the compiler accepts an ACF from any patch release of
  the same major.minor, so the patch is not stored.
- `gpu_arch == cc.GetPtxAsTargetName()`, for example `"sm_90a"`.

This module mirrors that lookup and refuses to write entries XLA could never
select.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

from google.protobuf import text_format

from xla_ciq import compileiq_db_pb2

FORMAT_VERSION = 0
TEXT_SUFFIXES = frozenset({".txt", ".textproto", ".pbtxt"})

CompileIqDb = compileiq_db_pb2.CompileIqDb
AdvancedControlFile = compileiq_db_pb2.AdvancedControlFile
AdvancedControlFiles = compileiq_db_pb2.AdvancedControlFiles

# ASCII digits only, matched with fullmatch: XLA compares exact ASCII strings.
_CUDA_VERSION_RE = re.compile(r"([0-9]+)\.([0-9]+)(?:\.([0-9]+))?")
_GPU_ARCH_RE = re.compile(r"sm_[0-9]+[af]?")

# XLA refuses to apply ACFs with a libnvptxcompiler older than this.
MIN_CUDA_VERSION = (13, 5)


class DbError(ValueError):
    """Raised for CompileIqDb I/O or integrity problems."""


def normalize_cuda_version(value: str) -> str:
    """Return the `X.Y` string XLA compares against.

    Accepts `X.Y` or `X.Y.Z`. A patch is dropped: XLA builds the comparison
    value from libnvptxcompiler's major and minor only, and the compiler
    accepts an ACF tuned on any patch release of the same major.minor.
    """
    match = _CUDA_VERSION_RE.fullmatch(str(value).strip())
    if not match:
        raise DbError(f"invalid CUDA version {value!r}; expected X.Y or X.Y.Z")
    major, minor, _patch = match.groups()
    return f"{int(major)}.{int(minor)}"


def _is_canonical_cuda_version(value: str) -> bool:
    """True when a stored value is exactly what XLA builds, e.g. `13.5`.

    XLA compares strings, so `13.5.0`, `013.05` or `13.5 ` never match even
    though they name the same release.
    """
    try:
        return normalize_cuda_version(value) == value
    except DbError:
        return False


def _below_minimum(cuda_version: str) -> bool:
    major, minor = normalize_cuda_version(cuda_version).split(".")
    return (int(major), int(minor)) < MIN_CUDA_VERSION


def require_supported_cuda_version(value: str) -> str:
    """Normalize a target CUDA version and require one XLA can apply ACFs with."""
    version = normalize_cuda_version(value)
    if _below_minimum(version):
        raise DbError(
            f"CUDA version {value!r} is below 13.5; XLA does not apply ACFs with "
            "an older libnvptxcompiler"
        )
    return version


def major_minor(cuda_version: str) -> str:
    """`13.5.0` or `13.5` -> `13.5`, the form CompileIQ search spaces use."""
    return normalize_cuda_version(cuda_version)


def validate_gpu_arch(value: str) -> str:
    """Check an architecture string has the `GetPtxAsTargetName()` form."""
    arch = str(value).strip()
    if not _GPU_ARCH_RE.fullmatch(arch):
        raise DbError(
            f"invalid gpu_arch {value!r}; expected a ptxas target name such as "
            "sm_90a or sm_100a"
        )
    return arch


def content_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def new_db() -> CompileIqDb:
    db = CompileIqDb()
    db.format_version = FORMAT_VERSION
    return db


def is_text_path(path: Path) -> bool:
    return path.suffix.lower() in TEXT_SUFFIXES


def encode_db(db: CompileIqDb, *, text: bool = False) -> bytes:
    problems = db_problems(db)
    if problems:
        raise DbError("refusing to write CompileIqDb: " + "; ".join(problems))
    if text:
        return text_format.MessageToString(db).encode("utf-8")
    return db.SerializeToString(deterministic=True)


def decode_db(data: bytes) -> CompileIqDb:
    """Parse text or binary protobuf, trying text first.

    This follows tsl's ReadTextOrBinaryProto, which XLA uses for the file.
    """
    db = CompileIqDb()
    parsed = False
    try:
        text_format.Parse(data.decode("utf-8"), db)
        parsed = True
    except (UnicodeDecodeError, text_format.ParseError):
        db = CompileIqDb()
    if not parsed:
        try:
            db.ParseFromString(data)
        except Exception as exc:  # protobuf raises DecodeError subclasses
            raise DbError(f"failed to parse CompileIqDb as text or binary: {exc}") from exc
    if db.format_version != FORMAT_VERSION:
        raise DbError(
            f"unsupported CompileIqDb format_version {db.format_version}; "
            f"XLA requires {FORMAT_VERSION}"
        )
    return db


def load_db(path: Path) -> CompileIqDb:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DbError(f"cannot read CompileIqDb {path}: {exc}") from exc
    return decode_db(data)


def save_db(path: Path, db: CompileIqDb, *, text: bool | None = None) -> None:
    """Write atomically; text format when the suffix is .txt/.textproto/.pbtxt.

    Filesystem failures are reported as DbError naming the destination.
    """
    payload = encode_db(db, text=is_text_path(path) if text is None else text)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = _file_mode(path)
        # A unique name per save, so concurrent saves never share a temp file.
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
    except OSError as exc:
        raise DbError(f"cannot write CompileIqDb {path}: {exc}") from exc
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException as exc:
        tmp.unlink(missing_ok=True)
        if isinstance(exc, OSError):
            raise DbError(f"cannot write CompileIqDb {path}: {exc}") from exc
        raise


def _file_mode(path: Path) -> int:
    """Keep an existing file's mode; otherwise use the default for new files.

    mkstemp creates its file as 0600, which would make a new database
    unreadable to other users that a plain write would have allowed.
    """
    try:
        return path.stat().st_mode & 0o777
    except FileNotFoundError:
        umask = os.umask(0)
        os.umask(umask)
        return 0o666 & ~umask


def find_acf(
    db: CompileIqDb, fingerprint: str, *, gpu_arch: str, cuda_version: str
) -> AdvancedControlFile | None:
    """Return the ACF XLA would apply, using XLA's first-match rule."""
    if fingerprint not in db.control_files:
        return None
    version = normalize_cuda_version(cuda_version)
    for acf in db.control_files[fingerprint].files:
        if acf.cuda_version == version and acf.gpu_arch == gpu_arch:
            return acf
    return None


def upsert_acf(
    db: CompileIqDb,
    *,
    fingerprint: str,
    gpu_arch: str,
    cuda_version: str,
    content: bytes,
    replace: bool = False,
) -> str:
    """Add or replace the ACF for one (fingerprint, gpu_arch, cuda_version).

    Returns "added", "replaced", or "preserved".
    """
    if not fingerprint:
        raise DbError("fingerprint must not be empty")
    if not content:
        raise DbError("ACF content must not be empty")
    arch = validate_gpu_arch(gpu_arch)
    version = normalize_cuda_version(cuda_version)
    existing = find_acf(db, fingerprint, gpu_arch=arch, cuda_version=version)
    if existing is not None:
        if not replace:
            return "preserved"
        existing.content = content
        return "replaced"
    acf = db.control_files[fingerprint].files.add()
    acf.content = content
    acf.gpu_arch = arch
    acf.cuda_version = version
    return "added"


def remove_acf(
    db: CompileIqDb, *, fingerprint: str, gpu_arch: str, cuda_version: str
) -> bool:
    """Remove matching ACFs; drop the fingerprint when none remain."""
    if fingerprint not in db.control_files:
        return False
    version = normalize_cuda_version(cuda_version)
    files = db.control_files[fingerprint].files
    removed = False
    for i in reversed(range(len(files))):
        if files[i].gpu_arch == gpu_arch and files[i].cuda_version == version:
            del files[i]
            removed = True
    if not files:
        del db.control_files[fingerprint]
    return removed


def db_problems(db: CompileIqDb) -> list[str]:
    """Reasons XLA would reject the file or never select an entry."""
    problems: list[str] = []
    if db.format_version != FORMAT_VERSION:
        problems.append(
            f"format_version is {db.format_version}; XLA requires {FORMAT_VERSION}"
        )
    for fingerprint, entry in sorted(db.control_files.items()):
        label = f"fingerprint {fingerprint!r}"
        if not fingerprint:
            problems.append("empty fingerprint key")
        if not entry.files:
            problems.append(f"{label} has no control files")
        seen: set[tuple[str, str]] = set()
        for i, acf in enumerate(entry.files):
            where = f"{label} files[{i}]"
            if not acf.content:
                problems.append(f"{where} has empty content")
            if not _is_canonical_cuda_version(acf.cuda_version):
                problems.append(
                    f"{where} cuda_version {acf.cuda_version!r} is not X.Y as "
                    "XLA writes it (for example '13.5'), so XLA never matches it"
                )
            elif _below_minimum(acf.cuda_version):
                problems.append(
                    f"{where} cuda_version {acf.cuda_version!r} is below 13.5; XLA "
                    "does not apply ACFs with an older libnvptxcompiler"
                )
            if not _GPU_ARCH_RE.fullmatch(acf.gpu_arch):
                problems.append(f"{where} gpu_arch {acf.gpu_arch!r} is not a ptxas target name")
            key = (acf.gpu_arch, acf.cuda_version)
            if key in seen:
                problems.append(
                    f"{where} duplicates gpu_arch={acf.gpu_arch} "
                    f"cuda_version={acf.cuda_version}; XLA only uses the first"
                )
            seen.add(key)
    return problems
