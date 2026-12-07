"""Turn a PTX file and its XLA header into a synthetic launch description."""

from __future__ import annotations

from dataclasses import dataclass

from xla_ciq.search.ptx_meta import (
    PtxEntryMeta,
    check_block_matches_reqntid,
    inspect_ptx_entry,
    validate_synthetic_launch_params,
)
from xla_ciq.search.tensor_map_plan import TensorMapPlan, resolve_tensor_maps
from xla_ciq.search.types import UnlaunchableShapeError
from xla_ciq.xla.ptx_header import LaunchConfig, PtxKernelHeader
from xla_ciq.xla.tensor_map import TensorMapError, TensorMapSpec


@dataclass(frozen=True)
class PreparedLaunch:
    meta: PtxEntryMeta
    launch: LaunchConfig
    footprint_nbytes: int
    plan: TensorMapPlan

    @property
    def footprint_token(self) -> str:
        """Byte-sized shape token for launch helpers that still take a shape.

        The launch code sizes buffers from an explicit byte count and takes
        grid and block from the header, so this token only carries the size.
        """
        return f"u8[{max(1, self.footprint_nbytes)}]"


def prepare_launch(
    *,
    header: PtxKernelHeader,
    ptx_text: str,
    tensor_map_overrides: dict[int, TensorMapSpec] | None = None,
    min_arg_bytes: int = 0,
) -> PreparedLaunch:
    """Combine PTX parameter layout with the header's launch metadata.

    Raises ValueError for inputs this example cannot launch at all, and
    UnlaunchableShapeError for kernels it should skip, such as cluster
    launches, which the synthetic launcher does not implement.
    """
    if header.uses_cluster_launch:
        raise UnlaunchableShapeError(
            f"{header.kernel_name} needs a thread block cluster launch "
            f"{header.cluster_dims}, which this example's launcher does not support"
        )
    meta = inspect_ptx_entry(ptx_text, header.kernel_name)
    if meta.param_count < 1:
        raise ValueError(
            f"kernel {header.kernel_name!r} has no .param entries; cannot build a CUDA launch"
        )
    validate_synthetic_launch_params(meta)
    launch = header.launch
    try:
        check_block_matches_reqntid(meta, launch.block)
    except ValueError as exc:
        # The header's block cannot launch this PTX; skip the kernel rather
        # than abort a multi-kernel run.
        raise UnlaunchableShapeError(str(exc)) from exc

    header_specs: dict[int, TensorMapSpec] = {}
    header_errors: dict[int, str] = {}
    for index, result in header.tensor_map_results().items():
        if isinstance(result, TensorMapError):
            header_errors[index] = str(result)
        else:
            header_specs[index] = result
    plan = resolve_tensor_maps(
        meta=meta,
        header_specs=header_specs,
        header_errors=header_errors,
        overrides=tensor_map_overrides,
    )
    return PreparedLaunch(
        meta=meta,
        launch=launch,
        footprint_nbytes=max(header.footprint_nbytes, int(min_arg_bytes)),
        plan=plan,
    )
