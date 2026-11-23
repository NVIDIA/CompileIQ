"""Decide which CUtensorMap layout backs each descriptor parameter.

A descriptor's layout is chosen on the host, so it is absent from PTX. Two
sources can supply it: an explicit layout file, or the `tma_metadata` that XLA
writes into the `// GpuKernelSpec:` header of dumped PTX. The header records
the descriptor XLA builds at run time, including the swizzle mode, so it is
authoritative. An explicit file still wins, so a layout can be overridden for
experiments. Anything left unresolved is reported rather than guessed, because
a wrong box size makes a kernel move the wrong number of bytes into shared
memory.
"""

from __future__ import annotations

from dataclasses import dataclass

from xla_ciq.search.ptx_meta import PtxEntryMeta
from xla_ciq.xla.tensor_map import TensorMapSpec


@dataclass(frozen=True)
class TensorMapPlan:
    specs: dict[int, TensorMapSpec]
    unresolved: tuple[int, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def is_complete(self) -> bool:
        return not self.unresolved

    @property
    def required(self) -> bool:
        return bool(self.specs) or bool(self.unresolved)

    def describe_gap(self, meta: PtxEntryMeta) -> str:
        names = [
            meta.params[i].name if i < len(meta.params) else f"param_{i}"
            for i in self.unresolved
        ]
        detail = "; ".join(self.notes)
        return (
            f"kernel {meta.kernel_name} needs tensor map layouts for "
            f"{', '.join(names)}; supply them with --tensor-maps"
            + (f" ({detail})" if detail else "")
        )


def resolve_tensor_maps(
    *,
    meta: PtxEntryMeta,
    header_specs: dict[int, TensorMapSpec] | None = None,
    overrides: dict[int, TensorMapSpec] | None = None,
    header_errors: dict[int, str] | None = None,
) -> TensorMapPlan:
    """Build the descriptor layouts for a kernel, or say which are missing.

    `header_errors` names header descriptors that could not be converted; they
    count as missing unless an override covers them.
    """
    header_specs = dict(header_specs or {})
    overrides = overrides or {}
    header_errors = header_errors or {}
    indices = meta.tensor_map_indices
    notes: list[str] = []

    # XLA keys tma_metadata by kernel argument index, which is the PTX
    # parameter index. A key on a parameter that is not a by-value descriptor
    # means the header and PTX disagree, so do not launch with either.
    stray = sorted((set(header_specs) | set(header_errors)) - set(indices))
    for index in stray:
        notes.append(
            f"GpuKernelSpec has a TMA descriptor for argument {index}, "
            "which is not a tensor map parameter in the PTX"
        )
    if not indices:
        return TensorMapPlan(specs={}, unresolved=tuple(stray), notes=tuple(notes))

    specs: dict[int, TensorMapSpec] = {}
    unresolved: list[int] = list(stray)
    for index in indices:
        if index in overrides:
            specs[index] = overrides[index]
            continue
        spec = header_specs.get(index)
        if spec is None:
            reason = header_errors.get(index, "has no layout in the GpuKernelSpec header")
            notes.append(f"{meta.params[index].name}: {reason}")
            unresolved.append(index)
            continue
        param = meta.params[index]
        if param.tensor_rank is not None and param.tensor_rank != spec.rank:
            notes.append(
                f"{param.name} is rank {param.tensor_rank} in PTX but rank "
                f"{spec.rank} in the GpuKernelSpec header"
            )
            unresolved.append(index)
            continue
        specs[index] = spec

    return TensorMapPlan(
        specs=specs, unresolved=tuple(unresolved), notes=tuple(dict.fromkeys(notes))
    )
