"""Per-part quantities of a segmented mesh: each vertex's part, each part's density, each part's inertia."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from better_robot.exceptions import ArgumentError, ShapeError, UnknownNameError
from better_robot.lie import se3
from better_robot.lie.checks import check_broadcast, check_tensor
from better_robot.spatial import inertia_from_mass_com, inertia_of_mesh

from .topology import PartTopology


def segment_vertices(weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """``(V,)`` long: the joint of each vertex's strongest influence.

    :param weights: ``(V, K)`` nonnegative top-K skin weights.
    :param indices: ``(V, K)`` joint of each weight.
    """
    strongest = weights.argmax(dim=-1, keepdim=True)
    return indices.gather(-1, strongest).squeeze(-1).to(dtype=torch.long)


def part_densities(
    tables: Mapping[str, Mapping[str, float]],
    name: str,
    *,
    categories: Sequence[str | None],
    part_names: Sequence[str],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """``(P,)`` kg/m³: part ``p`` takes table ``name``'s density of its category ``categories[p]``.

    :param tables: table name -> density category -> kg/m³ (``Parts.density_tables``).
    :param name: the table, e.g. ``"Dempster"``.
    :param categories: the category of each part, ``None`` for a part no category covers (``Parts.density_categories``).
    :param part_names: the name of each part, for the messages.
    Raises :class:`~better_robot.exceptions.UnknownNameError` for a table not in ``tables`` or a category the table
    lacks, and :class:`~better_robot.exceptions.ArgumentError` naming the parts without a category.
    """
    if name not in tables:
        raise UnknownNameError("density table", name, valid=sorted(tables))
    uncovered = [part for part, category in zip(part_names, categories, strict=True) if category is None]
    if uncovered:
        raise ArgumentError(
            f"density={name!r}: {len(uncovered)} of {len(part_names)} parts have no density category: {uncovered}. "
            "Pass density=None (no inertias), a uniform float in kg/m^3 or a (P,) tensor, until the family declares "
            "a category for every part."
        )
    table = tables[name]
    for category in categories:
        if category not in table:
            raise UnknownNameError(f"{name} category name", category, valid=list(table))
    return torch.tensor([table[category] for category in categories], dtype=dtype, device=device)


def part_inertias(
    vertices: torch.Tensor,
    part_poses: torch.Tensor,
    *,
    topology: PartTopology,
    density: torch.Tensor,
    check_mesh: bool = False,
) -> torch.Tensor:
    """``(..., P, 10)`` BetterRobot inertias of the closed parts, each in its part frame.

    :param vertices: ``(..., V, 3)`` mesh the parts are cut from.
    :param part_poses: ``(..., P, 7)`` part frames (or ``(..., P, 3)`` positions, frames aligned with the world);
        their positions are also the authored caps, so an authored topology needs one part per cap joint.
    :param topology: the closed parts.
    :param density: ``()`` or ``(P,)`` kg/m³, on the dtype and device of ``vertices``.
    :param check_mesh: also run :func:`~better_robot.spatial.inertia_of_mesh`'s checks on every part, one host sync
        per check, which raise :class:`~better_robot.exceptions.ArgumentError` for a face id outside the mesh, a
        density that is not finite and positive, or a degenerate part. ``HumanModel.from_spec`` checks once; bakes
        integrate unchecked.
    Raises :class:`~better_robot.exceptions.ShapeError` for ``part_poses`` that are neither positions nor poses or whose
    leading axes do not broadcast with those of ``vertices``, and ``DtypeMismatchError`` (or ``DeviceMismatchError``)
    for a ``part_poses`` or ``density`` on another dtype (or device) than ``vertices``.
    All parts are integrated at once with ``inertia_of_mesh``'s signed-tetrahedron sums, each part about the mean of
    its own points.
    """
    check_tensor("vertices", vertices, shape=(3,))
    if part_poses.shape[-1] not in (3, 7):
        raise ShapeError(f"part_poses must have shape (..., P, 3) or (..., P, 7); got {tuple(part_poses.shape)}")
    for name, value in (("part_poses", part_poses), ("density", density)):
        check_tensor(name, value, shape=(), dtype=vertices.dtype, device=vertices.device, owner="vertices")
    batch = check_broadcast(vertices=vertices.shape[:-2], part_poses=part_poses.shape[:-2])
    per_part = density.broadcast_to((topology.num_parts,))
    positions = part_poses[..., :3]
    if check_mesh:
        for part, (part_vertices, faces) in enumerate(topology.meshes(vertices, positions)):
            local = _to_part_frame(part_poses[..., part, None, :], part_vertices)
            inertia_of_mesh(local, faces, density=per_part[part], check_mesh=True)
    mesh_ids, cap_ids, centroid_ids, centroid_slots, centroid_sizes, point_parts, point_counts, faces, face_parts = (
        table.to(device=vertices.device) for table in topology._flat_tables()
    )
    blocks = [vertices.index_select(-2, mesh_ids), positions.index_select(-2, cap_ids)]
    if centroid_sizes.numel():
        sums = vertices.new_zeros((*vertices.shape[:-2], centroid_sizes.shape[0], 3))
        sums = sums.index_add(-2, centroid_slots, vertices.index_select(-2, centroid_ids))
        blocks.append(sums / centroid_sizes[:, None].to(dtype=vertices.dtype))
    points = torch.cat([block.expand(*batch, *block.shape[-2:]) for block in blocks], dim=-2)
    local = _to_part_frame(part_poses.index_select(-2, point_parts), points)

    # inertia_of_mesh's integrals, each face's terms summed into its part.
    origins = local.new_zeros((*batch, topology.num_parts, 3)).index_add(-2, point_parts, local)
    origins = origins / point_counts[:, None].to(dtype=local.dtype)
    centered = local - origins.index_select(-2, point_parts)
    # index_select, not centered[..., faces, :]: the backward of advanced indexing (index_put_ with accumulate) adds in
    # a thread-dependent order on CPU once the faces of all parts make it parallel; index_select's adds in order.
    a, b, c = centered.index_select(-2, faces.flatten()).unflatten(-2, faces.shape).unbind(dim=-2)
    signed_face_volume = (a * torch.cross(b, c, dim=-1)).sum(dim=-1) / 6.0
    face_sum = a + b + c
    outer_sum = face_sum.unsqueeze(-1) * face_sum.unsqueeze(-2)
    outer_sum = outer_sum + a.unsqueeze(-1) * a.unsqueeze(-2)
    outer_sum = outer_sum + b.unsqueeze(-1) * b.unsqueeze(-2)
    outer_sum = outer_sum + c.unsqueeze(-1) * c.unsqueeze(-2)
    signed_volume = local.new_zeros((*batch, topology.num_parts)).index_add(-1, face_parts, signed_face_volume)
    signed_first = origins.new_zeros(origins.shape).index_add(
        -2, face_parts, signed_face_volume.unsqueeze(-1) * face_sum / 4.0
    )
    signed_second = local.new_zeros((*batch, topology.num_parts, 3, 3)).index_add(
        -3, face_parts, signed_face_volume[..., None, None] * outer_sum / 20.0
    )

    # Fold each part's orientation, so either winding gives a physical mass and inertia.
    orientation = torch.where(signed_volume < 0.0, -torch.ones_like(signed_volume), torch.ones_like(signed_volume))
    volume = signed_volume * orientation
    com = signed_first * orientation.unsqueeze(-1) / volume.unsqueeze(-1)
    central_second = signed_second * orientation[..., None, None] - volume[..., None, None] * (
        com.unsqueeze(-1) * com.unsqueeze(-2)
    )
    eye = torch.eye(3, dtype=local.dtype, device=local.device)
    inertia_per_density = central_second.diagonal(dim1=-2, dim2=-1).sum(dim=-1)[..., None, None] * eye - central_second
    return inertia_from_mass_com(
        per_part * volume, com + origins, rotational_inertia=per_part[..., None, None] * inertia_per_density
    )


def _to_part_frame(part_poses: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """``points (..., n, 3)`` in the frames ``part_poses (..., n, 7)``, or relative to positions ``(..., n, 3)``."""
    if part_poses.shape[-1] == 3:
        return points - part_poses
    return se3.act(se3.inverse(part_poses), points)
