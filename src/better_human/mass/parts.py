"""Per-part quantities of a segmented mesh.

The part of each vertex, the density of each part and the inertia of each part.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch
from better_robot.exceptions import ArgumentError, ShapeError, UnknownNameError
from better_robot.lie import se3, so3
from better_robot.lie.checks import check_broadcast, check_tensor
from better_robot.spatial import inertia_from_mass_com, inertia_of_mesh

from .topology import PartTopology


def segment_vertices(weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Assign each vertex to the joint of its strongest skin influence.

    Args:
        weights: (V, K) nonnegative top-K skin weights.
        indices: (V, K) joint of each weight.

    Returns:
        (V,) long joint of each vertex.
    """
    strongest = weights.argmax(dim=-1, keepdim=True)
    joints = indices.gather(-1, strongest).squeeze(-1)
    return joints.to(dtype=torch.long)


def part_densities(
    tables: Mapping[str, Mapping[str, float]],
    name: str,
    *,
    categories: Sequence[str | None],
    part_names: Sequence[str],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Look up the density of each part's category in one density table.

    Part p takes the density of its category `categories[p]` in table `name`.

    Args:
        tables: Table name to density category to kg/m³ (`Parts.density_tables`).
        name: The table, such as "Dempster".
        categories: The category of each part, or None for a part that no category
            covers (`Parts.density_categories`).
        part_names: The name of each part, for the messages.

    Returns:
        (P,) density of each part in kg/m³.

    Raises:
        UnknownNameError: A table not in `tables`, or a category the table lacks.
        ArgumentError: Parts without a category; the message names them.
    """
    if name not in tables:
        raise UnknownNameError("density table", name, valid=sorted(tables))

    uncovered = [
        part
        for part, category in zip(part_names, categories, strict=True)
        if category is None
    ]
    if uncovered:
        raise ArgumentError(
            f"density={name!r}: {len(uncovered)} of {len(part_names)} parts have no "
            f"density category: {uncovered}. "
            "Pass density=None (no inertias), a uniform float in kg/m^3 or a (P,) "
            "tensor, until the family declares a category for every part."
        )

    table = tables[name]
    for category in categories:
        if category not in table:
            raise UnknownNameError(f"{name} category name", category, valid=list(table))

    densities = [table[category] for category in categories]
    return torch.tensor(densities, dtype=dtype, device=device)


def part_inertias(
    vertices: torch.Tensor,
    part_poses: torch.Tensor,
    *,
    topology: PartTopology,
    density: torch.Tensor,
    check_mesh: bool = False,
) -> torch.Tensor:
    """Integrate the inertia of every closed part, each in its part frame.

    All parts are integrated at once with the signed-tetrahedron sums of
    `inertia_of_mesh`, each part in world axes about the mean of its own points. Its
    frame then rotates the part's result, which is the same up to rounding.

    Args:
        vertices: (..., V, 3) mesh the parts are cut from.
        part_poses: (..., P, 7) part frames, or (..., P, 3) positions with frames
            aligned with the world. Their positions are also the authored caps, so
            an authored topology needs one part per cap joint.
        topology: The closed parts.
        density: () or (P,) density in kg/m³, on the dtype and device of
            `vertices`.
        check_mesh: Also run the checks of `better_robot.spatial.inertia_of_mesh`
            on every part, one host sync per check. `HumanModel.from_spec` checks
            once, and bakes integrate unchecked.

    Returns:
        (..., P, 10) BetterRobot inertia of each part.

    Raises:
        ShapeError: `part_poses` that are neither positions nor poses, or whose
            leading axes do not broadcast with those of `vertices`, or a part
            without faces.
        DtypeMismatchError: A `part_poses` or `density` of another dtype than
            `vertices`.
        DeviceMismatchError: A `part_poses` or `density` on another device than
            `vertices`.
        ArgumentError: With `check_mesh`, a face id outside the mesh, a density that
            is not finite and positive, or a degenerate part.
    """
    check_tensor("vertices", vertices, shape=(3,))
    if part_poses.shape[-1] not in (3, 7):
        raise ShapeError(
            "part_poses must have shape (..., P, 3) or (..., P, 7); "
            f"got {tuple(part_poses.shape)}"
        )

    for name, value in (("part_poses", part_poses), ("density", density)):
        check_tensor(
            name,
            value,
            shape=(),
            dtype=vertices.dtype,
            device=vertices.device,
            owner="vertices",
        )
    batch = check_broadcast(
        vertices=vertices.shape[:-2], part_poses=part_poses.shape[:-2]
    )

    empty = [part for part, faces in enumerate(topology.faces) if faces.shape[0] == 0]
    if empty:
        raise ShapeError(
            f"part_inertias: part(s) {empty} have no faces; "
            "a part is a closed mesh of one or more faces"
        )

    per_part = density.broadcast_to((topology.num_parts,))
    positions = part_poses[..., :3]

    # The checks run part by part through inertia_of_mesh, whose results go unused.
    if check_mesh:
        for part, (part_vertices, faces) in enumerate(
            topology.meshes(vertices, positions)
        ):
            local = _to_part_frame(part_poses[..., part, None, :], part_vertices)
            inertia_of_mesh(local, faces, density=per_part[part], check_mesh=True)

    # The index tables of all parts at once, for one integration over every part.
    (
        mesh_ids,
        cap_ids,
        centroid_ids,
        centroid_slots,
        centroid_sizes,
        point_parts,
        point_counts,
        faces,
        face_parts,
    ) = (table.to(device=vertices.device) for table in topology._flat_tables())

    # The points of every part in one tensor: mesh vertices, cap positions, then the
    # centroid of each cap vertex set.
    blocks = [vertices.index_select(-2, mesh_ids), positions.index_select(-2, cap_ids)]
    if centroid_sizes.numel():
        sums = vertices.new_zeros((*vertices.shape[:-2], centroid_sizes.shape[0], 3))
        members = vertices.index_select(-2, centroid_ids)
        sums = sums.scatter_add(
            -2, centroid_slots[:, None].expand(members.shape), members
        )
        blocks.append(sums / centroid_sizes[:, None].to(dtype=vertices.dtype))
    points = torch.cat(
        [block.expand(*batch, *block.shape[-2:]) for block in blocks], dim=-2
    )

    # inertia_of_mesh's integrals in world axes, each part about the mean of its
    # points. The part frames rotate the P results after, not the N points before.
    sum_points, sum_faces = (
        _sum_into_parts(ids, topology.num_parts, points.dtype)
        for ids in (point_parts, face_parts)
    )
    origins = sum_points(points.mT).mT / point_counts[:, None].to(dtype=points.dtype)
    centered = points - origins.index_select(-2, point_parts)

    # The batch runs in chunks of a fixed number of face rows, whatever the batch and
    # the thread count. On CPU, 2**17: small enough for the allocator to keep a
    # chunk's temporaries for the next chunk. In one piece they come fresh from the
    # system on every call, and on one thread their page faults made the faces of 64
    # SMPL-X bodies take 3 times as long. On CUDA, 2**19: in one piece the forward of
    # 1024 SMPL-X bodies peaked at 5.8 GB, and smaller chunks cost more kernel
    # launches than they save.
    flat = centered.reshape(-1, *centered.shape[-2:])
    rows = 2**17 if flat.device.type == "cpu" else 2**19

    # Under torch.compile the batch is one piece, which costs memory: inductor's
    # forward of 1024 SMPL bodies on CUDA peaked at 1344 MiB against 385 MiB in eager
    # chunks (3039 against 1806 MiB with the backward). Chunks there peaked at
    # 553 MiB, but their count is a guard on the batch size: a dynamic batch compiled
    # again at each new count, and the counter row bake_forward_dempster/smpl/B1 rose
    # from 1 to 2 recompiles.
    chunks = (
        (flat,)
        if torch.compiler.is_compiling()
        else flat.split(max(1, rows // faces.shape[0]))
    )

    # The volume, first and second moments of each part, summed over its faces.
    moments = torch.cat(
        [sum_faces(_face_moments(chunk, faces)).transpose(-3, -1) for chunk in chunks]
    )
    moments = moments.reshape(*batch, topology.num_parts, 13)
    signed_volume = moments[..., 0] / 6.0
    signed_first = moments[..., 1:4] / 24.0
    signed_second = moments[..., 4:] / 120.0

    # Fold each part's orientation, so either winding gives a physical mass and
    # inertia.
    orientation = torch.where(
        signed_volume < 0.0,
        -torch.ones_like(signed_volume),
        torch.ones_like(signed_volume),
    )
    volume = signed_volume * orientation
    com = signed_first * orientation.unsqueeze(-1) / volume.unsqueeze(-1)

    # The second moment about the centre of mass, then in the part frame. One
    # expression, so its two terms are freed inside the statement: as named locals
    # they raised the CUDA memory peak of a bake with mass.
    central_second = signed_second.unflatten(-1, (3, 3)) * orientation[
        ..., None, None
    ] - volume[..., None, None] * (com.unsqueeze(-1) * com.unsqueeze(-2))
    if part_poses.shape[-1] == 7:
        rotation = so3.to_matrix(part_poses[..., 3:])
        central_second = rotation.mT @ central_second @ rotation

    # The inertia tensor per unit density is trace(C) I - C for the second moment C.
    eye = torch.eye(3, dtype=points.dtype, device=points.device)
    trace = central_second.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    inertia_per_density = trace[..., None, None] * eye - central_second
    return inertia_from_mass_com(
        per_part * volume,
        _to_part_frame(part_poses, com + origins),
        rotational_inertia=per_part[..., None, None] * inertia_per_density,
    )


def _face_moments(centered: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Compute the volume moments of each face's tetrahedron with the origin.

    For corners a, b, c of a face, s = a + b + c, and v6 is six times the signed
    volume of the tetrahedron (0, a, b, c). Each face gets
    `v6 * [1, s, (s s^T + a a^T + b b^T + c c^T).flatten()]`.

    Args:
        centered: (B, N, 3) points.
        faces: (F, 3) corner ids of each face.

    Returns:
        (B, 13, 1, F) moments of each face.
    """
    # Coordinates before faces, so every elementwise operation runs along the F
    # contiguous faces. A batched 3x4 matmul for the second moments took 3.6 times as
    # long on CUDA (64 MHR bodies) and 1.2 times as long on one CPU thread (64 SMPL
    # bodies in chunks).
    corner_ids = faces.mT.flatten().expand(centered.shape[0], 3, -1)

    # gather, not advanced indexing: the backward of advanced indexing (index_put_
    # with accumulate) adds in a thread-dependent order on CPU once the faces of all
    # parts make it parallel, and gather's (scatter_add) adds in order. Not
    # index_select either, which took 18 times as long along the last axis (one CPU
    # thread, one SMPL body).
    gathered = centered.mT.gather(-1, corner_ids)
    corners = gathered.unflatten(-1, (3, faces.shape[0]))  # (B, 3, 3, F)

    # v6, six times the signed volume of each tetrahedron, and v6 s.
    a, b, c = corners.split(1, dim=-2)
    volume6 = (a * torch.cross(b, c, dim=-3)).sum(dim=-3, keepdim=True)  # (B, 1, 1, F)
    first = volume6 * corners.sum(dim=-2, keepdim=True)  # (B, 3, 1, F)

    # s s^T + a a^T + b b^T + c c^T is the sum over the corners k of k (k + s)^T: a
    # (3, 3, 3) product, not the (3, 3, 4) one of the four terms. On CPU it took 17 %
    # less memory for 1024 SMPL-X bodies in one piece (as on CUDA) and 22 % less time
    # for the gradient of 64 on one thread. Its six entries alone took fewer bytes but
    # more operations, which made 1024 bodies on 192 threads slower than the per-part
    # integration.
    #
    # v6 enters the factor k + s, so the backward keeps that factor and not also the
    # product: 25 floats per face, not 34 (1024 SMPL-X bodies on CUDA: a peak of 3.6 GB
    # for the gradient, not 4.4). The reductions keep their axes, so v6 multiplies the
    # corners without a view. The add is in place: a third (3, 3) temporary per face
    # made the allocator return pages, and 64 SMPL-X bodies on one thread took twice
    # as long. Taking v6 s as the sum of the v6 k would keep 3 floats less, but its
    # float64 result left the oracle of tests/mass/test_inertia.py by more than its
    # tolerance.
    shifted = (volume6 * corners).add_(first)

    # One expression, so the (B, 3, 3, 3, F) product is freed before torch.cat: as a
    # named local it raised the CUDA memory peak of a bake with mass.
    second = (
        (corners.unsqueeze(-3) * shifted.unsqueeze(-4))
        .sum(dim=-2, keepdim=True)
        .flatten(-4, -3)
    )  # (B, 9, 1, F)
    return torch.cat((volume6, first, second), dim=-3)


def _sum_into_parts(
    parts: torch.Tensor, num_parts: int, dtype: torch.dtype
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the function that sums the columns of values into their parts.

    The function maps `values (..., K, M)` to `(..., K, P)`, column m going into part
    `parts[m]` for `parts (M,)`. Both forms add in a fixed order.

    On CPU it is a scatter_add, which costs a pass over `values` (index_add adds one
    index at a time on one thread). On CUDA it is a product with a one-hot (M, P)
    table in `dtype`: the atomic adds of a scatter_add into few parts took 7 of the
    14 ms of kernel time of a bake of 64 MHR bodies, and the table costs little. The
    table is built once for every chunk it sums, because the backward of each product
    keeps its table.
    """
    if parts.device.type == "cpu":
        return lambda values: values.new_zeros(
            (*values.shape[:-1], num_parts)
        ).scatter_add(-1, parts.expand(values.shape), values)
    table = torch.nn.functional.one_hot(parts, num_parts).to(dtype=dtype)
    return lambda values: values @ table


def _to_part_frame(part_poses: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Express points in part frames, or relative to part positions.

    Args:
        part_poses: (..., n, 7) frames, or (..., n, 3) positions.
        points: (..., n, 3) points.

    Returns:
        (..., n, 3) points in the frames.
    """
    if part_poses.shape[-1] == 3:
        return points - part_poses
    return se3.act(se3.inverse(part_poses), points)
