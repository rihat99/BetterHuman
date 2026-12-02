"""Contact frames: named mesh points baked onto the body as robot frames.

A contact frame is one mesh vertex turned into a BetterRobot frame that is rigidly
attached to a parent joint. Its placement is baked from the rest pose. The origin sits
on the vertex, and the local z axis is the outward mesh normal there. Posing the body
then reports both a contact point and the surface direction straight from forward
kinematics, with no mesh work per frame.

The input is a mapping `name -> (vertex_id, joint_name or None)`, as
`better_human.io.read_frame_set` returns it from a frame-set file. A None joint means
"use the vertex's dominant skinning joint".
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

import torch
from better_robot.exceptions import ArgumentError, UnknownNameError
from better_robot.lie import so3

if TYPE_CHECKING:
    from .spec import Parts


@final
@dataclass(frozen=True)
class ContactFrames:
    """Contact frames resolved against one body.

    Attributes:
        names: The frame names, in the order they were authored.
        vertex_ids: The mesh vertex that carries each frame.
        parent_joints: The parent joint of each frame, as a native joint index.
        frame_ids: The BetterRobot frame id of each frame.
    """

    names: tuple[str, ...]
    vertex_ids: tuple[int, ...]
    parent_joints: tuple[int, ...]
    frame_ids: tuple[int, ...]

    def __repr__(self) -> str:
        return f"ContactFrames(count={len(self.names)})"


def _resolve_parents(
    entries: Mapping[str, tuple[int, str | None]],
    joint_names: Sequence[str],
    parts: Parts,
) -> list[int]:
    """Return the native parent joint of every frame entry, in entry order.

    An explicit joint name wins. A None joint falls back to the joint of the vertex's
    part, `parts.joints[parts.ids[vertex]]`, which does not depend on shape. For the
    SMPL family that is the dominant skinning joint.

    Args:
        entries: Frames as `name -> (vertex_id, joint_name or None)`, for example
            from `better_human.io.read_frame_set`. A vertex id is any integer type.
        joint_names: The spec's native joint names.
        parts: The spec's segmentation: the part of every vertex and the joint of
            every part.

    Raises:
        ArgumentError: A vertex id outside [0, V).
        UnknownNameError: A joint name the family does not have.
    """
    index_by_name = {name: index for index, name in enumerate(joint_names)}
    num_vertices = len(parts.ids)

    parents = []
    for name, (vertex, joint) in entries.items():
        if (
            isinstance(vertex, bool)
            or not isinstance(vertex, numbers.Integral)
            or not 0 <= vertex < num_vertices
        ):
            raise ArgumentError(
                f"{name!r}: vertex id {vertex!r} is not an int in [0, {num_vertices})",
            )

        if joint is None:
            part = int(parts.ids[int(vertex)])
            parents.append(parts.joints[part])
            continue

        if joint not in index_by_name:
            raise UnknownNameError("parent joint", joint, valid=joint_names)
        parents.append(index_by_name[joint])
    return parents


def vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Compute the unit outward normal of every vertex of a mesh.

    Each normal is the area-weighted mean of the normals of the faces around its
    vertex. A vertex that no face uses gets zero. The normals of a posed body are
    `vertex_normals(state.vertices, state.identity.human.spec.faces)`.

    Args:
        vertices: (..., V, 3) mesh vertices.
        faces: (F, 3) counter-clockwise triangles.

    Returns:
        (..., V, 3) unit normals.
    """
    corner_a = vertices[..., faces[:, 0], :]
    corner_b = vertices[..., faces[:, 1], :]
    corner_c = vertices[..., faces[:, 2], :]

    # A face's cross product has twice its area as length, so the sum weighs each
    # face by its area.
    face_normals = torch.linalg.cross(corner_b - corner_a, corner_c - corner_a, dim=-1)

    # Canonical strides, not zeros_like's: torch 2.13's deterministic CUDA index_add_
    # writes out of bounds into a tensor with a non-dense size-1 stride
    # (pytorch/pytorch#203889). Can go once the torch floor contains that fix.
    normals = vertices.new_zeros(vertices.shape)
    normals.index_add_(-2, faces.reshape(-1), face_normals.repeat_interleave(3, dim=-2))
    return normals / normals.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _basis_from_z(z: torch.Tensor) -> torch.Tensor:
    """Return a deterministic (..., 3, 3) orthonormal basis with `z` as column 3.

    Gram-Schmidt starts from the world axis least aligned with `z`. That axis is never
    parallel to `z`, and the basis is a pure function of `z`.
    """
    axes = torch.eye(3, dtype=z.dtype, device=z.device)
    seed = axes[z.abs().argmin(dim=-1)]

    x = seed - (seed * z).sum(dim=-1, keepdim=True) * z
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    y = torch.linalg.cross(z, x, dim=-1)
    return torch.stack((x, y, z), dim=-1)


def _frame_local_placements(
    rest_vertices: torch.Tensor,
    rest_joint_translations: torch.Tensor,
    faces: torch.Tensor,
    vertex_ids: Sequence[int],
    parent_joints: Sequence[int],
) -> torch.Tensor:
    """Bake the placement of each contact frame in its parent joint's frame.

    Args:
        rest_vertices: (..., V, 3) rest-pose vertices.
        rest_joint_translations: (..., J, 3) rest-pose joints, in the same frame.
        faces: (F, 3) triangles.
        vertex_ids: The mesh vertex of each frame, N of them.
        parent_joints: The parent joint of each frame, N of them.

    Returns:
        (..., N, 7) SE3 placements `[translation, quaternion xyzw]`.
    """
    device = rest_vertices.device
    vertex_index = torch.as_tensor(vertex_ids, dtype=torch.long, device=device)
    parent_index = torch.as_tensor(parent_joints, dtype=torch.long, device=device)

    # The rest-pose joint rotations are identity, so a parent-local direction is the
    # world direction, and the translation is a plain difference.
    origins = rest_vertices[..., vertex_index, :]
    translations = origins - rest_joint_translations[..., parent_index, :]
    normals = vertex_normals(rest_vertices, faces)[..., vertex_index, :]
    rotations = so3.from_matrix(_basis_from_z(normals))
    return torch.cat((translations, rotations), dim=-1)


__all__ = ["ContactFrames", "vertex_normals"]
