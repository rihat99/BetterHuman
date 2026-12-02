"""The one skinning path of every rig.

It has three steps: blend shapes, skin affines and linear blend skinning.
"""

from __future__ import annotations

import torch


def blend_shapes(coefficients: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Blend the columns of a linear basis into vertex displacements.

    Args:
        coefficients: (..., S) weight of each basis column.
        basis: (V, 3, S) basis columns.

    Returns:
        (..., V, 3) displacements.
    """
    return torch.einsum("...s,vcs->...vc", coefficients, basis)


def skin_affines(
    joint_transforms: torch.Tensor,
    inverse_bind_affines: torch.Tensor,
) -> torch.Tensor:
    """Compose joint transforms with inverse binds into rest-to-world maps.

    Every rig skins through this one path. The SMPL family binds `[I | -rest_joints]`,
    SOMA its authored binds, and MHR its binds with the joint scales folded in.

    Args:
        joint_transforms: (..., J, 3, 4) world `[R | p]` of each joint.
        inverse_bind_affines: (..., J, 3, 4) affine map from the rest frame into
            each joint's frame.

    Returns:
        (..., J, 3, 4) affine map of each joint from the rest frame to the world.
    """
    rotation = joint_transforms[..., :3]
    translation = joint_transforms[..., 3]

    # [R | p] composed with [A | t] is [R A | R t + p].
    bind_translation = inverse_bind_affines[..., 3:]
    affine_translation = (rotation @ bind_translation).squeeze(-1) + translation
    affine_linear = rotation @ inverse_bind_affines[..., :3]
    return torch.cat((affine_linear, affine_translation[..., None]), dim=-1)


def linear_blend_skinning(
    rest_vertices: torch.Tensor,
    affines: torch.Tensor,
    *,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Skin rest vertices with the affine map of each joint.

    Args:
        rest_vertices: (..., V, 3) vertices in the rest frame.
        affines: (..., J, 3, 4) rest-to-world affine map of each joint.
        weights: (V, J) skin weight of each joint at each vertex.

    Returns:
        (..., V, 3) skinned vertices.
    """
    batch = torch.broadcast_shapes(rest_vertices.shape[:-2], affines.shape[:-3])
    flat = affines.expand(*batch, *affines.shape[-3:]).flatten(-2)

    # The blended affine [A | t] of each vertex, as A's three columns and t, each
    # (..., V, 3).
    blended = torch.einsum("vj,...jx->...vx", weights, flat)
    columns = blended.unflatten(-1, (3, 4)).unbind(-1)

    # A x + t as the columns of A scaled by the coordinates of x, accumulated into
    # one new tensor. A batched 3x3 product per vertex, or a temporary per term, is
    # three to four times slower at batch 64.
    x, y, z = rest_vertices.unsqueeze(-2).unbind(-1)  # each (..., V, 1)
    skinned = columns[0] * x
    skinned.addcmul_(columns[1], y)
    skinned.addcmul_(columns[2], z)
    return skinned.add_(columns[3])


def top_k_skin(
    weights: torch.Tensor,
    k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert dense skin weights to padded per-vertex weights and joints.

    Args:
        weights: (V, J) dense skin weights.
        k: Columns to keep per vertex. By default the largest row support, the
            largest number of nonzero weights in one row.

    Returns:
        (V, K) weights and (V, K) joint indices. A row with fewer nonzero weights
        is padded with zero weights at joint 0.
    """
    nonzero = weights != 0
    if k is None:
        row_support = nonzero.sum(dim=-1)
        k = int(row_support.max().item())

    # Nonzero weights first, each row in joint order: the sort is stable.
    ranked = torch.argsort(nonzero.to(torch.int8), dim=-1, descending=True, stable=True)
    order = ranked[:, :k]
    values = torch.gather(weights, 1, order)
    indices = torch.where(values != 0, order, torch.zeros_like(order))
    return values, indices


__all__ = ["blend_shapes", "linear_blend_skinning", "skin_affines", "top_k_skin"]
