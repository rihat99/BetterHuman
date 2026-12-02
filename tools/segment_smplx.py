"""Build SMPL-X's closed segmentation, ``src/better_human/io/assets/smplx_segmentation.npz``.

Every face of the SMPL-X mesh goes to one of the 55 joints, so that each part meets only its parent and its children,
each along one edge loop. The parts then close as SMPL's authored parts do: a fan from each loop to the child's joint
(spec: ``docs/reference/formats/segmentation.md``).

The body follows the studio's shipped vertex segmentation (``src/better_human/studio/assets/smplx_vert_segmentation.json``), which
names the faces of the 22 body parts and leaves one strip of faces open between some neighbours. The jaw and the 30
finger parts, which that file does not have, are cut where the skin weight of the joint's subtree crosses one half.
Each cut is a minimum cut of the face graph between the faces known to lie on either side, with the length of the
shared mesh edge as its cost, so a seam is the shortest edge loop the seeds allow: a ring, not a zigzag. The two
eyeballs are closed meshes of their own. The jaw also takes 30 faces that close the mouth opening.

It reads the licensed weights under ``$BETTERHUMAN_MODELS_DIR`` and writes face indices only. Rebuild with::

    uv run python tools/segment_smplx.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from importlib import resources
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow

import better_human as bh
from better_human.io import weight_path
from better_human.mass import PartTopology

ASSET = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "better_human"
    / "io"
    / "assets"
    / "smplx_segmentation.npz"
)
#: The studio's part names (one side shown) and the SMPL-X joint whose subtree each lies in.
STUDIO_JOINTS = {
    "hips": "pelvis",
    "spine": "spine1",
    "spine1": "spine2",
    "spine2": "spine3",
    "neck": "neck",
    "head": "head",
    "{side}UpLeg": "{side}_hip",
    "{side}Leg": "{side}_knee",
    "{side}Foot": "{side}_ankle",
    "{side}ToeBase": "{side}_foot",
    "{side}Shoulder": "{side}_collar",
    "{side}Arm": "{side}_shoulder",
    "{side}ForeArm": "{side}_elbow",
    "{side}Hand": "{side}_wrist",
    "{side}HandIndex1": "{side}_wrist",  # the four fingers as one part; recut per finger joint below
}
#: Joints the studio file does not separate from their parent: cut by skin weight.
WEIGHT_CUT = ("jaw", "index", "middle", "ring", "pinky", "thumb")
#: A face is surely inside (outside) a weight-cut subtree when all its vertices weigh at least (at most) this much.
INSIDE, OUTSIDE = 0.8, 0.2
_UNITS_PER_METRE = 1e6  # maximum_flow takes integer capacities: micrometres of seam
_UNCUTTABLE = 10**8


def _studio_face_joints(
    faces: np.ndarray, joint_names: tuple[str, ...], num_vertices: int
) -> np.ndarray:
    """``(F,)`` the joint the studio file gives each face (all three vertices in one part), ``-1`` for none."""
    text = (
        resources.files("better_human.studio.assets")
        .joinpath("smplx_vert_segmentation.json")
        .read_text()
    )
    parts = json.loads(text)["parts"]
    face_joints = np.full(len(faces), -1)
    for studio_name, joint_name in STUDIO_JOINTS.items():
        for side in ("left", "right") if "{side}" in studio_name else ("",):
            inside = np.zeros(num_vertices, dtype=bool)
            inside[parts[studio_name.format(side=side)]] = True
            face_joints[inside[faces].all(axis=1)] = joint_names.index(
                joint_name.format(side=side)
            )
    return face_joints


def _minimum_cut(
    region: np.ndarray,
    inside: np.ndarray,
    outside: np.ndarray,
    pairs: np.ndarray,
    costs: np.ndarray,
) -> np.ndarray:
    """``(F,)`` bool: the faces of ``region`` on the ``inside`` seeds' side of the cheapest seam.

    :param region: ``(F,)`` bool, the faces being split.
    :param inside, outside: ``(F,)`` bool seeds within ``region``.
    :param pairs: ``(E, 2)`` faces sharing each interior mesh edge; ``costs (E,)`` the price of cutting it.
    """
    if not inside.any() or not outside.any():
        raise SystemExit(
            f"a cut has no seed on one side (inside {inside.sum()}, outside {outside.sum()})"
        )
    local = np.full(len(region), -1)
    local[region] = np.arange(region.sum())
    kept = region[pairs].all(axis=1)
    a, b = local[pairs[kept, 0]], local[pairs[kept, 1]]
    capacity = np.maximum(np.rint(costs[kept] * _UNITS_PER_METRE), 1).astype(np.int32)
    count = int(region.sum())
    source, sink = count, count + 1
    seeds_in, seeds_out = local[inside], local[outside]
    rows = np.concatenate([a, b, np.full(len(seeds_in), source), seeds_out])
    cols = np.concatenate([b, a, seeds_in, np.full(len(seeds_out), sink)])
    values = np.concatenate(
        [
            capacity,
            capacity,
            np.full(len(seeds_in) + len(seeds_out), _UNCUTTABLE, dtype=np.int32),
        ]
    )
    graph = csr_matrix(
        (values, (rows, cols)), shape=(count + 2, count + 2), dtype=np.int32
    )
    residual = graph - maximum_flow(graph, source, sink).flow
    residual.eliminate_zeros()
    reached = breadth_first_order(residual, source, return_predecessors=False)
    side = np.zeros(count + 2, dtype=bool)
    side[reached] = True
    result = np.zeros(len(region), dtype=bool)
    result[region] = side[:count]
    return result


def label_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    weights: np.ndarray,
    parents: tuple[int, ...],
    joint_names: tuple[str, ...],
) -> np.ndarray:
    """``(F,)`` the joint of every face.

    :param vertices: ``(V, 3)`` rest mesh; ``faces (F, 3)``; ``weights (V, J)`` dense skin weights.
    """
    num_joints = len(parents)
    subtree = np.eye(num_joints, dtype=bool)  # subtree[j, k]: k is j or below it
    for joint in range(num_joints - 1, 0, -1):
        subtree[parents[joint]] |= subtree[joint]

    edge_faces: dict[tuple[int, int], list[int]] = {}
    for face, (a, b, c) in enumerate(faces.tolist()):
        for edge in ((a, b), (b, c), (c, a)):
            edge_faces.setdefault((min(edge), max(edge)), []).append(face)
    interior = [(edge, pair) for edge, pair in edge_faces.items() if len(pair) == 2]
    edge_vertices = np.array([edge for edge, _ in interior])
    pairs = np.array([pair for _, pair in interior])
    lengths = np.linalg.norm(
        vertices[edge_vertices[:, 0]] - vertices[edge_vertices[:, 1]], axis=1
    )

    # The eyeballs are separate closed components: each goes whole to the eye joint on its side.
    graph = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
        shape=(len(faces), len(faces)),
    )
    num_components, component = connected_components(graph, directed=False)
    sizes = np.bincount(component)
    body = int(sizes.argmax())
    labels = np.zeros(len(faces), dtype=np.int64)
    eyes = {
        name: joint_names.index(name)
        for name in ("left_eye_smplhf", "right_eye_smplhf")
    }
    for ball in range(num_components):
        if ball == body:
            continue
        centre_x = vertices[np.unique(faces[component == ball])].mean(axis=0)[0]
        labels[component == ball] = eyes[
            "left_eye_smplhf" if centre_x > 0 else "right_eye_smplhf"
        ]
    if num_components != 3 or len(set(labels[component != body])) != 2:
        raise SystemExit(
            f"expected the body and two eyeballs, got {num_components} components"
        )

    studio = _studio_face_joints(faces, joint_names, len(vertices))
    for joint in range(1, num_joints):
        name = joint_names[joint]
        if joint in eyes.values():
            continue
        region = (labels == parents[joint]) & (component == body)
        if any(word in name for word in WEIGHT_CUT):
            below = weights[:, subtree[joint]].sum(axis=1)
            inside = region & (below[faces] >= INSIDE).all(axis=1)
            outside = region & (below[faces] <= OUTSIDE).all(axis=1)
            # Cheapest where the subtree's weight is one half: the seam stays at the joint.
            middle = below[edge_vertices].mean(axis=1)
            costs = lengths * (0.25 + np.abs(2.0 * middle - 1.0))
        else:
            known = region & (studio >= 0)
            inside = known & subtree[joint][studio.clip(0)]
            outside = known & ~inside
            costs = lengths
        # The parent keeps every face that touches another part, so the new part meets its parent only.
        on_border = np.zeros(len(vertices), dtype=bool)
        on_border[faces[~region & (component == body)]] = True
        outside |= region & on_border[faces].any(axis=1)
        inside &= ~outside
        labels[_minimum_cut(region, inside, outside, pairs, costs)] = joint
    return labels


def mouth_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """``(N, 3)`` faces over the mesh vertices that close the mouth, the one opening of the SMPL-X surface.

    The opening is a near-flat loop between the lips, so a fan from one of its corners fills it.
    """
    directed = {
        (face[k], face[(k + 1) % 3]) for face in faces.tolist() for k in range(3)
    }
    following = {start: end for start, end in directed if (end, start) not in directed}
    corner = max(following, key=lambda vertex: vertices[vertex, 0])
    loop = [corner]
    while following[loop[-1]] != corner:
        loop.append(following[loop[-1]])
    if len(loop) != len(following):
        raise SystemExit("expected one opening in the SMPL-X surface, the mouth")
    return np.array(
        [[corner, end, start] for start, end in zip(loop[1:-1], loop[2:], strict=True)],
        dtype=np.int64,
    )


def closed_parts(
    faces: np.ndarray, labels: np.ndarray, parents: tuple[int, ...], num_vertices: int
) -> dict[int, np.ndarray]:
    """Part ``p`` -> its ``(F_p, 3)`` closed faces over ``[vertices; joints]``, for a surface without openings.

    A part's open edge is fanned to the child joint of the two parts it separates, so both parts hold the same cap
    triangle. Raises for two parts in contact that are not parent and child.
    """
    owner = {}
    for face, (a, b, c) in enumerate(faces.tolist()):
        for edge in ((a, b), (b, c), (c, a)):
            owner[edge] = int(labels[face])
    parts: dict[int, list[list[int]]] = {part: [] for part in range(len(parents))}
    for face, part in zip(faces.tolist(), labels.tolist(), strict=True):
        parts[part].append(face)
        for start, end in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            other = owner[(end, start)]
            if other == part:
                continue
            if parents[other] != part and parents[part] != other:
                raise SystemExit(
                    f"parts {part} and {other} touch but are not parent and child"
                )
            child = other if parents[other] == part else part
            parts[part].append([end, start, num_vertices + child])
    return {
        part: np.array(part_faces, dtype=np.int64) for part, part_faces in parts.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=ASSET, help="the archive to write")
    arguments = parser.parse_args()

    spec = bh.families.smplx(dtype=torch.float64)
    human = bh.HumanModel.from_spec(spec, density=None)
    identity = human.bake()
    vertices, joints = identity.rest_vertices, identity.rest_joint_translations
    faces = spec.faces.numpy()
    weights = np.zeros((spec.num_vertices, len(spec.joint_names)))
    np.put_along_axis(
        weights, spec.skin_indices.numpy(), spec.skin_weights.numpy(), axis=1
    )

    labels = label_faces(
        vertices.numpy(), faces, weights, spec.parents, spec.joint_names
    )
    # The jaw takes the faces that close the mouth, so the head's open edge along the upper lip caps at the jaw joint.
    mouth = mouth_faces(vertices.numpy(), faces)
    jaw = np.full(len(mouth), spec.joint_names.index("jaw"))
    parts = closed_parts(
        np.concatenate([faces, mouth]),
        np.concatenate([labels, jaw]),
        spec.parents,
        spec.num_vertices,
    )
    # The library's own check: every part is a closed, consistently wound mesh.
    topology = PartTopology.from_closed_faces(
        {part: torch.from_numpy(part_faces) for part, part_faces in parts.items()},
        reference_vertices=vertices,
        reference_joints=joints,
    )
    print(topology)

    weights_file = weight_path("smplx", "SMPLX_NEUTRAL.npz")
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    provenance = {
        "built_by": "tools/segment_smplx.py",
        "commit": commit.stdout.strip(),
        "body_cuts": "src/better_human/studio/assets/smplx_vert_segmentation.json",
        "jaw_and_finger_cuts": "skin weights of SMPLX_NEUTRAL.npz, sha256 "
        + hashlib.sha256(weights_file.read_bytes()).hexdigest(),
    }
    sizes = [len(parts[part]) for part in range(len(parts))]
    np.savez_compressed(
        arguments.out,
        format=np.array("better_human.segmentation"),
        format_version=np.array(1, dtype=np.int64),
        provenance=np.array(json.dumps(provenance)),
        num_vertices=np.array(spec.num_vertices, dtype=np.int64),
        faces=np.concatenate([parts[part] for part in range(len(parts))]),
        part_offsets=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
    )
    print(f"wrote {arguments.out} ({arguments.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
