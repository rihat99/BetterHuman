"""Closed part meshes: the mesh vertices, caps and triangles of each part.

Two segmentations close the parts into one `PartTopology`:

- `PartTopology.from_closed_faces` reads authored per-part faces whose caps are rest
  joints (the SMPL family's shipped segmentation).
- `PartTopology.from_part_ids` closes each part of a vertex labelling with
  reverse-wound centroid caps that neighbouring parts share (every family without an
  authored segmentation).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import final

import torch
from better_robot.exceptions import ArgumentError
from better_robot.spatial import orient_faces_by_component


@final
@dataclass(frozen=True, eq=False)
class PartTopology:
    """Static topology of one closed mesh per part.

    It is built once per `HumanModel` and applied to every shape. Part p gathers the
    mesh vertices `vertex_ids[p]`, then closes with either the joints
    `cap_joint_ids[p]` (authored) or the centroid of each vertex set in
    `cap_centroid_ids[p]` (from part ids). It then applies `faces[p]`, which index
    that gathered list. A part uses one capping source, and the other is empty for
    it.
    """

    vertex_ids: tuple[torch.Tensor, ...]
    cap_joint_ids: tuple[torch.Tensor, ...]
    cap_centroid_ids: tuple[tuple[torch.Tensor, ...], ...]
    faces: tuple[torch.Tensor, ...]

    @property
    def num_parts(self) -> int:
        """P, the number of closed part meshes."""
        return len(self.faces)

    def __repr__(self) -> str:
        return (
            f"PartTopology(parts={self.num_parts}, "
            f"faces={sum(faces.shape[0] for faces in self.faces)})"
        )

    @staticmethod
    def face_parts(faces: torch.Tensor, part_ids: torch.Tensor) -> torch.Tensor:
        """Return the (F,) part that each face joins under a vertex labelling.

        A face joins the part held by at least two of its vertices, else its first
        vertex's. This is the rule of `from_part_ids`, which raises for a part that no
        face joins.

        Args:
            faces: (F, 3) triangles.
            part_ids: (V,) part of each vertex.
        """
        first, second, third = part_ids[faces].unbind(dim=-1)
        return torch.where(
            (first == second) | (first == third),
            first,
            torch.where(second == third, second, first),
        )

    @classmethod
    def from_closed_faces(
        cls,
        closed_faces: Mapping[int, torch.Tensor],
        *,
        reference_vertices: torch.Tensor,
        reference_joints: torch.Tensor,
    ) -> PartTopology:
        """Build the topology of authored closed parts.

        `closed_faces[p] (F_p, 3)` indexes `[vertices; joints]`, and an index >= V is a
        joint that caps the part. The winding is fixed once on the reference geometry
        with `better_robot.spatial.orient_faces_by_component`, so the face tables are
        static and the integration downstream stays differentiable.

        Args:
            closed_faces: Part 0..P-1 to its (F_p, 3) long faces.
            reference_vertices: (V, 3) rest mesh used to orient the faces.
            reference_joints: (J, 3) rest joints, the caps.

        Raises:
            ArgumentError: A part with an index outside [0, V + J), or one that is
                not a closed, consistently wound mesh.
        """
        num_vertices = reference_vertices.shape[0]
        num_joints = reference_joints.shape[0]

        # Every index must name a rest vertex or a rest joint.
        for part, part_faces in closed_faces.items():
            if (
                part_faces.numel()
                and not 0
                <= int(part_faces.min())
                <= int(part_faces.max())
                < num_vertices + num_joints
            ):
                raise ArgumentError(
                    f"closed part {part} indexes outside "
                    f"[0, {num_vertices + num_joints}) = [vertices; joints]; "
                    "pass faces over this family's rest vertices and joints"
                )

        vertex_tables: list[torch.Tensor] = []
        cap_tables: list[torch.Tensor] = []
        face_tables: list[torch.Tensor] = []
        for part in range(len(closed_faces)):
            # Number the part's mesh vertices first, then its cap joints.
            global_faces = closed_faces[part]
            references = torch.unique(global_faces)
            mesh_ids = references[references < num_vertices]
            cap_ids = references[references >= num_vertices] - num_vertices
            local = global_faces.new_full((num_vertices + num_joints,), -1)
            local[mesh_ids] = torch.arange(mesh_ids.numel(), device=global_faces.device)
            local[num_vertices + cap_ids] = mesh_ids.numel() + torch.arange(
                cap_ids.numel(), device=global_faces.device
            )

            # Orient the faces once, on the reference geometry.
            reference_mesh = torch.cat(
                (reference_vertices[mesh_ids], reference_joints[cap_ids]), dim=0
            )
            oriented = orient_faces_by_component(reference_mesh, local[global_faces])
            if not _is_closed(oriented.tolist()):
                raise ArgumentError(
                    f"closed part {part} is not a closed, consistently wound mesh; "
                    "pass closed parts"
                )

            vertex_tables.append(mesh_ids)
            cap_tables.append(cap_ids)
            face_tables.append(oriented)

        no_centroids: tuple[tuple[torch.Tensor, ...], ...] = ((),) * len(face_tables)
        return cls(
            tuple(vertex_tables), tuple(cap_tables), no_centroids, tuple(face_tables)
        )

    @classmethod
    def from_part_ids(
        cls, faces: torch.Tensor, part_ids: torch.Tensor, *, num_parts: int
    ) -> PartTopology:
        """Build the topology of a vertex labelling on a mesh.

        A face joins the part held by at least two of its vertices, else its first
        vertex's. A part's open boundary splits into simple loops, and each loop into
        runs, one per neighbouring part (or mesh hole) it borders. A loop with one run
        is capped by a reverse-wound fan about its centroid. Otherwise each run is
        capped by a fan about its own centroid over the run and the chord between its
        end junctions, and three or more junctions by a fan about their centroid.

        A neighbour that cuts the shared seam at the same junctions computes the same
        centroids from the same vertices. The two caps then coincide with opposite
        winding and cancel in the sum of the part volumes. A residual remains at
        junction polygons, at a seam that a third part touches at one vertex (a
        junction for one side only), and, against the mesh closed as one part, at
        runs along a mesh hole.

        Args:
            faces: (F, 3) mesh triangles.
            part_ids: (V,) part of each vertex.
            num_parts: P, the number of parts.

        Raises:
            ArgumentError: A part that owns no face, whose faces are not a
                consistently wound manifold surface (then its boundary cannot be
                walked), or that does not close into a consistently wound mesh.
        """
        # The part of every face and of every directed edge, read on the host.
        face_parts = cls.face_parts(faces, part_ids)
        faces_cpu = faces.detach().cpu().tolist()
        face_parts_cpu = face_parts.detach().cpu().tolist()
        edge_parts = {
            edge: owner
            for face, owner in zip(faces_cpu, face_parts_cpu, strict=True)
            for edge in _edges(face)
        }

        vertex_tables: list[torch.Tensor] = []
        centroid_tables: list[tuple[torch.Tensor, ...]] = []
        face_tables: list[torch.Tensor] = []
        for part in range(num_parts):
            # The part's own faces must form a consistently wound manifold surface.
            surface = [
                tuple(face)
                for face, owner in zip(faces_cpu, face_parts_cpu, strict=True)
                if owner == part
            ]
            if not surface:
                raise ArgumentError(
                    f"part {part} owns no surface faces; "
                    "every part needs at least one face"
                )

            edge_counts = Counter(edge for face in surface for edge in _edges(face))
            if (
                any(len(set(face)) < 3 for face in surface)
                or max(edge_counts.values()) > 1
            ):
                raise ArgumentError(
                    f"part {part}'s faces are not a consistently wound manifold "
                    "surface (a degenerate face, or an edge used twice in one "
                    "direction), so its boundary cannot be closed; "
                    "pass a consistently wound mesh"
                )

            # Local points: the part's mesh vertices, then one per cap centroid.
            used_vertices = tuple(
                sorted({vertex for face in surface for vertex in face})
            )
            local_index = {vertex: index for index, vertex in enumerate(used_vertices)}
            local_faces = [[local_index[vertex] for vertex in face] for face in surface]
            centroids: list[tuple[int, ...]] = []

            def cap(polygon: Sequence[int], centroid_of: Sequence[int]) -> None:
                # Sorted ids: a neighbour averaging the same vertices in another order
                # gets the identical point.
                centroids.append(tuple(sorted(set(centroid_of))))
                center = len(used_vertices) + len(centroids) - 1
                for start, end in zip(polygon, (*polygon[1:], polygon[0]), strict=True):
                    local_faces.append([local_index[end], local_index[start], center])

            for loop in _boundary_loops(surface):
                # The part across each boundary edge, None along a mesh hole.
                neighbours = [
                    edge_parts.get((end, start))
                    for start, end in zip(loop, (*loop[1:], loop[0]))
                ]
                if len(set(neighbours)) == 1:
                    cap(loop, loop)
                    continue

                junctions = [
                    index
                    for index in range(len(loop))
                    if neighbours[index] != neighbours[index - 1]
                ]
                ring = loop + loop

                # Cap each run between two junctions.
                for start, end in zip(
                    junctions, (*junctions[1:], junctions[0] + len(loop)), strict=True
                ):
                    run = ring[start : end + 1]
                    # A one-edge run is its own chord: the junction cap closes it.
                    if len(run) > 2:
                        # The run and its chord back from the end junction to the
                        # start junction.
                        cap(run, run)

                # Three or more junctions get a fan about their centroid.
                if len(junctions) > 2:
                    corners = tuple(loop[index] for index in junctions)
                    cap(corners, corners)

            if not _is_closed(local_faces):
                raise ArgumentError(
                    f"part {part} does not close into a consistently wound mesh"
                )

            # The part's tables, on the device of `faces`.
            vertex_tables.append(
                torch.tensor(used_vertices, dtype=torch.long, device=faces.device)
            )
            centroid_tables.append(
                tuple(
                    torch.tensor(vertices, dtype=torch.long, device=faces.device)
                    for vertices in centroids
                )
            )
            face_tables.append(
                torch.tensor(local_faces, dtype=torch.long, device=faces.device)
            )

        no_caps = tuple(
            torch.empty(0, dtype=torch.long, device=faces.device)
            for _ in range(num_parts)
        )
        return cls(
            tuple(vertex_tables), no_caps, tuple(centroid_tables), tuple(face_tables)
        )

    def meshes(
        self, vertices: torch.Tensor, joints: torch.Tensor | None = None
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Return the vertices and faces of every closed part of a mesh.

        Authored parts append their caps from `joints`. Parts from part ids append the
        differentiable centroid of each of their cap vertex sets.

        Args:
            vertices: (..., V, 3) mesh.
            joints: (..., J, 3) joints, which authored caps need.

        Returns:
            `(vertices (..., n_p, 3), faces (f_p, 3))` of each part.

        Raises:
            ArgumentError: Authored caps need `joints` and none are given.
        """
        meshes: list[tuple[torch.Tensor, torch.Tensor]] = []
        for vertex_ids, cap_ids, centroid_ids, faces in zip(
            self.vertex_ids,
            self.cap_joint_ids,
            self.cap_centroid_ids,
            self.faces,
            strict=True,
        ):
            part = vertices.index_select(-2, vertex_ids.to(device=vertices.device))

            # Close the part with its cap joints or its cap centroids.
            if cap_ids.numel():
                if joints is None:
                    raise ArgumentError(
                        "PartTopology.meshes: authored joint caps need "
                        "joints=(..., J, 3)"
                    )
                caps = joints.index_select(-2, cap_ids.to(device=vertices.device))
                part = torch.cat((part, caps), dim=-2)

            if centroid_ids:
                centroids = torch.stack(
                    tuple(
                        vertices.index_select(-2, ids.to(device=vertices.device)).mean(
                            dim=-2
                        )
                        for ids in centroid_ids
                    ),
                    dim=-2,
                )
                part = torch.cat((part, centroids), dim=-2)

            meshes.append((part, faces.to(device=vertices.device)))
        return tuple(meshes)

    def _flat_tables(self) -> tuple[torch.Tensor, ...]:
        """Return the index tables of all parts at once, for `part_inertias`.

        They serve one integration over every part. The points of all parts stand in
        three blocks, part after part in each: the mesh vertices, the cap joints and
        the centroids. Centroid c is the mean of the `centroid_sizes[c]` vertices of
        `centroid_ids` whose `centroid_slots` entry is c. The tables are made by
        device operations only: no host sync and no copy from the host.

        Returns:
            The tuple `(mesh_ids, cap_ids, centroid_ids, centroid_slots,
            centroid_sizes, point_parts, point_counts, faces, face_parts)`:

            - mesh_ids (Nm,) and cap_ids (Nk,): the mesh vertices and cap joints.
            - centroid_ids (M,) and centroid_slots (M,): the vertices of every
              centroid, and the centroid of each.
            - centroid_sizes: the number of vertices of each centroid.
            - point_parts (N,) and point_counts (P,): each point's part and each
              part's number of points.
            - faces (F, 3) and face_parts (F,): the triangles over the points, and
              each face's part.
        """
        device = self.faces[0].device
        mesh_counts = [ids.shape[0] for ids in self.vertex_ids]
        cap_counts = [ids.shape[0] for ids in self.cap_joint_ids]
        centroid_counts = [len(sets) for sets in self.cap_centroid_ids]
        cap_block = sum(mesh_counts)
        centroid_block = sum(mesh_counts) + sum(cap_counts)

        # Renumber each part's faces from its local points into the three blocks.
        faces: list[torch.Tensor] = []
        mesh_start = cap_start = centroid_start = 0
        for part, local in enumerate(self.faces):
            mesh = mesh_counts[part]
            caps = cap_counts[part]

            # Local points [0, mesh) are mesh vertices, [mesh, mesh + caps) cap joints
            # and the rest centroids.
            cap_shift = cap_block + cap_start - mesh
            centroid_shift = centroid_block + centroid_start - mesh - caps
            shift = torch.where(
                local < mesh,
                mesh_start,
                torch.where(local < mesh + caps, cap_shift, centroid_shift),
            )
            faces.append(local + shift)

            mesh_start += mesh
            cap_start += caps
            centroid_start += centroid_counts[part]

        centroid_sets = [ids for sets in self.cap_centroid_ids for ids in sets]
        centroid_slots = _labels([ids.shape[0] for ids in centroid_sets], device)
        point_parts = torch.cat(
            [
                _labels(counts, device)
                for counts in (mesh_counts, cap_counts, centroid_counts)
            ]
        )

        mesh_ids = torch.cat(self.vertex_ids)
        cap_ids = torch.cat(self.cap_joint_ids)
        no_centroid = torch.empty(0, dtype=torch.long, device=device)
        centroid_ids = torch.cat([no_centroid, *centroid_sets])
        centroid_sizes = centroid_slots.new_zeros(len(centroid_sets)).index_add(
            0, centroid_slots, torch.ones_like(centroid_slots)
        )
        point_counts = point_parts.new_zeros(self.num_parts).index_add(
            0, point_parts, torch.ones_like(point_parts)
        )
        all_faces = torch.cat(faces)
        face_parts = _labels([local.shape[0] for local in self.faces], device)

        return (
            mesh_ids,
            cap_ids,
            centroid_ids,
            centroid_slots,
            centroid_sizes,
            point_parts,
            point_counts,
            all_faces,
            face_parts,
        )


def _labels(counts: Sequence[int], device: torch.device) -> torch.Tensor:
    """Return each index i repeated `counts[i]` times, as (sum(counts),) longs.

    The tensor is made on `device` without a copy from the host.
    """
    return torch.cat(
        [torch.empty(0, dtype=torch.long, device=device)]
        + [
            torch.full((count,), index, dtype=torch.long, device=device)
            for index, count in enumerate(counts)
        ]
    )


def _edges(face: Sequence[int]) -> tuple[tuple[int, int], ...]:
    """Return the three directed edges of a triangle, in its winding."""
    a, b, c = face
    return (a, b), (b, c), (c, a)


def _is_closed(faces: Sequence[Sequence[int]]) -> bool:
    """Check that every directed edge occurs as often as its reverse.

    The faces are then closed and consistently wound. The test is not "once each": a
    shared cap's chord can lie on a mesh edge of its own part (a run around one
    triangle, as on MHR's and SOMA's coarse meshes), so a closed part may use an edge
    more than twice. The volume integrals need only the balance.
    """
    counts = Counter(edge for face in faces for edge in _edges(face))
    return all(count == counts[(end, start)] for (start, end), count in counts.items())


def _boundary_loops(
    part_faces: list[tuple[int, int, int]],
) -> tuple[tuple[int, ...], ...]:
    """Return a part's boundary as simple oriented vertex loops.

    The edge `loop[i] -> loop[i + 1]` is a boundary half-edge, which lies on an
    undirected edge incident to one face. Its successor is found by walking the
    interior fan around the shared vertex to the next boundary edge. On a consistently
    wound manifold surface (the caller checks it) each such fan is a path that starts
    at the boundary, so the walk ends. A cycle that passes a pinch vertex twice is
    then split there into simple loops, each capped on its own.
    """
    # Each undirected edge with its occurrences (face, edge index, start, end).
    edge_occurrences: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
    for face_index, face in enumerate(part_faces):
        for edge_index, (start, end) in enumerate(_edges(face)):
            key = (min(start, end), max(start, end))
            edge_occurrences.setdefault(key, []).append(
                (face_index, edge_index, start, end)
            )

    boundary_edges = {
        (occurrences[0][0], occurrences[0][1])
        for occurrences in edge_occurrences.values()
        if len(occurrences) == 1
    }
    if not boundary_edges:
        return ()

    def next_boundary(face_index: int, edge_index: int) -> tuple[int, int]:
        """Return the next boundary edge, around the fan of the end vertex.

        The walk crosses each interior edge of the fan to its other face, until a
        boundary edge comes.
        """
        current = (face_index, (edge_index + 1) % 3)
        while current not in boundary_edges:
            current_face, current_edge = current
            face = part_faces[current_face]
            start = face[current_edge]
            end = face[(current_edge + 1) % 3]

            occurrences = edge_occurrences[(min(start, end), max(start, end))]
            other = next(
                occurrence
                for occurrence in occurrences
                if (occurrence[0], occurrence[1]) != current
            )
            current = (other[0], (other[1] + 1) % 3)
        return current

    # Follow the successors into cycles, and split each cycle into simple loops.
    successors = {edge: next_boundary(*edge) for edge in boundary_edges}
    remaining = set(boundary_edges)
    loops: list[tuple[int, ...]] = []

    while remaining:
        edge = min(remaining)
        cycle: list[int] = []
        while edge in remaining:
            remaining.discard(edge)
            face_index, edge_index = edge
            cycle.append(part_faces[face_index][edge_index])
            edge = successors[edge]
        loops += _simple_loops(cycle)
    return tuple(loops)


def _simple_loops(cycle: list[int]) -> list[tuple[int, ...]]:
    """Split a closed vertex cycle into loops that visit each vertex once.

    The cycle is split at every repeated vertex.
    """
    loops: list[tuple[int, ...]] = []
    path: list[int] = []
    position: dict[int, int] = {}

    for vertex in cycle:
        if vertex in position:
            start = position[vertex]
            loops.append(tuple(path[start:]))
            for removed in path[start:]:
                del position[removed]
            del path[start:]
        position[vertex] = len(path)
        path.append(vertex)
    loops.append(tuple(path))
    return loops
