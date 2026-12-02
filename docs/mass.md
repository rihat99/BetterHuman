# Mass

A body needs masses for dynamics: joint torques, contact forces, the centre of mass. BetterHuman cuts the mesh into
parts, each carried by a joint, closes each part into a solid, and integrates its mass and inertia at the part's density. The
inertias go into the subject's BetterRobot `Model` at every bake, so they follow the shape, and gradients flow
through them.

The names you will use:

| Name | What it does |
|---|---|
| `density=` of `bh.load` and `HumanModel.from_spec` | `"Dempster"` (the default) or another table name, a float in kg/m³, or `None` for no masses |
| `identity.model.body_inertias` | `(nbodies, 10)` BetterRobot inertias; column 0 is the mass in kg |
| `human.bake(mass=False)`, `identity.with_mass()`, `identity.has_mass` | a bake without the inertias, the inertias added later, and whether an identity carries them |
| `mass.PartTopology` | the closed parts of a mesh, built once per `HumanModel` (`human.part_topology`) |
| `mass.part_inertias(vertices, part_poses, *, topology=, density=)` | the inertia of every part of a posed or rest mesh |
| `mass.part_densities`, `mass.segment_vertices` | densities from a table; parts from skinning weights |

The examples on this page read the licensed SMPL-X weights (see [Install and weights](install.md)).

## Body mass and density

A density table gives each part the density of its body segment from the biomechanics literature: `"Dempster"`
(the default), `"Chandler"`, `"Clauser"`, `"Naive"`, and `"Custom"`. A float is one density for the whole body.

```python
import torch
import better_human as bh

for density in ("Dempster", "Chandler", 1000.0):
    subject = bh.load("smplx", density=density).bake()  # zero shape
    print(f"{density}: {float(subject.model.body_inertias[:, 0].sum()):.1f} kg")
```
```output
Dempster: 77.8 kg
Chandler: 71.3 kg
1000.0: 76.0 kg
```

## Mass on demand

Integrating the parts takes most of a bake's time and memory. A loop that fits the shape and needs no dynamics
bakes with `mass=False`: the model then carries no inertias, as with `density=None`, and `has_mass` is false.
`with_mass()` adds them once the shape is final, equal to what the default bake gives, without baking again:

```python
fitting = bh.load("smplx").bake(mass=False)
print(fitting.has_mass, float(fitting.model.body_inertias[:, 0].sum()))
subject = fitting.with_mass()
print(subject.has_mass, f"{float(subject.model.body_inertias[:, 0].sum()):.1f} kg")
```
```output
False 0.0
True 77.8 kg
```

`terms.baked_identity` and `bh.from_classic`, which bake for you, take the same `mass=`. A term that needs the
inertias, such as `terms.root_wrench`, refuses an identity without them.

## Dynamics on the body

BetterRobot's dynamics read the masses from the model and do not check that it has any. The model of a massless
identity, baked with `mass=False` or of a body loaded with `density=None`, has zero inertias: inverse dynamics and
the mass matrix on it return zeros, and forward dynamics and the centre of mass return NaN, whatever the motion.
Check `identity.has_mass` before calling them.

With masses in the model, BetterRobot's dynamics work on the body. Holding the neutral pose still, the free-flyer
rows of the joint torques are the body's weight and the moment of gravity about the root:

```python
import better_robot as br

subject = bh.load("smplx").bake()
model = subject.model
state = br.forward_kinematics(model, model.q_neutral)
zero = torch.zeros(model.nv)
torques = br.inverse_dynamics(model, state, v=zero, a=zero)
print(f"weight: {float(torques[1]):.1f} N")  # y is up
```
```output
weight: 763.1 N
```

Contact forces enter as wrenches on the joints: BetterRobot's `dynamics.contact_wrenches` turns world forces at
named frames into the `external_forces` of `inverse_dynamics`. Hold the body up by its heels, half the weight under each, and the vertical force
left at the root is gone:

```python
frames = bh.io.shipped_frame_set("smplx_contacts")
subject = bh.load("smplx", contact_frames=frames).bake()
model = subject.model
state = br.forward_kinematics(model, model.q_neutral)
support = torch.tensor([0.0, 763.1 / 2, 0.0]).expand(2, 3)  # (2, 3): one force per heel
wrenches = br.dynamics.contact_wrenches(model, state, forces=support, frames=["heel_left", "heel_right"])
torques = br.inverse_dynamics(model, state, v=zero, a=zero, external_forces=wrenches)
print(f"vertical root force: {abs(float(torques[1])):.1f} N")
```
```output
vertical root force: 0.0 N
```

## How the parts close

SMPL and SMPL-X ship an authored segmentation: every face belongs to one part, each part meets its parent and its
children along one ring of edges, and a fan from that ring to the child's joint closes both. SMPL has 24 parts.
SMPL-X has 55: the same body cuts, the jaw, the two eyeballs and one part per finger joint. Every other family, MHR
and SOMA included, closes the parts of its strongest skinning joints with caps at the centroid of each seam.
Neighbours share their caps, so the parts add up to the whole body's volume to within 0.01 % on SMPL and SMPL-X. The
ragged seams of SOMA and of MHR's coarse levels of detail lose more: 2.4 % on SOMA, 16 % at MHR's coarsest level.

| | SMPL | SMPL-X | MHR |
|---|---|---|---|
| authored parts | ![SMPL authored surface](segmentation/smpl_authored_surface.png) | ![SMPL-X authored surface](segmentation/smplx_authored_surface.png) | |
| authored, pulled apart | ![SMPL authored split](segmentation/smpl_authored_split.png) | ![SMPL-X authored split](segmentation/smplx_authored_split.png) | |
| skinning parts | ![SMPL argmax surface](segmentation/smpl_argmax_surface.png) | ![SMPL-X argmax surface](segmentation/smplx_argmax_surface.png) | ![MHR argmax surface](segmentation/mhr_argmax_surface.png) |
| skinning, pulled apart | ![SMPL argmax split](segmentation/smpl_argmax_split.png) | ![SMPL-X argmax split](segmentation/smplx_argmax_split.png) | ![MHR argmax split](segmentation/mhr_argmax_split.png) |

The authored surfaces show the studio's vertex labels, which have fewer parts than SMPL-X's closed segmentation: one
head and one part for the four fingers. The skinning rows show what a family without an authored segmentation gets.
`uv run python tools/render_segmentation.py` redraws these images from your weights, and
`uv run python tools/segment_smplx.py` rebuilds SMPL-X's segmentation.

See also: [Bodies](bodies.md) for the bake, and BetterRobot's dynamics for what the masses are used for.
