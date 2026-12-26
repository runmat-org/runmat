# Structural loads

Structural loads contribute to the weak-form right-hand side:

$$
\mathbf f_e=\int_{\Omega_e}\mathsf N^{\mathsf T}\mathbf b\,d\Omega
+\int_{\Gamma_e}\mathsf N^{\mathsf T}\bar{\mathbf t}\,d\Gamma.
$$

Pressure uses $\bar{\mathbf t}=-p\mathbf n$. A resultant force/moment is projected so its integrated
resultant is conserved; traction, pressure, and body-force density preserve intensity.

On a solid, $\mathbf n$ is the outward normal of the loaded face, so a positive pressure pushes into
the body. On a shell, $\mathbf n$ is the oriented face normal, the same normal that places
`positive_normal_surface` and orders laminate plies: a positive pressure pushes the shell against
that normal. A face meshed with `triangles` takes its normal from the CAD face orientation. Check the
sign in the run's load balance, where `net_force_n` reports the direction of the applied force.

These declarations are accepted by the typed `.fea` checker and structural procedure graphs are the
family currently admitted by the native whole-study executor. The direct form
`<kind> on <region> = <value>` creates a constant signal and excitation. The block form
`structural.pressure` creates the same constant pressure excitation as `pressure on`.

| Kind | Quantity and typical target | Projection invariant |
| --- | --- | --- |
| `force` | Resultant force; compatible point/edge/face target | $\sum\mathbf f_i=\mathbf F$ |
| `moment` | Resultant moment on a face, or on a vertex or edge of a beam or shell | resultant moment |
| `traction` | Force per area on faces | traction intensity |
| `pressure` | Normal pressure on faces | scalar pressure intensity |
| `body_force` | Force per volume on a solid region, or an explicit whole-model excitation | body-force density |
| `structural.pressure` | Constant normal pressure on faces, written as a block | scalar pressure intensity |

```fea
load bearing_force {
    force on geometry.bracket.region.bore = [0, -12, 0] kN
}

load gravity_like_body_force {
    body_force on geometry.bracket.region.body = [0, -77.0, 0] kN/m^3
}

load vessel_pressure {
    structural.pressure {
        target = geometry.vessel.region.inner_wall
        value = 2 MPa
    }
}
```

## How do I apply a total force to a face, edge, or point?

```fea
load actuator_force {
    force on geometry.bracket.region.actuator_face = [0, -12, 0] kN
}
```

`force` is a resultant. The solver projects it to compatible solver entities while preserving
$\sum_i\mathbf f_i=\mathbf F$ within the recorded tolerance. The selected region and projection
measure determine the distribution; use traction when a known local stress distribution matters.

For canonical solid faces, the projection is surface-consistent:
$\mathbf f_i=(\mathbf F/A)\int_{\Gamma}N_i\,dA$. The resultant direction is resolved once
at the physical surface centroid; node density does not bias its distribution. On a planar
Tri6 face, constant surface loading has zero corner weights and $A/3$ midside weights.
Explicit point forces and generalized reference-point forces retain their own nodal/coupling rules.

For a time-varying scalar amplitude, use a force signal plus direction:

```fea
signal actuator_history : force over time {
    samples = [
        { at = 0 s, value = 0 N },
        { at = 0.2 s, value = 12 kN },
        { at = 1 s, value = 12 kN },
    ]
    interpolation = linear
    extrapolation = reject
}

excitation actuator {
    force {
        target = geometry.bracket.region.actuator_face
        signal = signal.actuator_history
        direction = global([0, -1, 0])
        kinematics = fixed_frame
    }
}
```

## How do I distribute a known force over a face?

Apply `force` to the face when the total resultant is known and the solver should distribute it through
the admitted projection. Apply `traction` when force per area is known. These are not interchangeable:
doubling target area leaves a resultant force unchanged but doubles the integrated force from an
unchanged traction.

## How do I apply a force at a remote point?

The current `.fea` excitation target is a geometry region or `whole_model`; it does not accept a
reference-point object as a load target. A coupling can define kinematics, but that does not create
an authorable reference-point force. Until that target contract is added, resolve the remote wrench
into an equivalent force and moment on the attachment region, or model the load-introduction
hardware. Preserve the moment about the stated application point:

$$
\mathbf M_O=\mathbf M_P+(\mathbf r_P-\mathbf r_O)\times\mathbf F.
$$

Do not describe a face force alone as a remote load when the offset moment is nonzero.

## How do I ramp, pulse, or cycle a force?

Use a `signal` over time and an explicit force excitation, as in `actuator_history` above. For a
repeating waveform, state the full time interval and extrapolation behavior; do not assume the
signal repeats after its last sample. A fatigue cycle count is an analysis/procedure input, not a
force unit.

## How do I apply a sinusoidal harmonic force?

Use a force signal over frequency with the amplitude and phase convention admitted by the harmonic
procedure. Keep direction in the excitation and amplitude in the signal. A frequency sweep describes
many harmonic solves; it is not a time-history sine wave sampled at the sweep frequencies.

## How do I apply an impact load?

Use a time-domain force or pressure signal with the measured pulse shape. Preserve impulse
$\int F(t)\,dt$, peak convention, rise time, and application region. A single static peak force does
not reproduce dynamic amplification, while an unrealistically sharp sample transition introduces
high-frequency content that must be resolved by the mesh and time integrator.

## How do I apply a torque or moment?

```fea
load shaft_torque {
    moment on geometry.shaft.region.end_face = [0, 0, 250] N*m
}
```

`moment` preserves the resultant moment during projection. Confirm the frame, sign convention, and
whether a pure moment is physically transferred by the selected fixture. A force offset from an axis
and a pure applied moment are different load models.

## How do I apply combined force and torque?

Declare a force and a moment as separate named loads on the compatible attachment target and include
both in one load case. This preserves each resultant and makes their origins reviewable:

```fea
load shaft_thrust {
    force on geometry.shaft.region.end_face = [0, 0, 8] kN
}

load shaft_drive_torque {
    moment on geometry.shaft.region.end_face = [0, 0, 250] N*m
}

load_case drive {
    include load.shaft_thrust
    include load.shaft_drive_torque
}
```

## How do I apply traction to a surface?

```fea
load shear_traction {
    traction on geometry.panel.region.loaded_face = [2e6, 0, 0] Pa
}
```

Traction is force per area and preserves local intensity. Its integrated resultant changes with
selected area. Use it for known distributed shear/normal vectors; use pressure for a scalar load
normal to the current/reference surface according to the declared kinematics.

## How do I apply pressure to a structural surface?

For a constant pressure, use the block form or `pressure on`:

```fea
load internal_pressure {
    structural.pressure {
        target = geometry.vessel.region.inner_wall
        value = 2 MPa
    }
}
```

For a signal-driven pressure use `pressure on ...` or an explicit `pressure` excitation. Pressure
acts along the resolved surface normal. Verify normal orientation and whether `fixed_frame` or
`follower` kinematics matches the intended nonlinear formulation.

## How do I apply wind or aerodynamic pressure without running CFD?

Apply measured or code-derived pressure/traction to named exterior regions and document the source,
sign, spatial distribution, and load combination. Uniform `structural.pressure` is suitable only
when the engineering approximation is uniform. If pressure varies spatially, use an admitted field
mapping; do not replace it with one unexplained average. This is a structural load model, not a CFD
solution.

## How do I map pressure from a fluid result onto a structure?

Use a typed fluid-structure interface so topology mapping, traction conservation, time/frequency
sampling, and provenance are retained. Copying nodal values between unrelated meshes outside the
interface loses the conservation evidence needed to trust the load transfer.

## How do I apply gravity or another body force?

```fea
load vertical_body_force {
    body_force on geometry.bracket.region.body = [0, -77.0, 0] kN/m^3
}
```

`body_force` carries force per volume and targets solid regions. For gravity, the density-
dependent value is $\mathbf b=\rho\mathbf g$; if density varies by material region, author the
appropriate typed gravity/body-force model rather than using one averaged density.

## How do I apply one body-force density to the whole model?

`whole_model` is supported only by the explicit excitation form, not by
`body_force on whole_model = ...`. Use a vector signal with an explicit frame:

```fea
signal uniform_gravity_density : body_force_density over constant {
    value = [0, -77.0, 0] kN/m^3
    frame = global
}

excitation uniform_gravity {
    body_force {
        target = whole_model
        signal = signal.uniform_gravity_density
        kinematics = fixed_frame
    }
}

load_case gravity_case {
    include excitation.uniform_gravity
}
```

This is physically correct only when the same force density applies to every solid. For actual
gravity in a multi-material model, use region-specific $\rho_r\mathbf g$ values until a typed
density-aware gravity action is available.

## How do I apply self-weight to a multi-material assembly?

Self-weight is $\rho_r\mathbf g$ in each material region $r$. Use a gravity/body-force realization
that reads the assigned material density, or declare region-specific body-force densities. A single
average value preserves neither local stress nor total weight when densities differ. Verify
$\int_\Omega \rho\mathbf g\,d\Omega$ against the expected assembly weight.

## How do I apply inertial acceleration to the whole model?

For a known nonrotating frame acceleration $\mathbf a$, the equivalent body force is
$\mathbf b=-\rho\mathbf a$. Prefer a typed inertial/base-motion contract when dynamic relative
motion matters. A body-force approximation is appropriate only when its frame, density source, and
quasi-static assumption are explicit.

## When should I use `pressure` versus `structural.pressure`?

Use either one for a pressure that does not vary. The `structural.pressure` block, with `target`
and `value`, and the direct `pressure on region = value` form lower to the same pressure load, with
the load id `load.<name>`. Both join the model's default load case. A model that declares a
`load_case` must include either form with `include load.<name>`. Use an explicit `excitation` for
varying signals, direction or kinematics metadata, and step or case activation.

## What does a static run report about its loads?

A static structural run publishes a load balance for each static step. `runmat run --json` prints
it under `load_balance`, and the step's results summary carries it as `structural_load_balance`:

| Field | Meaning |
| --- | --- |
| `loads[].net_force_n` | Net force of the load over its selection, in N. For a pressure, the integral of the pressure over the loaded faces; positive pressure pushes into the surface. |
| `loads[].integrated_magnitude_n` | `|p| A` for a pressure, `|t| A` for a traction, and the net force magnitude for other loads, in N. |
| `loads[].loaded_area_m2` | Loaded area of a pressure or traction, in m². |
| `loads[].face_count`, `loads[].node_count` | Boundary faces and mesh nodes the load's selection resolved to. |
| `supports[].constraint_id` | Name of the constraint, or of a connector that holds the structure to ground: `isotropic_ground_spring` or `surface_normal_foundation`. Constraints come first. |
| `supports[].reaction_force_n` | Force the constraint or connector exerts on the structure, in N. |
| `supports[].face_count`, `supports[].node_count` | Faces and nodes the support's selection resolved to. |
| `applied_force_n`, `reaction_force_n` | Sums over all loads and all supports. |
| `residual_force_n` | `applied_force_n + reaction_force_n`. A balanced solve has a residual near zero. |
| `relative_residual` | Magnitude of `residual_force_n` divided by the largest of three forces: the magnitude of `applied_force_n`, the magnitude of `reaction_force_n`, and the force of the support that carries the most. The last one counts when a study applies only a moment or a displacement, because its forces add up to zero. If one constraint holds the structure at several places and even its own forces cancel, as for a part clamped at both ends and heated, the divisor is the force that constraint carries each way. |

An `axial_spring` or `axial_dashpot` pulls on two points of the structure with equal and opposite
forces. It adds nothing to the balance and is not listed under `supports`.

A run fails instead of reporting an unloaded result in these cases:

- A load written with a nonzero value integrates to zero over its selection. The error names the
  load and its region.
- No load, prescribed displacement or thermal strain reaches the structure in a static step: its
  assembled load vector and its solution are zero everywhere. A load written explicitly as zero is
  the exception. A fully restrained body under thermal strain solves to zero displacement with a
  nonzero load and does not fail.
- An output's `over` region, or a load or support target, resolves to no mesh entities. The error
  names the output, load or support.

## How do I model a bearing load on a hole?

If only the resultant is known, apply `force` to a named bore-face region and let the admitted
projection preserve the total force. If the bearing-pressure distribution is known, apply traction
or pressure over the physically loaded arc instead. Do not select the full cylindrical face when
only one side carries compression: define the loaded patch in CAD or as an explicit governed region.

```fea
load pin_resultant {
    force on geometry.bracket.region.loaded_bore_patch = [0, -12, 0] kN
}
```

Review the resolved force and moment about the hole axis. A uniform full-bore pressure can cancel
its own resultant and is not equivalent to a pin bearing load.

## How do I apply hydrostatic pressure?

Hydrostatic pressure varies with position,
$p(\mathbf x)=p_0+\rho g\max(0,h-z)$. The current `.fea` load grammar has constant, time,
frequency, and study-parameter signals, but no spatial pressure-field declaration. Partitioning a
wall into named bands and applying a documented piecewise-constant pressure is an explicit
approximation; otherwise this load is not yet first class. A constant `structural.pressure` is valid
only when the variation is negligible. Retain density, gravity, free-surface elevation, pressure
datum, band areas, and the integrated force and moment used to qualify the approximation.

## How do I apply a follower pressure in a nonlinear analysis?

Use an explicit pressure excitation with follower kinematics, not a constant direct load whose
direction remains in the reference frame. Follower pressure updates $-p\mathbf n$ with the deformed
surface and contributes the appropriate load stiffness only when the nonlinear formulation admits
it. The analysis must reject follower kinematics for a formulation that cannot assemble that term.

## How do I model centrifugal loading from a spinning rotor?

For constant angular speed, the continuum source is
$\mathbf b=\rho\,\boldsymbol\omega\times(\boldsymbol\omega\times\mathbf r)$.
The current source language has no spatial body-force-field declaration. Such a contract must carry
axis, origin, frame, density source, and angular speed. A uniform `body_force` vector is not
centrifugal loading; use it only for a separately justified reduced model.
For prestressed modal or harmonic response, solve the rotational preload first and consume its
retained structural state in the downstream procedure.

## How do I model an unbalanced rotating mass?

An imbalance $m_e e$ rotating at angular speed $\omega$ produces force amplitude
$F=m_e e\omega^2$ with two quadrature components. Use a harmonic force excitation with the correct
phase relationship and attachment point, or a rotor-dynamics formulation that owns the rotating
frame. A static centrifugal body force represents mean rotational stress, not synchronous imbalance.

## How do I apply base acceleration or earthquake motion?

Use `structural.prescribed_motion` on the support region with a typed acceleration signal. This is a
kinematic constraint, not a body-force load. Modal response-spectrum and random-response procedures
consume their dedicated spectrum/PSD inputs; do not convert those inputs into an arbitrary force
history. See [structural constraints](../constraints/structural#how-do-i-prescribe-base-acceleration-or-support-motion)
and [structural analysis](../physics/structural).

## How do I represent bolt preload?

The `structural preload` procedure carries a solved prestress state forward, but this page's
closed load set does not currently declare a first-class bolt-section pretension object. Do not
replace it with an unexplained nodal force or thermal trick. Model a physically justified contact,
interference, pressure, or applied-force setup only when it represents the assembly process, and
retain the resulting preload state. A dedicated bolt pretension contract should be added before
claiming section-cut preload semantics.

## How do I apply thermal expansion as a structural load?

Thermal strain is a constitutive input,
$\boldsymbol\varepsilon_{th}=\boldsymbol\alpha(T-T_{ref})$, not a surface force. Assign thermal
expansion properties by material region and transfer a temperature field through a thermomechanical
procedure. Converting temperature change into an arbitrary nodal force is valid only for a separately
derived reduced model and should not be presented as continuum thermal expansion.

## How do I combine dead, live, pressure, and accidental load cases?

Name each physical load once, build explicit `load_case` declarations, and use study inputs/sweeps
for factors or alternatives. Keep design-code combination factors separate from raw physical loads
so evidence can report both. Do not duplicate a pressure or force under several names merely to
change its factor.

## Why do reactions not balance the applied force?

Check dynamic inertia, contact/interface forces, body-load volume, omitted model fractions,
reference-point moments, and projection evidence before treating it as solver error. In static
equilibrium, resolved external resultants and reactions should balance within tolerance. In a
transient solve, the balance also contains mass times acceleration and damping forces.

## Why is a concentrated load causing a stress singularity?

A point force, sharp re-entrant corner, or abrupt constraint can produce a nonconvergent local
stress. Model the real contact/loaded area or coupling when it is known, and assess converged
resultants or stresses away from the singularity. Mesh refinement alone cannot make an ideal
continuum singularity finite.

## What should I inspect after applying structural loads?

Inspect resolved target topology and measure, projected force and moment error, pressure/traction
normal, active load case and step, material-weight total for body loads, and global reaction balance.
For signal-driven loads, verify domain coverage, interpolation, extrapolation, amplitude convention,
and frame/follower kinematics.

A vector-valued direct load carries its magnitude and direction in one typed value. An explicit
excitation may instead name a scalar signal and a normalized `global([x,y,z])` direction. Force and
moment projection preserve resultants; traction and pressure preserve intensity. Follower
kinematics are available only where the formulation can update direction with deformation.

Group alternatives or combinations explicitly:

```fea
load vessel_pressure_excitation {
    pressure on geometry.vessel.region.inner_wall = 2 MPa
}

load_case operating {
    include load.bearing_force
    include load.vessel_pressure_excitation
}
```

Use the direct `pressure` action when pressure must belong to a `load_case`. A
`structural.pressure` block is a natural boundary and cannot be referenced by that case syntax.

Check the resolved resultant, moment, target area/volume, sign convention, active analysis steps,
and reaction balance.

## How do I model snow, occupancy, or other area design loads?

Convert the design action into the physical pressure or traction acting on the modeled surface,
including tributary-area and direction conventions. Use `structural.pressure` for a constant normal
intensity or `traction` for a vector intensity:

```fea
load roof_snow {
    structural.pressure {
        target = geometry.roof.region.loaded_panels
        value = 1.2 kPa
    }
}
```

Do not enter a total building force as pascals or apply the full area load to every repeated panel.
For code combinations, keep the characteristic load and combination factor separately traceable.

## How do I apply a load in a local coordinate system?

Direct vector loads are global. The `direction = global([x, y, z])` expression also accepts only a
finite unit vector in the global frame. For a supported non-global vector signal, put the frame on
the signal and omit `direction` from the excitation:

```fea
signal bearing_traction : traction over constant {
    value = [2 MPa, 0 MPa, 0 MPa]
    frame = boundary_normal_tangent
}

excitation bearing_patch {
    traction {
        target = geometry.bracket.region.bearing_patch
        signal = signal.bearing_traction
        kinematics = fixed_frame
    }
}
```

The accepted signal frames are `global`, `material`, `element`, and
`boundary_normal_tangent`; admission still depends on the target and formulation providing that
frame. There is no arbitrary named-coordinate-system reference in the current excitation syntax.
Review the transformed vector and resultant in global coordinates before interpreting reactions.

## How do I model a line load on a beam or edge?

Use a compatible edge or beam target and the load kind whose dimensions match the known quantity. A
resultant `force` preserves total newtons over the selected edge; a distributed line load requires a
force-per-length contract. Do not enter `N/m` into `traction`, which is force per area. When no
first-class line-intensity kind is admitted, use resolved beam loads or a justified resultant rather
than silently changing dimensions.

## How do I confirm structural load mesh convergence?

Track both the load invariant and the response. Across refinements, compare resolved target measure,
integrated force and moment, reaction balance, displacement and energy norms, and stresses away from
singular load/support edges. A resultant load should retain total force while its nodal vector
changes; a pressure should retain intensity while its total follows the admitted area. If either
invariant drifts, the projection or region selection changed and the response comparison is not a
clean convergence study.

## How do I load a pressure vessel correctly?

Apply `structural.pressure` to every wetted face. A positive pressure pushes into the face it loads,
so internal pressure is a positive value on the wetted faces. A cut model also needs the axial
resultant that the omitted end cap would have carried. For a closed circular vessel with internal
pressure $p$ and internal radius $r_i$, that resultant is $F_z=p\pi r_i^2$, directed out of the
vessel along its axis at the cut end. Apply it through a physically justified end-face traction,
coupling, or modeled end cap; pressure on the cylindrical wall alone produces hoop loading but omits
the closed-end load path.

The example below is a vessel with $r_i = 0.2$ m and $p = 2.5$ MPa whose cut end faces $+z$, so the
end-cap force is $+p\pi r_i^2 = 314159$ N along $z$:

```fea
load internal_pressure {
    structural.pressure {
        target = geometry.vessel.region.wetted_faces
        value = 2.5 MPa
    }
}

load omitted_end_cap {
    force on geometry.vessel.region.cut_end = [0, 0, 314159] N
}
```

For a symmetry sector, scale only resultants applied to the cut representation; pressure remains an
intensity. Check integrated pressure force, end-cap force, reactions, membrane stress away from
discontinuities, and sensitivity to end-condition idealization.

## How do I apply a harmonic load with amplitude and phase?

Represent each independently phased component with its own frequency-domain signal. The structural
harmonic procedure consumes complex forcing; a real scalar without an explicit convention means
zero phase, not an unknown phase. Do not replace two out-of-phase shakers with the algebraic sum of
their amplitudes.

```fea
signal shaker_a : force over frequency {
    samples = [
        { at = 100 Hz, value = { real = 100 N, imaginary = 0 N } },
        { at = 500 Hz, value = { real = 100 N, imaginary = 0 N } },
    ]
    interpolation = linear
    extrapolation = reject
}

excitation shaker_a_drive {
    force {
        target = geometry.bracket.region.shaker_a
        signal = signal.shaker_a
        direction = global([0, 0, 1])
        kinematics = fixed_frame
    }
}
```

Use a second signal for the second phase. Inspect complex reaction balance and phase at response
probes; magnitude alone cannot reveal a reversed phase or coordinate axis.

## How do I verify a complete static load path?

For a static test case, retain four independent checks:

1. integrate every projected force, traction, pressure, and body source about one stated origin;
2. compare those totals with support reactions in the same frame;
3. compare external work $\mathbf f^{\mathsf T}\mathbf u$ with twice the linear strain energy;
4. repeat after mesh refinement while keeping persistent region identities fixed.

For a linear static solve without omitted interface loads, the force residual
$\lVert\mathbf F_{ext}+\mathbf R\rVert$ and moment residual about the chosen origin should meet the
study tolerance. A balanced force with an unbalanced moment usually indicates an offset load,
missing rotational reaction, or an incorrect pressure patch. A converged contour without these
balances is not load verification.

## How do I run a base-shake, response-spectrum, or random-vibration study?

These inputs act through the constrained support, not as equivalent point forces:

- For a time-history base shake, use `structural.prescribed_motion` with an acceleration signal.
- For modal response spectrum, supply the spectrum and direction to the response-spectrum procedure;
  retain modal participation, missing-mass, and combination evidence.
- For random response, supply the admitted acceleration or force PSD and its normalization; retain
  frequency integration and modal truncation evidence.

A PSD has squared quantity per hertz (for example $(m/s^2)^2/Hz$); an SRS or response spectrum is a
peak response versus natural frequency and damping. They are not interchangeable load tables. See
[structural studies](../physics/structural) for the procedure declarations and use this page for the
underlying force, pressure, and support-motion semantics.

## How do I load a hole, pin, clevis, or lug without creating a point singularity?

Prefer resolved contact when the pressure distribution matters. For a reduced model, distribute the
known resultant over the bearing arc or couple the hole surface to a reference point and load that
point. Preserve both force and moment about the chosen reference. A uniform pressure over the full
cylindrical hole generally creates the wrong direction and may cancel its own resultant.

Archive the selected arc, reference point, coupling weights, integrated force/moment, and stress
exclusion distance. Compare the reduced representation with a contact model when local bearing,
fretting, or peak stress drives the decision.

Further reading: [structural constraints](../constraints/structural) and
[structural studies](../physics/structural).

## Read next

- [Thermal loads](./thermal.md)
- [Electromagnetic loads](./electromagnetic.md)
