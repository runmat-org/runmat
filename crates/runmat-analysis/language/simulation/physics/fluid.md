# Fluid flow

The fluid family describes incompressible velocity–pressure problems with typed inlet velocity,
mass flow, moving/no-slip/slip walls, pressure reference, outlet pressure, symmetry, periodicity, and
initial state. Geometry regions identify the fluid volume and exact boundary faces; inlet/outlet
meaning is never inferred from face normals or names.

`runmat run` executes steady and transient incompressible laminar flow from a `.fea` study. The
canonical numerical route is a cell-centred finite-volume discretization on tetrahedral cells:
conservative face fluxes, Rhie–Chow pressure–velocity coupling with nonorthogonal correction,
linear-upwind convection and the full Newtonian stress. Transient flow advances with backward
Euler over the authored time grid, every interval converged to the same physical acceptance as a
steady solve. Every run checks momentum and continuity cell by cell and publishes velocity,
pressure, vorticity, face flux, the shear stress on every face (the wall shear stress on walls),
and the mass and momentum balance of every authored boundary.

The same flow solver drives the coupled [conjugate heat transfer](./conjugate-heat-transfer) and
[fluid–structure interaction](./fluid-structure-interaction) analyses.

## What fluid equations does the contract target?

The continuum incompressible problem is

$$
\rho\left(\frac{\partial\mathbf u}{\partial t}
+\mathbf u\cdot\nabla\mathbf u\right)
=-\nabla p+\nabla\!\cdot\boldsymbol\tau+\mathbf f,
\qquad \nabla\cdot\mathbf u=0,
$$

with Newtonian $\boldsymbol\tau=\mu(\nabla\mathbf u+\nabla\mathbf u^{\mathsf T})$ where that
constitutive model applies. A full discretization must satisfy momentum and continuity and report
mass-balance evidence.

The canonical operator uses owner-oriented face incidence, Newtonian viscous stresses and conservative
advective fluxes. Velocity and pressure are solved together: each Picard step linearizes
convection and viscosity at the current state and solves the whole momentum–continuity system
with flexible GMRES from the shared sparse layer, preconditioned by a SIMPLE block sweep
(momentum solves with ILU(0), the Rhie–Chow pressure Laplacian with smoothed-aggregation algebraic
multigrid). The number of Picard steps stays nearly constant as the mesh is refined. The solve
acts on current velocity and pressure fluctuations;
the pressure reference is retained separately, avoiding an absolute-pressure round trip. Acceptance
checks momentum, continuity, constitutive flux and local/global physical balance.

Continuity is checked cell by cell. Each cell's net face flux $|\sum_f q_f|$ is divided by
$\max\left(\sum_f |q_f|,\ Q_{in} V_c / V\right)$, where $Q_{in}$ is the volume flux entering
through the domain boundary, $V_c$ the cell volume and $V$ the domain volume. The largest ratio
over all cells must meet the physical tolerance. A cell that carries flux is measured against its
own flux. A near-stagnant cell, such as one in a closed manifold end, is measured against its
volume share of the inflow: its own flux there is near round-off, and no solve could meet a
relative tolerance against it. A domain without boundary inflow uses the cell's own flux alone.

Reduced channel/correlation operators still used by coupled paths are separate from this
canonical route. They do not establish 3D CFD, CHT or FSI qualification. Turbulent flow uses the
k–ω SST model described in [How do I model turbulent flow?](#how-do-i-model-turbulent-flow).

## Which fluid procedures are defined?

| Procedure | Required domain/state | Current numerical status |
| --- | --- | --- |
| `fluid steady` | Static velocity/pressure state | Canonical Tet4 finite volume; runs from `runmat run` |
| `fluid transient` | Time samples and compatible initial state | Canonical backward Euler; runs from `runmat run` |
| `fluid harmonic` | Frequency samples and complex state | Typed contract only; no realization |
| `fluid nonlinear` | Load-factor domain | Typed contract only; no realization |

The canonical route admits Tet4 cell geometry, exact resolved boundary authority and compatible
cell-owned fluid properties. It rejects uncovered boundaries, periodic pairs and invalid sources;
it does not infer an implicit channel. Slip walls and symmetry planes are impermeable and
shear-free: no flux crosses them and only the normal viscous stress acts on them.

## How do I describe a steady incompressible flow study?

```fea
model channel_flow {
    assign material.water to geometry.channel.region.fluid

    constraint inlet {
        fluid.velocity {
            target = geometry.channel.region.inlet
            value = [1 m/s, 0 m/s, 0 m/s]
        }
    }
    constraint walls {
        fluid.no_slip_wall { target = geometry.channel.region.walls }
    }
    load outlet {
        fluid.outlet_pressure {
            target = geometry.channel.region.outlet
            value = 0 Pa
        }
    }
}

study steady_channel {
    geometry = geometry.channel
    mesh = mesh.channel
    model = model.channel_flow
    analysis flow { fluid steady {} }
}
```

This is a steady authoring example; execution also requires admissible geometry,
resolved boundaries, resources and the step's accuracy evidence.
The material region must provide density and viscosity appropriate to the intended formulation.

## Should I specify inlet velocity or mass flow?

- `fluid.velocity` is an essential vector constraint.
- `inlet_velocity` is a signal-driven velocity excitation.
- `mass_flow` applies a total $\mathrm{kg/s}$ resultant and requires a projection consistent with
  boundary area and density.
- `fluid.outlet_pressure` is a natural pressure boundary.
- `fluid.pressure_reference` establishes a pressure datum.

Do not prescribe both a complete velocity and incompatible traction/pressure data on the same
boundary. A pressure reference fixes the gauge; it does not necessarily model an open outlet.

```fea
signal inlet_ramp : velocity over time {
    samples = [
        { at = 0 s, value = 0 m/s },
        { at = 0.5 s, value = 1 m/s },
    ]
    interpolation = linear
    extrapolation = reject
}

excitation startup {
    inlet_velocity {
        target = geometry.channel.region.inlet
        signal = signal.inlet_ramp
        direction = global([1, 0, 0])
        kinematics = fixed_frame
    }
}
```

## How do no-slip, slip, symmetry, moving-wall, and periodic conditions differ?

- `fluid.no_slip_wall` matches velocity to a stationary wall.
- `fluid.moving_wall` prescribes wall velocity.
- `fluid.slip_wall` blocks normal flow but permits tangential slip.
- `fluid.symmetry` enforces the symmetry-plane condition.
- `fluid.periodic` pairs mapped regions through an identity, translation, or rotation.
- `wall_motion` is a signal-driven wall excitation; FSI-transferred wall motion instead belongs to
  a declared fluid–structure interface.

Choosing slip to improve convergence changes wall shear and pressure drop. Choosing symmetry on a
plane that is not physically symmetric changes the admissible flow.

## How do I model turbulent flow?

Add a `turbulence` block to a steady fluid analysis
([not yet in the current release](pending:fluid.turbulence.k-omega-sst)):

```fea
analysis flow {
    fluid steady {
        turbulence {
            model = k_omega_sst
            inlet_intensity = 0.05
            inlet_hydraulic_diameter = 10 mm
        }
    }
}
```

Without the block, flow is laminar. With it, the solver solves the Reynolds-averaged momentum and
continuity equations with the Menter (2003) k–ω shear-stress transport (SST) model. The molecular
viscosity $\mu$ in the momentum stress becomes $\mu+\mu_t$, with the eddy viscosity

$$
\mu_t=\frac{\rho\,a_1 k}{\max(a_1\omega,\ S F_2)},\qquad a_1=0.31,
$$

where $k$ is the turbulent kinetic energy, $\omega$ the specific dissipation rate, $S$ the strain-rate
magnitude and $F_2$ the SST blending function. Each outer Newton step solves momentum and continuity
together, then solves the $k$ and $\omega$ transport equations with the updated velocity. The step is
converged when momentum and continuity meet the laminar acceptance rule (1e-8 relative) and the $k$
and $\omega$ residuals meet the same relative rule.

The transport equations are

$$
\nabla\cdot(\rho\mathbf u k)=\nabla\cdot[(\mu+\sigma_k\mu_t)\nabla k]+\tilde P_k-\beta^*\rho\omega k,
$$

$$
\nabla\cdot(\rho\mathbf u\omega)=\nabla\cdot[(\mu+\sigma_\omega\mu_t)\nabla\omega]
+\frac{\gamma\rho}{\mu_t}\tilde P_k-\beta\rho\omega^2
+2(1-F_1)\frac{\rho\sigma_{\omega2}}{\omega}\nabla k\cdot\nabla\omega,
$$

with production $\tilde P_k=\min(\mu_t S^2,\ 10\beta^*\rho k\omega)$. The constants $\sigma_k$,
$\sigma_\omega$, $\beta$ and $\gamma$ blend between the inner (k–ω) and outer (k–ε) sets through
$F_1$, which depends on the distance to the nearest wall. The solver computes that wall distance
from every no-slip and moving wall before the first step.

| Setting | Meaning | Default |
| --- | --- | --- |
| `model` | `k_omega_sst` | required |
| `inlet_intensity` | turbulence intensity $I$ at velocity and mass-flow inlets, a ratio in (0, 1) | 0.05 |
| `inlet_length_scale` | turbulence length scale $\ell$ at inlets | $0.07\,D_h$ |
| `inlet_hydraulic_diameter` | sets $\ell=0.07\,D_h$; give this or `inlet_length_scale`, not both | equivalent diameter $\sqrt{4A/\pi}$ of each inlet's area $A$ |

At an inlet with mean normal speed $U$, the solver sets $k=\tfrac32(UI)^2$ and
$\omega=\sqrt{k}/(C_\mu^{1/4}\ell)$ with $C_\mu=0.09$. Outlets take zero-gradient $k$ and $\omega$; where
the outlet backflow law admits inflow, the entering $k$ and $\omega$ take the inlet values.

**Wall treatment.** Walls use an automatic treatment, so the first cell can sit anywhere from the
viscous sublayer to the log layer ($y^+$ from about 1 to 100). The wall $\omega$ blends the
viscous-sublayer value $6\nu/(\beta_1 y^2)$ and the log-layer value $u_\tau/(\sqrt{\beta^*}\kappa y)$,
and the wall shear stress follows the same blend between the laminar and log-law forms. $k$ has zero
normal flux at walls. Each run reports the first-cell $y^+$ range on every wall region.

**Validation.** The model answers to three committed regression cases: fully developed pipe flow at
Re 5,000 to 50,000 against the Blasius and Petukhov friction factors (within 10 %), the Driver and
Seegmiller backward-facing step reattachment length $x_r/h=6.26$ (within 10 %), and the laminar
limit, where the Re 40 pipe with turbulence on matches the laminar result.

Turbulence applies to `fluid steady`. A `turbulence` block in `fluid transient` is rejected.

## How do I describe transient flow?

```fea
analysis startup {
    fluid transient {
        start_time = 0 s
        end_time = 5 s
        time_step = 0.01 s
    }
}
```

The time grid must resolve boundary-signal breakpoints and the relevant convective/viscous scales;
signal breakpoints are added to the authored grid. Initial velocity and pressure are typed initial
conditions; without them the flow starts from rest. Each backward-Euler interval is solved to the
study's physical tolerance. Every interval keeps its solve evidence; fields are kept where outputs
sample them, so memory follows the samples you ask for, not the number of time steps. Each kept
state recovers cold from its predecessor without solving again.

Field and scalar outputs report the final state. To follow a quantity through the transient,
sample it over time; histories publish at each sample and can be reduced over time:

```fea
output peak_pressure_history {
    value = sample(
        max(output.pressure, over = geometry.channel.region.fluid),
        over = time,
        at = [1 s, 2 s, 3 s, 4 s, 5 s],
    )
    retention = explicit_samples
    maximum_samples = 5
}
```

Sample times join the time grid. A sampled state's fields also publish beside the final ones as
`<field>.time.<n>`, counting samples from 1 in increasing time.

## Why is my pressure drop or mass balance wrong?

Check geometry units, cross-sectional area/hydraulic diameter, density and viscosity, inlet profile,
wall condition, outlet/reference pressure, Reynolds regime, developing length, and convergence of
both momentum and continuity. Require

$$
\left|\sum_{faces}\dot m\right|
\Big/\max\left(\sum_{inlets}|\dot m|,\epsilon\right)
$$

to meet the study tolerance. Also inspect the original cell momentum and face-flux constitutive
residuals and independently validate velocity, pressure and wall shear under refinement. A small
residual does not establish spatial accuracy.

Where flow enters at the same speed right up to a wall, the highest pressure in that corner rises
with every finer mesh. Use `pressure_drop` for the pressure loss instead of the highest pressure.

See [fluid constraints](../constraints/fluid), [fluid loads](../loads/fluid),
[conjugate heat transfer](./conjugate-heat-transfer),
[fluid–structure interaction](./fluid-structure-interaction), and [current status](../validation/status.md).

## Read next

- [Thermal stress](./thermomechanical.md)
- [Joule heating](./electrothermal.md)
