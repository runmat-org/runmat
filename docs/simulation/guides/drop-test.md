---
description: A worked drop test. A phone falls 1 m onto a rigid floor and lands on a corner. Set the height, orientation, contact and rate-dependent materials, run the impact, and read part accelerations, contact forces, stress and the energy balance.
keywords: [drop test, impact simulation, explicit dynamics, phone drop, corner drop, contact force, peak acceleration, strain rate, Cowper-Symonds, energy balance]
doc_type: guide
family: [structural]
examples: [phone-drop]
---
A drop test asks what a product goes through when it lands: how hard the floor pushes, how much each part inside is accelerated, where metal yields and how load passes from part to part. The event lasts about a millisecond, so the study follows it in time with contact, instead of applying an assumed load. This page works one drop in full, from the size of answer to expect to the results of the run.

## Example 1: A phone lands on its corner

A phone falls 1 m and lands on a corner. It has three parts: an aluminum mid-frame, a battery bonded to the floor of the frame's pocket, and a display module (cover glass and panel) bonded to the frame's rim.

**Given**

| Quantity | Value |
| --- | --- |
| Frame | aluminum, 150 × 72 × 7.6 mm, with a 6 mm deep pocket and 4 mm walls |
| Battery | one block, 90 × 58 × 4 mm |
| Display module | glass and display panel as one layer, 150 × 72 × 3 mm |
| Bonds | adhesive under the battery and round the rim, taken as rigid |
| Drop | 1 m from rest, onto a rigid floor, friction coefficient 0.3 |
| Orientation | the corner leads: down is (−0.70, −0.55, −0.45) in the phone's axes |

**Find**

1. The force on the floor and how long the contact lasts.
2. The peak acceleration of each part.
3. How much of the energy goes into yielding the frame.
4. The load the bonds carry.

## What to expect

A few hand calculations give the size of the answers and catch a wrong unit before the run does.

**Speed and energy.** Falling a height $h$ from rest gives the speed

$$
v = \sqrt{2gh} = \sqrt{2 \times 9.807 \times 1} = 4.43\ \text{m/s}.
$$

The phone's mass is 208 g, so it lands with 2.04 J.

**Force.** A phone that stopped dead would take the impulse $mv$ = 0.92 N·s from the floor. Over a contact of 0.5 ms that is a mean force of 1,840 N, and the peak of a rounded pulse is about 1.5 to 2 times the mean: 2,800 to 3,700 N. The real impulse is somewhat lower in a corner drop. The corner is not under the center of mass, so the phone turns and keeps part of its motion.

**Strain rate.** A corner that crushes by a millimeter at 4 m/s strains at the order of $10^3$ per second. Aluminum and steel are stronger at that rate than in a slow tensile test, so the material needs a rate-dependent law.

## How the solver follows an impact

The finite-element equations of motion are

$$
\mathbf M\,\ddot{\mathbf u} = \mathbf f_\text{gravity} + \mathbf f_\text{contact} - \mathbf f_\text{int}(\mathbf u).
$$

`structural impact` advances them with central differences. With a lumped (diagonal) mass matrix, each step computes the acceleration of every node from the current forces and moves the nodes, without solving an equation system:

$$
\dot{\mathbf u}^{\,n+1/2} = \dot{\mathbf u}^{\,n-1/2} + \Delta t\,\mathbf M^{-1}\mathbf f^{\,n}, \qquad
\mathbf u^{\,n+1} = \mathbf u^{\,n} + \Delta t\,\dot{\mathbf u}^{\,n+1/2}.
$$

The method is stable only while the step stays shorter than the time a stress wave takes to cross the smallest element. For aluminum the wave speed is about 5,000 m/s, so a 0.5 mm element allows about 0.1 µs, and a drop of 1 ms takes about 10,000 steps or more. The solver computes the step itself.

[Structural physics](../physics/structural.md#how-do-i-simulate-a-drop-or-an-impact) covers the elements, the contact method and the energy terms.

## Solution

Each block below is an excerpt of `phone-drop.fea`.

### Geometry

The parts are design files, placed by an assembly. The study uses the assembly and picks out its parts and bonded faces by name:

```fea source=phone-drop/phone-drop.fea
geometry phone {
    design = phone
    region frame : solid { select name "frame"; expect exactly_one }
    region battery : solid { select name "battery"; expect exactly_one }
    region cover : solid { select name "cover"; expect exactly_one }
    region pocket_floor : face { select name "pocket_floor"; expect exactly_one }
    region battery_underside : face { select name "battery_underside"; expect exactly_one }
    region rim : face { select name "rim"; expect exactly_one }
    region cover_underside : face { select name "cover_underside"; expect exactly_one }
}
```

Model the phone in any orientation. The drop turns the floor, so there is no need to rotate the assembly.

### Materials

An impact needs the density and the elastic constants of every part. Add a plastic law to the parts that may yield:

```module file=phone-drop/materials.module
/// 6061-T6 aluminum, with the rate dependence of aluminum alloys
material aluminum = {
    mass_density = 2700 kg/m^3
    elastic = { youngs_modulus = 69 GPa, poisson_ratio = 0.33 }
    plastic = {
        law = cowper_symonds
        yield_stress = 276 MPa
        isotropic_hardening_modulus = 640 MPa
        reference_strain_rate = 6500 Hz
        rate_exponent = 4
    }
}
```

`cowper_symonds` raises the yield stress with the plastic strain rate $\dot\varepsilon$ by the factor $1 + (\dot\varepsilon/D)^{1/q}$, where $D$ is `reference_strain_rate` and $q$ is `rate_exponent`. At 1,000 per second these values raise it by 63 %. Rates are written in Hz. [Rate-dependent plasticity](../language/reference/declarations.md#rate-dependent-plasticity) also covers `johnson_cook`, which adds softening by heat.

The battery is one block with the mass and stiffness of the cell, and the display module is elastic, with the stiffness of its glass.

### Bonds and contact

A `structural.tie` holds two faces together. `tolerance` is the widest gap it bridges:

```fea source=phone-drop/phone-drop.fea
    // Adhesive under the battery and round the display, taken as rigid bonds.
    constraint battery_adhesive {
        structural.tie {
            primary = geometry.phone.region.pocket_floor
            secondary = geometry.phone.region.battery_underside
            tolerance = 10 um
        }
    }
    constraint cover_adhesive {
        structural.tie {
            primary = geometry.phone.region.rim
            secondary = geometry.phone.region.cover_underside
            tolerance = 10 um
        }
    }
```

Parts that are not bonded to each other may collide. `part_contact` in the analysis turns that on for all of them, so there is no pair list to keep up to date. Here the battery and the display are each bonded to the frame, and contact between those two is watched.

### Mesh

```fea source=phone-drop/phone-drop.fea
mesh phone on geometry.phone {
    tetrahedra {
        order = quadratic
        target_size = 4 mm
        cells_across_gap = 1
        maximum_deviation = 0.2 mm
    }
}
```

Use `order = quadratic`: walls and covers bend during a drop, and linear tetrahedra are too stiff in bending. The smallest element sets the time step, so a tiny fillet or a sliver face makes the whole run slower. Remove details that carry no load before meshing.

### The drop

```fea source=phone-drop/phone-drop.fea
study phone_drop {
    geometry = geometry.phone
    mesh = mesh.phone
    model = model.phone
    analysis drop {
        structural impact {
            end_time = 1 ms
            output_interval = 0.02 ms
            drop {
                height = 1 m
                down = [-0.70, -0.55, -0.45]
                friction = 0.3
            }
            part_contact { friction = 0.2 }
        }
    }
    output displacement = analysis.drop.field.node.displacement
    output stress = analysis.drop.field.element.von_mises_stress
}
```

- `height` is the fall from rest. Write `speed` instead when the test states an impact speed.
- `down` is the direction of the fall in the phone's own axes. It sets the orientation: the floor is normal to it, and the phone starts with its lowest point touching the floor. `[0, 0, -1]` lands flat on the back, `[-1, 0, 0]` on the short edge, and a mix of all three on a corner.
- `end_time` is measured from first contact. Choose it to cover the contact and the first rebound; 1 to 3 ms suits a handheld product.
- `output_interval` sets how often results are stored. Forces and accelerations are means over each interval, so a short interval shows sharper peaks.

### Run

From the example folder:

```sh
runmat check phone-drop.fea
runmat run phone-drop.fea
```

`check` reports an unsupported load, a missing density or a face name that does not exist before anything is meshed. During the solve, Desktop shows the simulated time reached and the current step. Stopping the run ends it within a step and publishes no result.

The mesh has 52,000 elements and 92,000 nodes. The run takes 149,000 steps, and on a server with 16 cores the solve takes about 16 minutes. The solver uses every core. Added mass cuts that to 3 minutes; the [discussion](#discussion) shows how.

## Results

In Desktop, the run opens on the displacement at the last stored time. Pick another field, such as `von_mises` or `equivalent_plastic_strain`, and another of the 51 stored times above the field list. From the command line, `runmat run phone-drop.fea --json` prints the peaks below.

| Result | Value |
| --- | --- |
| Peak floor force | 3,400 N, at 0.28 ms |
| Contact with the floor | from 0 to 0.42 ms |
| Peak acceleration, frame | 1,600 g |
| Peak acceleration, display module | 1,780 g |
| Peak acceleration, battery | 1,920 g |
| Peak force in the battery's adhesive | 1,020 N |
| Peak force in the display's adhesive | 1,380 N |
| Energy spent on yielding the frame | 1.13 J of 2.04 J |
| Energy residual | 0.4 % of the energy put in |

The run also stores the history behind each peak. This script draws the floor force, the acceleration of each part and the energy terms against time. Replace `runId` with the results id of your run: in Desktop, open **Run details…** from the menu beside the field picker; `runmat run --json` prints it under `step_run_ids`.

```matlab
runId = "run_remote_...";
results = fea.results(runId, "IncludeFieldValues", true, "TransientSnapshotIndices", 1);
impact = results.transient_results.impact;
t = 1000 * impact.times_s;

figure;
plot(t, vecnorm(impact.floor_force_n, 2, 2));
xlabel("Time (ms)"); ylabel("Floor force (N)"); grid on;

figure; hold on;
for k = 1:numel(impact.bodies)
    part = impact.bodies{k};
    plot(t, vecnorm(part.acceleration_m_per_s2, 2, 2) / 9.80665, "DisplayName", part.name);
end
xlabel("Time (ms)"); ylabel("Acceleration (g)"); legend; grid on;

figure; hold on;
for term = ["kinetic", "elastic", "plastic", "friction", "residual"]
    plot(t, impact.energy.(term + "_j"), "DisplayName", term);
end
xlabel("Time (ms)"); ylabel("Energy (J)"); legend; grid on;
```

`impact.interfaces` holds the force through each adhesive and contact interface in the same form. The histories cover every stored time; `TransientSnapshotIndices` only keeps the script from loading all 51 sets of fields.

**Force.** The peak lies inside the range of the hand estimate. It still depends on the mesh: the [discussion](#discussion) repeats the drop on finer ones. The mean over the contact is 1,850 N: the floor's impulse along the fall is 0.78 N·s, somewhat less than $mv$, because the phone leaves the floor turning.

**Parts.** An acceleration here is that of a part's center of mass, averaged over each 0.02 ms output interval. The battery's peak comes 0.02 ms after the floor's, since the load reaches it through the frame. Multiply a part's mass by its acceleration to check a bond: 54.3 g at 1,920 g is 1,020 N, the force the battery's adhesive reports.

**Energy.** The corner of the frame yields and absorbs 55 % of the landing energy. Friction on the floor takes 0.22 J. When the phone leaves the floor, about 0.5 J remains as motion and 0.1 J as vibration. The solver computes every one of these terms separately, so their sum checks the run: a run whose residual passes 5 % stops with an error.

## Discussion

**What the model leaves out.** The floor is rigid, which is close to a drop on concrete or steel; a wooden or carpeted floor gives a lower force over a longer time. The bonds never fail, and the battery has no internal structure.

**Glass fracture is not predicted.** No material in this study cracks, so the run cannot say whether the glass survives. Glass strength depends on surface flaws, on the compressive layer left by strengthening and on the grains of the floor. Use the computed stress to compare two designs or two orientations: the one that puts less tension in the glass, in the same place, loads it less.

**Mesh.** A mesh of 4 mm elements is coarse for the corner that crushes, and a coarse corner is too stiff. The same drop on three meshes, each with 2 % added mass:

| Target size | Elements | Peak floor force | Frame | Display module | Battery | Yielding |
| --- | --- | --- | --- | --- | --- | --- |
| 4 mm | 52,000 | 3,420 N | 1,600 g | 1,760 g | 1,890 g | 1.14 J |
| 3 mm | 96,000 | 2,750 N | 1,280 g | 1,480 g | 1,560 g | 1.15 J |
| 2 mm | 342,000 | 2,970 N | 1,370 g | 1,500 g | 1,590 g | 1.20 J |

The 4 mm mesh gives forces and accelerations 15 to 24 % above the two finer ones. Between 3 mm and 2 mm the force changes by 8 % and the accelerations by 1 to 7 %. Use 4 mm to set up a study and 3 mm or less for numbers you report, and always compare two sizes. Peak stress at the struck corner keeps changing as elements shrink, because the first contact is at a point. The [mesh refinement guide](./mesh-refinement.md) shows how to judge the change.

**Speeding up a study.** `added_mass_limit = 0.02` lets the solver add up to 2 % of the phone's mass to its smallest elements, which lengthens the step. The result reports the mass added. For this phone the step grows from 6.7 to 37 ns and the solve takes 3 minutes. The peak floor force changes by 0.4 %, each part's peak acceleration by at most 1.3 % and the energy spent on yielding by 1 %. Compare one run with and without added mass before using it for a series.

## Try a change

**Problem 1.1.** Drop the phone flat on its back: `down = [0, 0, -1]`. Predict whether the peak floor force rises or falls.

*Answer.* It rises steeply, to about 54,000 N over the first 0.02 ms. The whole back meets the floor at once, so nothing crushes to soften the stop, and the frame does not yield. A real phone lands at a slight angle, which spreads the contact over a longer time. Tilt `down` by a degree or two for a realistic flat drop.

**Problem 1.2.** Drop from 1.5 m. The impact speed grows by $\sqrt{1.5}$, to 5.42 m/s, and the energy by 1.5. Compare the plastic energy in the frame.

*Answer.* With 2 % added mass, yielding takes 1.76 J instead of 1.14 J, 1.54 times as much. The peak floor force grows less, by a factor of 1.27, to 4,360 N, because the corner crushes further.

**Problem 1.3.** Add an assessment that limits the stress in the frame, so every run of the study reports a verdict. [Outputs](../language/reference/operations-and-output-queries.md) describes reductions over a region and over time.

## Next

- [Structural physics](../physics/structural.md#how-do-i-simulate-a-drop-or-an-impact): the method behind `structural impact`.
- [Impact fields](../language/reference/procedures.md#impact-fields): every member of the analysis.
- [Structural validation](../validation/structural.md): the solver against wave theory, Hertz contact and the Taylor bar.
