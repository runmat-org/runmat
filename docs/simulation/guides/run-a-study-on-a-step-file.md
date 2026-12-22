---
description: "Load a STEP file into a study: import it into a part, name the faces the study loads and supports, mesh, pick the physics, write and run the study, and read the results. A worked example builds the fluid volume for an internal flow study."
keywords: [STEP, STEP file, import STEP, simulate STEP, Edit as part, design_import, named faces, regions, unnamed faces, fluid volume, internal flow, pressure drop]
doc_type: guide
family: [structural, thermal, fluid]
---
# Run a study on a STEP file

A study reads a STEP file in one of two ways:

- **Directly**, with `file = "./housing.step"` in the study's `geometry`. Use this when the file
  already names every face and body that the study loads, supports or assigns a material to.
  [Engineering source and CAD selections](../geometry.md#engineering-source-and-cad-selections)
  describes this form.
- **Through a part**, a `.part` file that imports the STEP file. Use this when the file leaves
  faces unnamed, which is common, or when the study needs geometry the file does not hold, such as
  the fluid inside a set of passages.

This guide takes the second path:

1. Import the STEP file into a part.
2. Name the faces and bodies the study uses.
3. Write the materials into a `.module`, with their source.
4. Pick the physics and write the study: geometry, mesh, model and analysis.
5. Run the study and read the results.

The agent follows the same steps. Ask it to "set up a linear static study of housing.step" and it
imports the file, asks which faces carry the loads and supports, and asks for the material and the
source of its properties.

## Import the STEP file into a part

A part holds the STEP geometry through an `import` feature. The feature reads the file in place and
pins its content by digest ([Features](/docs/mcad/part/features)). The STEP file stays as it is, and
every later step adds a region or a feature to the part.

There are three ways to write the part:

- **In RunMat Desktop**, open the STEP file and click **Edit as part** in the STEP viewer. It opens
  the part that already imports the file, or writes a new part beside the file, named after it, and
  opens that.
- **With the agent**, `design_import` writes the same part.
- **By hand**, write the `import` feature yourself:

```part fragment
part housing {
    feature step = import(source = "housing.step", digest = sha256_9f2c4e81)
    output housing = { body = feature.step.body }
}
```

The `output` gives the imported body a name. A study selects the body by that name, here
`housing`, to assign its material.

## Name the faces the study uses

A study selects faces only by the names the geometry carries. Name each face the study loads,
supports or reads a result on with a `region` in the part:

```part fragment
region mounting : face = { select = [feature.step.face("Mount A"), feature.step.face("Mount B")], expect = one_or_more }
region load_pad : face = { select = [feature.step.face("Load pad")], expect = exactly_one }
```

`feature.step.face("Load pad")` selects a face by the name the STEP file gives it. Many STEP files
leave faces unnamed. To name one, run **Simulate › Region** in the part editor, give the region a
name, pick the faces in the viewport and choose how many the region expects. The command writes
the `region` line. [Regions](/docs/mcad/part/regions-and-publish#regions) lists the region fields,
and [Names and selectors](/docs/eml/names-and-selectors#regions) lists the selection forms.

`expect` makes `runmat check` stop with a located message when a later edit removes a face or
splits it in two.

## Write the materials into a module

The install includes no material data. Write each material into a `.module` in your project, take
its values from a source you trust, and cite that source in a comment beside the values. The study
imports the material like any other declaration:

```module file=housing.materials.module
// Aluminum 6061-T6.
// Source: ASM Aerospace Specification Metals, Aluminum 6061-T6 data sheet (ASM Material Data
// Sheet). Physical properties: density 2.7 g/cc. Mechanical properties: modulus of elasticity
// 68.9 GPa, Poisson's ratio 0.33.
material aluminum_6061 = {
    mass_density = 2700 kg/m^3
    elastic = {
        youngs_modulus = 68.9 GPa
        poisson_ratio = 0.33
    }
    source = "ASM Aerospace Specification Metals, Aluminum 6061-T6 data sheet: density, modulus of elasticity, Poisson's ratio"
}
```

`runmat check` checks each property name and each value's unit. It cannot check the number
against the source, so cite the source exactly enough for a reviewer to find the value. The agent
drafts the module from a source you give it, or one it finds with its web research tools, and shows
you the draft to keep or edit. [Materials](../materials.md) lists the properties each physics
family reads.

## Pick the physics and write the study

The study imports the part and names it in the geometry's `design` field. Its regions select the
names the part declares:

```fea fragment
import { housing } from "./housing.part"
import { aluminum_6061 } from "./housing.materials.module"

geometry housing {
    design = housing
    region body : solid { select name "housing"; expect exactly_one }
    region mounting : face { select name "mounting"; expect one_or_more }
    region load_pad : face { select name "load_pad"; expect exactly_one }
}

mesh housing on geometry.housing {
    tetrahedra { order = quadratic }
}

model service {
    assign material.aluminum_6061 to geometry.housing.region.body
    constraint mounts {
        structural.fixed { target = geometry.housing.region.mounting }
    }
    load pad {
        traction on geometry.housing.region.load_pad = [0, 0, -2000000] Pa
    }
}

study housing_static {
    geometry = geometry.housing
    mesh = mesh.housing
    model = model.service
    analysis static { structural static {} }
    output displacement = analysis.static.field.node.displacement
    output von_mises = analysis.static.field.element.von_mises_stress
}
```

The physics sets the material properties, the loads and supports, and the analysis. The guides
work each one through:

| To find | Analysis | Guide |
| --- | --- | --- |
| Stress and deflection under load | `structural static` | [Linear static](./linear-static.md) |
| Natural frequencies and mode shapes | `structural modal` | [Modal analysis](./modal-analysis.md) |
| Temperature and heat flux | `thermal steady` | [Steady heat transfer](./steady-heat-transfer.md) |
| Stress from a temperature change | `thermomechanical steady` | [Thermal stress](./thermal-stress.md) |
| Pressure drop and velocity in passages | `fluid steady` | [Internal flow](#internal-flow-build-the-fluid-volume), below |

Mesh settings, such as the element order, target size and local refinement, are on the
[Meshing](../meshing.md) page. The [mesh refinement guide](./mesh-refinement.md) shows how to check
that a result no longer changes as the mesh gets finer.

## Run the study and read the results

From the project folder:

```sh
runmat check housing_static.fea
runmat run housing_static.fea
```

`runmat check` regenerates the part, resolves every `select name` against it and checks units and
references, in seconds. A name the part does not carry is a check error that lists the names it
does carry. `runmat run` meshes, solves and publishes the outputs. In RunMat Desktop the same study
runs from the editor, and the published fields open in the 3D viewer. In `.m` code,
`fea.results(runId)` loads the run ([Read results in `.m` code](../get-started.md#read-results-in-m-code)).

## Internal flow: build the fluid volume

**Preview:** `fluid_volume` remains a preview feature in 0.7.7, and steady flow studies on large
assemblies are not ready yet. They land in a following 0.7.x release.

A STEP assembly holds the solids. The fluid in its passages fills the cavity between them, and the
file has no body for it. In the part, you cap the openings, extract the fluid volume, name its ports
and walls, and run a steady flow study on it. This example is a manifold block with two fittings.
Water flows in through one fitting and out through the other, and the study gives the pressure drop
between the ports and the velocity field in the passages.

Ask the agent to "find the pressure drop through manifold.step with water at 40 °C" and it asks for
the flow rate, the outlet pressure and the source of the water's properties.

### Cap each opening

Each port where the fluid enters or leaves the assembly is an opening in the solids. In the
manifold, the ports are the open ends of the two fittings. Close each one with a sheet so the
passages form a closed cavity:

- For a flat port, sketch the opening's outline on the port's plane and fill it with
  `surface.planar(profile = sketch.<name>)`.
- For a port whose rim does not lie in one plane, pick the rim's edges and patch them with
  `surface.fill(boundary = [...])`.

```part fragment
feature cap_a = surface.planar(profile = sketch.port_a)
feature cap_b = surface.fill(boundary = [edges_between(feature.manifold.face("Fitting B end"), feature.manifold.face("Fitting B bore"))])
```

Here `sketch.port_a` traces the opening at the end of fitting A, and fitting B's rim is the edge
where two faces the STEP file names meet. Pick the rim edges in the editor when the file leaves
the faces unnamed.

The caps become the inlet and outlet faces of the fluid volume, so place each one where the
boundary condition belongs: at the port face, or at the far end of a connecting pipe when the study
should include the pipe.

### Extract the fluid volume

The `fluid_volume` feature [not yet in the current release](pending:geometry.fluid-volume) takes
the solids and the caps and extracts the cavity that they enclose as a solid body. The feature
splits the solids' faces and the caps into closed cells and keeps the cell that lies outside every
solid and inside the caps. The solids stay as they are and the caps are used up. Each cap's face on
the body is a port, named in cap order, and the body's other faces are its wetted walls:

```part fragment
feature coolant = fluid_volume(bodies = [feature.manifold.body], caps = [feature.cap_a.body, feature.cap_b.body], ports = [port_A, port_B])
output coolant = { body = feature.coolant.body }
```

Without `ports`, the ports are `port_A`, `port_B` and so on in cap order. When the solids enclose
more than one cavity, add `seed = point(x, y, z)`, a point inside the one to keep. The output makes
the body a cell region a study selects by the name `coolant`. When the part has no other output, it
exports only the fluid body. The [Features](/docs/mcad/part/features#fluid-volumes) reference lists
the arguments.

When the extraction fails, the message names the cause. `fluid volume leaks` gives the center and
width of each opening that no cap closes. A cap whose edge lies off the walls, or that passes through
a solid, is named with the place where it misses.

### Name the ports and the wetted walls

Declare three face regions in the part, each limited to the fluid body:

```part fragment
region port_A : face = { select = [feature.coolant.face.port(port_A)], expect = exactly_one, body = feature.coolant.body }
region port_B : face = { select = [feature.coolant.face.port(port_B)], expect = exactly_one, body = feature.coolant.body }
region wetted_walls : face = { select = [feature.coolant.face.wetted], expect = one_or_more, body = feature.coolant.body }
```

In the part editor, **Simulate › Fluid volume** writes the feature, the output and these three
regions together, and reports the volume.

### Write the fluid into a module

For a liquid, take the properties at the operating temperature from the supplier's datasheet or a
reference table. This example uses water at 40 °C and atmospheric pressure, from the isobaric
property table for water in the NIST Chemistry WebBook (NIST Standard Reference Database Number 69,
Thermophysical Properties of Fluid Systems), computed at 0.101325 MPa. The 40 °C row gives the
density and the viscosity:

```module file=water.module
// Water at 40 C and 0.101325 MPa.
// Source: NIST Chemistry WebBook, NIST Standard Reference Database Number 69, Thermophysical
// Properties of Fluid Systems: water, isobaric data at 0.101325 MPa. 40 C row: density
// 992.22 kg/m3, viscosity 0.00065273 Pa s.
material water_40c = {
    mass_density = 992.22 kg/m^3
    fluid = {
        law = incompressible_newtonian
        dynamic_viscosity = 0.00065273 Pa*s
    }
    source = "NIST Chemistry WebBook, SRD 69, water, isobaric data at 0.101325 MPa: 40 C row, density and viscosity"
}
```

The `source` field carries the citation with the material, and the comment above it gives the full
reference: the document, the table, the conditions and the row.

The material holds constant properties at one temperature. Use the fluid's mean temperature in
the passages. The viscosity of water falls from 1.0016 mPa·s at 20 °C to 0.46604 mPa·s at 60 °C
(same table). In laminar passages the pressure drop is proportional to viscosity, so the choice
of temperature changes the result by more than a factor of two over that range. A material record
that holds a property as a table against temperature is
[not yet in the current release](pending:material.temperature-tables).

### Write the flow study

The study reads the part as its geometry, assigns the water to the fluid body, and sets the flow
at the ports:

```fea pending=geometry.fluid-volume
import { manifold_flow } from "./manifold_flow.part"
import { water_40c as water } from "./water.module"

geometry manifold {
    design = manifold_flow
    region coolant : cell { select name "coolant"; expect exactly_one }
    region port_A : face { select name "port_A"; expect exactly_one }
    region port_B : face { select name "port_B"; expect exactly_one }
    region wetted_walls : face { select name "wetted_walls"; expect one_or_more }
}

mesh manifold on geometry.manifold {
    tetrahedra { order = linear }
}

model water_flow {
    assign material.water to geometry.manifold.region.coolant
    load inlet {
        mass_flow on geometry.manifold.region.port_A = 0.02 kg/s
    }
    constraint walls { fluid.no_slip_wall { target = geometry.manifold.region.wetted_walls } }
    load outlet {
        fluid.outlet_pressure { target = geometry.manifold.region.port_B; value = 0 Pa }
    }
}

study manifold_pressure_drop {
    geometry = geometry.manifold
    mesh = mesh.manifold
    model = model.water_flow
    analysis flow { fluid steady {} }
    output velocity = analysis.flow.field.cell.fluid_velocity
    output pressure = analysis.flow.field.cell.fluid_pressure
}
```

The outlet pressure is the reference, so the pressure at port_A is the pressure drop across the
manifold. The [fluid constraints](../constraints/fluid.md) and [fluid loads](../loads/fluid.md) pages
list the other inlet and wall conditions.

## Read next

- [Parts and assemblies as study geometry](../geometry.md#parts-and-assemblies)
- [Outputs, regions and published values](/docs/mcad/part/regions-and-publish)
- [Import and export](/docs/mcad/import-export)
- [Incompressible fluid materials](../language/reference/fluid-materials.md)
