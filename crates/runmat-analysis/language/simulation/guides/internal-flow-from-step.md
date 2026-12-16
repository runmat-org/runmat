---
description: "Set up a steady coolant flow study through the passages of a STEP assembly: import it into a part, cap the openings, extract the fluid volume, name the ports and walls, and write the coolant's properties from a cited source."
keywords: [internal flow, coolant, pressure drop, STEP assembly, fluid volume, ethylene glycol, water, cooler, manifold, cold plate]
doc_type: guide
family: [fluid]
---
# Internal flow through a STEP assembly

This guide sets up a steady flow study of a coolant through the passages of an assembly that you
have as a STEP file, such as a cooler, a manifold or a cold plate. The study gives the pressure
drop between the ports and the velocity field in the passages.

A STEP assembly holds the solids. The coolant fills the cavity between them, and the file has no
body for it. You build that body in a `.part` file, name its faces, and run the study on the part:

1. Import the STEP file into a part.
2. Cap each opening of the passages.
3. Extract the fluid volume that the solids and the caps enclose.
4. Name the ports and the wetted walls.
5. Write the coolant's properties at its operating temperature into a `.module`, with their source.
6. Write the steady flow study.

The agent follows the same steps. Ask it to "set up a coolant flow study through cooler.step" and it
asks for the flow rate, the outlet pressure, the coolant, its temperature and the source of the
coolant's properties.

## Import the STEP file into a part

The part holds the imported body through an `import` feature, which reads the STEP file by its
digest ([Features](/docs/mcad/part/features)). In the agent, `design_import` writes the part from the
STEP file. Every later step adds a feature or a region to this part. The STEP file stays as it is.

## Cap each opening

Each port where coolant enters or leaves the assembly is an opening in the solids. Close each one
with a sheet so the passages form a closed cavity:

- For a flat port, sketch the opening's outline on the port's plane and fill it with
  `surface.planar(profile = sketch.<name>)`.
- For a port whose rim does not lie in one plane, pick the rim's edges and patch them with
  `surface.fill(boundary = [...])`.

```part fragment
feature cap_a = surface.planar(profile = sketch.port_a)
feature cap_b = surface.fill(boundary = [edges_between(feature.cooler.face("Outlet flange"), feature.cooler.face("Outlet bore"))])
```

Here `sketch.port_a` traces the inlet opening on its face, and the outlet's rim is the edge where
two faces the STEP file names meet. Pick the rim edges in the editor when the file leaves the faces
unnamed.

The caps become the inlet and outlet faces of the fluid volume, so place each one where the
boundary condition belongs: at the port face, or at the far end of a connecting pipe when the study
should include the pipe.

## Extract the fluid volume

The `fluid_volume` feature [not yet in the current release](pending:geometry.fluid-volume) takes
the solids and the caps and extracts the cavity that they enclose as a solid body. The feature splits the solids' faces and the caps into closed cells and keeps the cell
that lies outside every solid and inside the caps. The solids stay as they are and the caps are used
up. Each cap's face on the body is a port, named in cap order, and the body's other faces are its
wetted walls:

```part fragment
feature coolant = fluid_volume(bodies = [feature.cooler.body], caps = [feature.cap_a.body, feature.cap_b.body], ports = [port_A, port_B])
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

## Name the ports and the wetted walls

A study selects faces only by the names the geometry carries. Declare three face regions in the part,
each limited to the fluid body:

```part fragment
region port_A : face = { select = [feature.coolant.face.port(port_A)], expect = exactly_one, body = feature.coolant.body }
region port_B : face = { select = [feature.coolant.face.port(port_B)], expect = exactly_one, body = feature.coolant.body }
region wetted_walls : face = { select = [feature.coolant.face.wetted], expect = one_or_more, body = feature.coolant.body }
```

In the part editor, **Simulate › Fluid volume** writes the feature, the output and these three
regions together, and reports the volume. **Simulate › Region** writes a region line from faces you
pick. A face of the imported body that no feature names is named the same way, by picking it
([Regions](/docs/eml/names-and-selectors#regions)).

## Write the coolant into a module

The install includes no material data. You write each material into a `.module` in your project, take its
values from a source you trust, and state that source in a comment beside the values. The study
imports the material like any other declaration.

For a coolant, take the properties at the operating temperature from the supplier's datasheet or a
handbook table. This example uses the SI tables of The Dow Chemical Company's *Engineering and
Operating Guide for DOWTHERM SR-1 and DOWTHERM 4000 Inhibited Ethylene Glycol-based Heat Transfer
Fluids*, Form No. 180-01190-0208 (February 2008). The tables give typical values for solutions of
an inhibited ethylene glycol fluid by volume percent ethylene glycol. For 50 % ethylene glycol at
80 °C, Table 11 gives the density and Table 15 the viscosity:

```module file=coolant.module
// Ethylene glycol/water, 50 % ethylene glycol by volume, at 80 C.
// Source: The Dow Chemical Company, Engineering and Operating Guide for DOWTHERM SR-1 and
// DOWTHERM 4000 Inhibited Ethylene Glycol-based Heat Transfer Fluids, Form No. 180-01190-0208
// (February 2008). Density: Table 11, 1039.6 kg/m3 at 80 C, 50 % column.
// Viscosity: Table 15, 0.98 mPa s at 80 C, 50 % column.
material ethylene_glycol_water_50pct_80c = {
    mass_density = 1039.6 kg/m^3
    fluid = {
        law = incompressible_newtonian
        dynamic_viscosity = 0.00098 Pa*s
    }
    source = "Dow Form No. 180-01190-0208 (Feb 2008): Table 11 density, Table 15 viscosity; 50 % column, 80 C row"
}
```

The `source` field carries the citation with the material, and the comment above it gives the full
reference. `runmat check` checks each property name against the language's property registry and
each value's unit against the property's dimension. It cannot check the number against the source,
so keep the citation exact enough for a reviewer to find the cell: the document, the table, the
column and the row.

The agent drafts the same module. It asks for your source, or finds one with its web research tools,
writes the values with a comment that cites the document and table, and shows you the draft to keep
or edit. It does not write material values without a source.

The material holds constant properties at one temperature. Use the coolant's mean temperature in
the passages. The viscosity of a 50 % mixture falls from 2.26 mPa·s at 40 °C to 0.98 mPa·s at 80 °C
(Table 15), and in laminar passages the pressure drop is proportional to viscosity, so the choice of
temperature changes the result by more than a factor of two over that range. A material record that
holds a property as a table against temperature is
[not yet in the current release](pending:material.temperature-tables).

## Write the study

The study reads the part as its geometry, assigns the coolant to the fluid body, and sets the flow
at the ports:

```fea pending=geometry.fluid-volume
import { cooler_flow } from "./cooler_flow.part"
import { ethylene_glycol_water_50pct_80c as coolant } from "./coolant.module"

geometry cooler {
    design = cooler_flow
    region coolant : cell { select name "coolant"; expect exactly_one }
    region port_A : face { select name "port_A"; expect exactly_one }
    region port_B : face { select name "port_B"; expect exactly_one }
    region wetted_walls : face { select name "wetted_walls"; expect one_or_more }
}

mesh cooler on geometry.cooler {
    tetrahedra { order = linear }
}

model coolant_flow {
    assign material.coolant to geometry.cooler.region.coolant
    load inlet {
        mass_flow on geometry.cooler.region.port_A = 0.05 kg/s
    }
    constraint walls { fluid.no_slip_wall { target = geometry.cooler.region.wetted_walls } }
    load outlet {
        fluid.outlet_pressure { target = geometry.cooler.region.port_B; value = 0 Pa }
    }
}

study cooler_pressure_drop {
    geometry = geometry.cooler
    mesh = mesh.cooler
    model = model.coolant_flow
    analysis flow { fluid steady {} }
    output velocity = analysis.flow.field.cell.fluid_velocity
    output pressure = analysis.flow.field.cell.fluid_pressure
}
```

The outlet pressure is the reference, so the pressure at port_A is the pressure drop across the
passages. The [fluid constraints](../constraints/fluid.md) and [fluid loads](../loads/fluid.md) pages
list the other inlet and wall conditions.

## Read next

- [Incompressible fluid materials](../language/reference/fluid-materials.md)
- [Parts and assemblies as study geometry](../geometry.md#parts-and-assemblies)
- [Outputs, regions and published values](/docs/mcad/part/regions-and-publish)
