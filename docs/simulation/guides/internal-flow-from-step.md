---
description: "Set up a steady coolant flow study through the passages of a STEP assembly: import it into a part, cap the openings, extract the fluid volume, name the ports and walls, and pick a cited coolant."
keywords: [internal flow, coolant, pressure drop, STEP assembly, fluid volume, ethylene glycol, water, cooler, manifold, cold plate]
doc_type: guide
family: [fluid]
---
# Internal flow through a STEP assembly

This guide sets up a steady flow study of a coolant through the passages of an assembly that you
have as a STEP file, such as a cooler, a manifold or a cold plate. The study gives the pressure
drop between the ports and the velocity field in the passages.

A STEP assembly holds the solids. The coolant fills the cavity between them, and the file has no
body for it. You build that body in a RunMat part, name its faces, and run the study on the part:

1. Import the STEP file into a part.
2. Cap each opening of the passages.
3. Extract the fluid volume that the solids and the caps enclose.
4. Name the ports and the wetted walls.
5. Look up the coolant's properties at its operating temperature.
6. Write the steady flow study.

The agent follows the same steps. Ask it to "set up a coolant flow study through cooler.step" and it
asks for the flow rate, the outlet pressure, the coolant and its temperature.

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

The `fluid_volume` feature [not yet in the current release](pending:geometry.fluid-volume) takes the
solids and the caps and extracts the connected cavity that they enclose as a solid body. It names
the body's faces at each cap as ports and the remaining faces as the wetted walls. Declare the body
as an output of the part, such as `output coolant = { body = feature.coolant.body }`, so a study can
select it as a cell region named `coolant`. The [Features](/docs/mcad/part/features) reference gives
the feature's arguments once it is released.

## Name the ports and the wetted walls

A study selects faces only by the names the geometry carries. Declare three face regions in the part,
each limited to the fluid body with `body = feature.coolant.body`:

- `port_A`, the fluid volume's face at the inlet cap, `expect = exactly_one`;
- `port_B`, its face at the outlet cap, `expect = exactly_one`;
- `wetted_walls`, its remaining faces, `expect = one_or_more`.

In the part editor, **Simulate › Region** writes a region line from faces you pick. A face of the
imported body that no feature names is named the same way, by picking it
([Regions](/docs/eml/names-and-selectors#regions)).

## Look up the coolant

The material library holds water and ethylene glycol/water mixtures at 0, 10, 20, 30, 40, 50 and 60 %
ethylene glycol by volume, with density, dynamic viscosity, thermal conductivity and specific heat
tabulated against temperature ([Materials](../materials.md#coolants)). The agent's
`material_lookup` tool returns the values at an operating temperature with the source of each, and
writes them as a material declaration. For 50 % ethylene glycol at 80 °C:

```module file=coolant.module
// Ethylene glycol/water, 50 % by volume, at 80 C. Density: Table 11, viscosity: Table 15 of the
// inhibited ethylene glycol engineering guide cited in Materials.
material ethylene_glycol_water_50pct_80c = {
    mass_density = 1039.6 kg/m^3
    fluid = {
        law = incompressible_newtonian
        dynamic_viscosity = 0.00098 Pa*s
    }
}
```

The study holds the properties at one temperature. Use the coolant's mean temperature in the
passages. The viscosity of a 50 % mixture is 2.26 mPa·s at 40 °C and 0.98 mPa·s at 80 °C, and in
laminar passages the pressure drop is proportional to viscosity.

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
