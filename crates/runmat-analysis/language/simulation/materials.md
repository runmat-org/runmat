# Materials

A material declares the physical properties a study needs: density, elasticity, damping, thermal,
acoustic, electrical, magnetic and plasticity data. Materials are declared in `.module` files, and a
study imports the ones it uses. Defining a material and assigning it to a region are separate
steps, so one material can be reused across parts, assemblies and studies.

## Material Is Separate From Assignment

```module file=materials.module
/// Structural steel
material steel = {
    mass_density = 7850 kg/m^3
    elastic = {
        youngs_modulus = 200 GPa
        poisson_ratio = 0.30
    }
}
```

```fea fragment
import { steel } from "./materials.module"

model bracket {
    assign material.steel to geometry.part.region.body
}
```

The import makes the material available as `material.steel`. Importing `steel` does not apply it
everywhere. The assignment names the exact geometry region that owns the constitutive law. For a tetrahedral volume model that target is a solid or cell region—not one of its boundary faces. Edge and face material ownership is used for beam and shell formulations together with the required section, layup, and orientation properties.

Before assembly, the solver projects every assignment through persistent geometry-to-mesh lineage into one immutable element property map. It rejects gaps, overlaps, wrong topology, incompatible capabilities, stale geometry/mesh revisions, and competing homogeneous/composite ownership. Solver implementations consume that compiled map and cannot choose a fallback material independently.

## Material Capabilities

Material declarations may provide the capabilities required by the selected physics:

- mass density;
- linear elasticity;
- Rayleigh damping;
- thermal reference data, conductivity, heat capacity, expansion, and temperature dependence;
- acoustic density/sound-speed damping data;
- electrical and magnetic properties;
- typed plasticity parameters.

Each property has one name, group and dimension, which the module reader, the study check, hovers
and completion all read from one registry. A material can build on another with
`extends = <other>`: it takes the other material's properties and replaces the ones it writes.

```module file=materials.module
material steel_hot = { extends = steel, elastic = { youngs_modulus = 180 GPa } }
```

The checker validates physical dimensions and admissible ranges. A study cannot satisfy a mechanical formulation with only thermal conductivity, or invent a missing density for dynamics.

AP242 material/property candidates can be adopted explicitly from imported geometry. The declaration identifies each property to use, its evidence environment, and conflict policy; source confidence remains provenance and never scales a coefficient.

## Read next

- [Models](./models.md)
- [Geometry, models and assignments](./language/geometry-models-and-assignments.md)
