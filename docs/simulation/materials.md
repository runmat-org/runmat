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

Before assembly, RunMat projects every assignment through persistent geometry-to-mesh lineage into one immutable element property map. It rejects gaps, overlaps, wrong topology, incompatible capabilities, stale geometry/mesh revisions, and competing homogeneous/composite ownership. Solver implementations consume that compiled map and cannot choose a fallback material independently.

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

## Coolants

The material library holds water and ethylene glycol/water mixtures, with each property tabulated
against temperature. A flow or conjugate heat transfer study takes a coolant's properties at its
operating temperature, so the agent looks them up for that temperature and writes them into a
material declaration with their source.

| Coolant | Ethylene glycol, % by volume | Temperatures |
|---|---|---|
| Water | 0 | 5 °C to 100 °C |
| Ethylene glycol/water | 10 | 0 °C to 100 °C |
| Ethylene glycol/water | 20 | −5 °C to 100 °C |
| Ethylene glycol/water | 30 | −15 °C to 100 °C |
| Ethylene glycol/water | 40 | −20 °C to 100 °C |
| Ethylene glycol/water | 50 | −30 °C to 100 °C |
| Ethylene glycol/water | 60 | −35 °C to 100 °C |

Each entry gives density, dynamic viscosity, thermal conductivity and specific heat. The values come
from the SI tables of The Dow Chemical Company's *Engineering and Operating Guide for DOWTHERM SR-1
and DOWTHERM 4000 Inhibited Ethylene Glycol-based Heat Transfer Fluids*, Form No.
180-01190-0208 (February 2008): Table 11 (density), Table 15 (viscosity), Table 19 (thermal
conductivity) and Table 23 (specific heat). The tables describe solutions of an inhibited ethylene
glycol fluid (95.4 % ethylene glycol by weight, the rest corrosion inhibitors) in 5 °C steps, and
their 0 % column is water.

A lookup at a tabulated temperature returns the table's value. Between two rows, density,
conductivity and specific heat are interpolated linearly in temperature, and viscosity linearly in
its logarithm; the result names the two rows it came from. Concentrations are not interpolated: a
lookup takes one of the tabulated concentrations.

A lookup is refused below a mixture's lowest temperature in the table above, where the mixture may
freeze. The guide leaves those cells blank. For 40 %, the guide's Table 11 lists −25 °C, but its
Table 3 puts the freezing point between −24.3 °C and −25.3 °C, so the library starts that mixture at
−20 °C. The guide prints the 40 % specific heat at 20 °C and 50 °C with an unreadable last digit, so
those two values are interpolated from the rows on either side.

A `thermal` block also needs `modulus_temperature_coefficient` and `expansion_coefficient`. The
library holds neither for a coolant, so a study that writes a coolant's `thermal` block asks for
them. [Internal flow through a STEP assembly](./guides/internal-flow-from-step.md) uses a coolant
from the library.

## Read next

- [Models](./models.md)
- [Geometry, models and assignments](./language/geometry-models-and-assignments.md)
