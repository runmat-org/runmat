---
description: Values in Engineering Model Language (EML) files are quantities with units, numbers, strings, lists, records, references and expressions. Learn the types, inputs, let values, tolerances and every unit each file kind reads, .fea studies included.
keywords: [design values, units, quantities, types, inputs, parameters, let, tolerance, expressions, mm, deg, kohm, design parameters, .fea types, units table, temperature units, delta_degC, vectors]
---
# Values, units and expressions

In Engineering Model Language (EML), a value is a number with its unit, a reference to another value, or an expression of them. The compiler checks the dimension of every value against where it is used: a sketch coordinate takes a length, a revolve angle takes an angle, a resistor value takes a resistance. Values are stored in SI units, so `80 mm`, `8 cm` and `0.08 m` are the same length, and a pressure written in `MPa` and one written in `Pa` are the same quantity. Every input, reference, literal and operation has a type before anything is built, meshed or solved, so a length cannot stand in for a force because both are numbers.

## Value forms

| Form | Example | Meaning |
|---|---|---|
| Quantity | `80 mm`, `30 deg`, `10 kohm` | A number and its unit. A space separates them. |
| Number | `2.5`, `4` | A dimensionless value, such as a count or a ratio. |
| String | `"PL-100"`, `"R0402-10K"` | Text: part numbers, file paths, names that are not plain words. |
| Word | `cut`, `third_angle`, `power` | A choice from a fixed set, such as `mode = cut`. |
| List | `[0 mm, 40 mm]`, `[feature.round, feature.slot]` | An ordered list; points and vectors are lists. |
| Record | `{ body = feature.body.body, part_number = "PL-100" }` | Named fields. |
| Reference | `input.width`, `let.half`, `feature.body.face.end`, `net.GND` | Another item's value or entity, by kind and name. |
| Expression | `input.width / 2 + 5 mm`, `-input.offset` | Arithmetic on values. |
| Tolerance | `10 mm ± 0.1 mm`, `10 mm ± [0.02 mm, 0 mm]`, `10 kohm ± 1 %` | A nominal value with symmetric or `[plus, minus]` bounds. |
| Function call | `camBaseRadius(lift = input.lift, rise = 120 deg)` | A value computed by a `.m` function. See [Calling MATLAB from EML](/docs/eml/calling-matlab). |
| Range | `4..32` | An integer range, as in a `.fea` execution policy's `workers = 4..32`. |

## Types

Inputs, `let` values and model parameters are declared with a type, written after `:`: `input thickness : length = 8 mm`. The types a `.part`, `.assembly` or `.drawing` reads are listed with their units under [Mechanical files](#mechanical-files).

### Types in .fea files

| Group | Types |
| --- | --- |
| Plain values | `boolean`, `integer`, `real`, `dimensionless`, `complex`, `string` |
| Geometry and kinematics | `length`, `displacement`, `area`, `volume`, `angle`, `rotation`, `velocity`, `acceleration`, `angular_velocity`, `angular_acceleration` |
| Mass and time | `mass`, `mass_density`, `time`, `frequency`, `mass_flow_rate`, `volume_flow_rate` |
| Mechanics | `force`, `moment`, `pressure`, `stress`, `body_force_density`, `energy`, `power` |
| Heat | `temperature`, `temperature_difference`, `heat_flux`, `heat_generation_density`, `heat_transfer_coefficient`, `thermal_conductivity` |
| Electromagnetics | `electric_potential`, `electric_current`, `electric_current_density`, `electric_charge`, `electric_charge_density`, `magnetic_flux_density`, `magnetic_vector_potential` |
| Declarations | `geometry`, `mesh`, `material`, `model`, `study`, `execution` |
| Regions | `region<solid>`, `region<face>`, `region<edge>`, `region<vertex>`, `region<cell>` |

In a `.fea` file, type names are exact: there are no aliases, so `bool`, `scalar` and `density` are errors. The region's topology is part of its type: a face region cannot be passed where `region<solid>` is expected, even when it holds one entity, and a region type always names one topology.

```fea fragment
model bracket(region body : region<solid>, region pad : region<face>) {
    input body_material : material
    input service_load : force = 1 kN
}
```

## Inputs

An input is a parameter of the part, assembly, circuit or study that declares it. Configurations, runs and sweeps set inputs without editing the rest of the file.

```part
part spacer {
    input outer : length = 12 mm
    input bore : length = { default = 6.4 mm, minimum = 3 mm, maximum = input.outer }
    input height : length = 8 mm

    sketch ring on origin.xy {
        rim = circle(center = [0 mm, 0 mm], radius = input.outer / 2)
        hole = circle(center = [0 mm, 0 mm], radius = input.bore / 2)
    }
    feature body = extrude(profile = sketch.ring, distance = input.height)

    output spacer = { body = feature.body.body, part_number = "SP-12" }
}
```

- `input <name> : <kind> = <default>` declares an input. The kind is required; the default is optional.
- The record form `{ default = …, minimum = …, maximum = … }` adds bounds. A value outside them is an error at the input. A bound may itself be an input, as `maximum = input.outer` is above.
- A reference to an input is `input.<name>`.
- Inputs are immutable. Without a default, every configuration, study binding or sweep case must supply the value. Bounds have the input's type and dimension.

A `.fea` file writes an input's default and bounds as a block:

```fea fragment
input service_load : force {
    default = 1 kN
    minimum = 0 N
    maximum = 5 kN
}

let proof_load = 1.5 * input.service_load
```

In a `.fea` file, any name can be declared, including names that are also keywords, such as `input load : force` [not yet in the current release](pending:language.keyword-names). A study, a sweep case or the command line sets a `.fea` input; see [Inputs, sweeps and cases](/docs/simulation/studies/inputs-sweeps-and-cases).

## Let values

`let <name> = <value>` names a value inside one file. Other statements read it as `let.<name>`, or by its bare name inside an expression. Lets are evaluated in dependency order, so a let may use another let written below it. A cycle (`let a = let.b`, `let b = let.a`) is an error.

```part
part tab {
    input width : length = 40 mm
    let half = input.width / 2
    let height : length = let.half + 5 mm

    sketch s on origin.xy {
        l1 = line(start = [0 mm, 0 mm], end = [input.width, 0 mm])
        l2 = line(start = [input.width, 0 mm], end = [input.width, let.height])
        l3 = line(start = [input.width, let.height], end = [0 mm, let.height])
        l4 = line(start = [0 mm, let.height], end = [0 mm, 0 mm])
    }
    feature body = extrude(profile = sketch.s, distance = 3 mm)

    output tab = { body = feature.body.body }
}
```

A `let` may state its kind (`let height : length = …`); the checker then compares the value's dimension with it.

## Expressions

Expressions are immutable. They combine literals, references, lists, records and calls with these operators:

| Operator | Meaning | Dimension rule |
|---|---|---|
| `a + b`, `a - b` | sum, difference | `a` and `b` have the same dimension |
| `a * b` | product | dimensions multiply: `length * length` is an area, and `1.5 * input.service_load` is a force |
| `a / b` | quotient | dimensions divide: `length / length` is dimensionless, and `input.force / input.area` is a pressure |
| `a ^ n` | power (`.fea`) | the dimension raised to the power |
| `-a` | negation | unchanged |
| `( … )` | grouping | unchanged |
| `==`, `!=`, `<`, `<=`, `>`, `>=` | comparison (`.fea`) | `a` and `b` have the same dimension |
| `a..b` | integer range (`.fea`), such as `workers = 4..32` | integers |

Multiplication and division bind tighter than addition and subtraction, and `±` binds loosest: `20 mm + 2 * 5 mm ± 0.1 mm` is `30 mm` with a tolerance of `0.1 mm`.

### Operations in .fea files

A `.fea` file calls cataloged operations by name with positional and named arguments, such as `max(magnitude(output.displacement), over = geometry.bracket.region.body)`. Each operation's overloads fix the accepted field location, quantity, shape, named arguments and result type; an unknown operation or an argument of the wrong kind is a check error. The catalog of output operations is in [Operations and output queries](/docs/simulation/reference/operations-and-output-queries).

## Tolerances

A toleranced value carries its nominal and its bounds. Geometry and solvers use the nominal; checks read the bounds. In a `.part`, the `size` and `location` statements attach toleranced values to faces as PMI, which drawings and STEP exports carry (see [Outputs, regions and published values](/docs/mcad/part/regions-and-publish#pmi)). In a `.circuit`, a component's toleranced value sets the spread a tolerance study samples (see [Simulation sections and measures](/docs/ecad/circuit/simulation)).

| Written | Nominal | Bounds |
|---|---|---|
| `25 mm ± 0.1 mm` | 25 mm | 24.9 mm to 25.1 mm |
| `10 mm ± [0.02 mm, 0 mm]` | 10 mm | 10 mm to 10.02 mm |
| `10 kohm ± 1 %` | 10 kΩ | 9.9 kΩ to 10.1 kΩ |

## Lists, vectors and records

Lists are ordered and, after type resolution, homogeneous. Records have named fields:

```fea fragment
let direction = [0, -1, 0]
let sample = { at = 10 ms, value = 1 kN }
```

A vector quantity is written either with a unit on each component, `[0 mm, 0 mm, 5 mm]`, or with one unit after the list, `[0, 0, -100000] Pa`. In a `.fea` file, loads and geometry operations take both forms; in orientation and frame members (`origin = [0, 0, 0] m`) the trailing-unit form is [not yet in the current release](pending:language.vector.trailing-unit). A direction is dimensionless and is wrapped in the frame it is expressed in, such as `global([0, 0, 1])`.

## Units

### One unit authority

Every design file kind and `.fea` read units from the same registry and check them the same way. `80 mm`, `0.25 in` and `50 mil` mean the same thing in a part, a board and a simulation, and a wrong unit gets the same message, underline and fixes in each.

### Mechanical files

`.part`, `.assembly` and `.drawing` values take these kinds and units:

| Kind (as written after `:`) | Units |
|---|---|
| `length`, `distance` | `m`, `cm`, `mm`, `um` (also `µm`), `nm`, `km`, `in`, `ft`, `mil` (also `thou`) |
| `area` | `m^2`, `cm^2`, `mm^2` (also `m²`, `mm²`) |
| `volume` | `m^3`, `cm^3`, `mm^3` |
| `angle` | `deg` (also `°`), `rad` |
| `mass` | `kg`, `g` (also `gram`) |
| `time` | `s`, `ms`, `us`, `ns` |
| `force`, `pressure`, `mass_density` and the other physical kinds | their SI units and the prefixed forms listed for `.fea`, composed with `*`, `/`, `^` and parentheses (`N*m`, `kg/m^3`, `W/(m*K)`) |
| `real`, `dimensionless`, `count`, `integer` | a bare number |

Each unit a value displays in also reads back: `30 g`, `12 mm²`, `45°`. A bare number where a length is expected is an error: write `5 mm`, not `5`. Imperial lengths read as written: `40 ft`, `5.5 in`, and a feet-and-inches length is a sum, `8 ft + 1.125 in`. Board coordinates and drawing sheet positions follow the same rule: `at = [10.5, 20] mm`, `rotation = 90 deg`, `at = [100, 80] mm`.

A list of quantities takes a unit on each element (`[0 mm, 5 mm]`) or one trailing unit for every number in it (`[10, 20.5] mm`, `[[0, 0], [100, 0]] mm`). Boards and drawings print the trailing form.

A value keeps the unit it was written in. Hover, Properties and the Outline show `0.25 in` for a value written `0.25 in`; the compiler converts to SI only to check and compute. A computed value, such as `input.width / 2`, shows in its kind's display unit: millimeters for a length, degrees for an angle.

In the Desktop, the hinge mount's upper lug depth retyped as `0.25 in` in Source reads 0.25 in in the Outline. A bare `8` typed in the lug's Properties takes the display unit, and Source shows the line rewritten as `8 mm`:

<!-- design:clip:mcad/source-units -->

### .fea files

A quantity is a number followed by a unit: `8 mm`, `1.5 kN`, `2700 kg/m^3`. A `.fea` file accepts these unit symbols, and combines them into unit expressions with `*`, `/`, integer powers `^` and parentheses (`W/(m*K)` is the same unit as `W/m/K`):

| Dimension | Units |
| --- | --- |
| Length | `m`, `mm`, `um`, `nm`, `cm`, `km`, `in` (also `inch`), `ft`, `mil` (also `thou`, 0.001 in) |
| Time | `s`, `ms`, `us`, `ns` |
| Frequency | `Hz`, `kHz`, `MHz`, `GHz` |
| Mass | `kg`, `gram` |
| Acceleration | `g` (standard gravity, 9.806 65 m/s²) |
| Force | `N`, `kN` |
| Pressure and stress | `Pa`, `kPa`, `MPa`, `GPa` |
| Energy | `J` |
| Power | `W`, `mW`, `kW`, `MW` |
| Temperature | `K`, `degC` (absolute), `delta_degC` (difference) |
| Current | `A`, `mA`, `kA` |
| Charge | `C` |
| Potential | `V`, `mV`, `kV`, `MV` |
| Conductance | `S`, `mS`, `kS` |
| Resistance | `ohm`, `kohm`, `Mohm` |
| Capacitance | `F` |
| Inductance | `H` |
| Magnetic flux density | `T`, `mT` |
| Angle | `rad`, `deg` |
| Rotational speed | `rpm` (revolutions per minute) |
| Memory (execution resources) | `B`, `KiB`, `MiB`, `GiB` |

Derived units are written as expressions:

| Quantity | Written as |
| --- | --- |
| Density | `kg/m^3` |
| Thermal conductivity | `W/m/K` |
| Specific heat | `J/kg/K` |
| Heat transfer coefficient | `W/m^2/K` |
| Heat flux | `W/m^2` |
| Dynamic viscosity | `Pa*s` |
| Electrical conductivity | `S/m` or `A/V/m` |
| Current density | `A/m^2` |
| Electric field | `V/m`, `kV/mm` |
| Thermal expansion coefficient | `K^-1` |
| Specific acoustic impedance | `Pa*s/m` |
| Permeability (porous) | `m^2` |

A bare number is dimensionless; it never takes on the unit its destination expects, so `youngs_modulus = 200e9` is an error and `poisson_ratio = 0.3` is correct. Compatible units are converted for computation, and the authored unit is kept for diagnostics and display.

### Temperatures

`K` and `degC` are absolute temperatures, and `delta_degC` is a temperature difference. `20 degC` is 293.15 K, while `20 delta_degC` is a 20 K rise. The checker rejects arithmetic that mixes them up, such as adding two absolute temperatures, and a `temperature_difference` input does not accept `20 degC`.

### Wrong units

A value whose unit measures the wrong kind is an error at the value. The message names the field, the kind it needs with its SI unit, and what the written unit measures:

```text
distance needs a unit of length such as m; kg measures mass
                                           ^^^^^ expected m
```

| Written | Message after the field name |
|---|---|
| `distance = 10 kg` | `needs a unit of length such as m; kg measures mass` |
| `distance = 10 deg` | `needs a unit of length such as m; deg measures angle` |
| `distance = 10` | `needs a unit of length such as m; a plain number has no unit` |
| `distance = input.load` | `needs a unit of length such as m; the value measures force` |

- The underline covers the value (`10 kg`), not the whole statement.
- The code names the language that raised it: `cad.value.unit` in a `.part` or `.assembly`, `circuit.value.unit` in a `.circuit.layout`, and the `.fea` checker's own codes (`fea.semantic.mesh`, `fea.semantic.material`, `fea.semantic.model`). An assembly that sets an occurrence's input in the wrong unit (`input.thickness = 3 deg`) reports `cad.value.unit` at that value; `cad.asm.input_type` covers an input the definition doesn't declare.
- The quick fix offers the same number in each common unit of the expected kind: `10 mm`, `10 cm`, `10 m` and `10 in` for a length. It never changes the number.

### Electrical files

`.circuit` and `.circuit.layout` values read their units from the same registry as mechanical files and `.fea`. These units take the SI prefixes `T`, `G`, `M`, `k`, `m`, `u` (also `µ`), `n`, `p` and `f`:

| Quantity | Unit | Examples |
|---|---|---|
| Resistance | `ohm` (also `Ohm`, `Ω`) | `10 kohm`, `4.7 Mohm`, `0.5 mohm` |
| Capacitance | `F` | `100 nF`, `10 uF` |
| Inductance | `H` | `2.2 uH` |
| Voltage | `V` | `3.3 V`, `22.2 V` |
| Current | `A` | `20 A`, `1 mA` |
| Frequency | `Hz` | `48 kHz` |
| Time | `s` | `5 ns`, `14 us` |
| Power, energy, charge | `W`, `J`, `C` | `62.5 mW` |
| Conductance | `S` | `1 mS` |
| Length | `m` | `0.2 mm`; board lengths take every length unit of the registry, such as `mil` and `in`, on a 1 nm grid |
| Temperature | `K`, `degC` | `25 degC` |
| Tolerance | `%`, `ppm` | `± 1 %`, `50 ppm` |
| Copper weight | `oz` (34.79 µm of copper) | `1 oz` |

The circuit printer writes quantities in SI units (`10000 ohm`), so a file reads back bit for bit; any of the forms above reads in.

## Strings and words

A plain word (`power`, `F.Cu`, `GND`) needs no quotes. A name that is not a plain word is quoted. In a reference, only that segment is quoted: a net called `+3V3` is `net."+3V3"`, and pin `1` of `C1` is `C1."1"`. File paths and part numbers are always strings.

## Read next

- [Names, references and selectors](/docs/eml/names-and-selectors)
- [What Engineering Model Language is](/docs/eml)
