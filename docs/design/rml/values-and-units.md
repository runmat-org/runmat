---
description: Values in RunMat Model Language (RML) files are quantities with units, numbers, strings, lists, records, references and expressions. Learn inputs, let values, tolerances and the units each file kind reads.
keywords: [design values, units, quantities, inputs, parameters, let, tolerance, expressions, mm, deg, kohm, design parameters]
---
# Values, units and expressions

In RunMat Model Language (RML), a value is a number with its unit, a reference to another value, or an expression of them. The compiler checks the dimension of every value against where it is used: a sketch coordinate takes a length, a revolve angle takes an angle, a resistor value takes a resistance. Values are stored in SI units, so `80 mm`, `8 cm` and `0.08 m` are the same length.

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
| Function call | `camBaseRadius(lift = input.lift, rise = 120 deg)` | A value computed by a `.m` function. See [Calling MATLAB from RML](/docs/rml/calling-matlab). |

## Inputs

An input is a parameter of the design. Configurations, runs and sweeps set inputs without editing the rest of the file.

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

| Operator | Meaning | Dimension rule |
|---|---|---|
| `a + b`, `a - b` | sum, difference | `a` and `b` have the same dimension |
| `a * b` | product | dimensions multiply: `length * length` is an area |
| `a / b` | quotient | dimensions divide: `length / length` is dimensionless |
| `-a` | negation | unchanged |
| `( … )` | grouping | unchanged |

Multiplication and division bind tighter than addition and subtraction, and `±` binds loosest: `20 mm + 2 * 5 mm ± 0.1 mm` is `30 mm` with a tolerance of `0.1 mm`.

## Tolerances

A toleranced value carries its nominal and its bounds. Geometry and solvers use the nominal; checks read the bounds. In a `.part`, the `size` and `location` statements attach toleranced values to faces as PMI, which drawings and STEP exports carry (see [Outputs, regions and published values](/docs/mcad/part/regions-and-publish#pmi)). In a `.circuit`, a component's toleranced value sets the spread a tolerance study samples (see [Simulation sections and measures](/docs/ecad/circuit/simulation)).

| Written | Nominal | Bounds |
|---|---|---|
| `25 mm ± 0.1 mm` | 25 mm | 24.9 mm to 25.1 mm |
| `10 mm ± [0.02 mm, 0 mm]` | 10 mm | 10 mm to 10.02 mm |
| `10 kohm ± 1 %` | 10 kΩ | 9.9 kΩ to 10.1 kΩ |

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

A value keeps the unit it was written in. Hover, Properties and the Outline show `0.25 in` for a value written `0.25 in`; the compiler converts to SI only to check and compute. A computed value, such as `input.width / 2`, shows in its kind's display unit: millimetres for a length, degrees for an angle.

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

A plain word (`power`, `F.Cu`, `GND`) needs no quotes. A name that is not a plain word is quoted: a net called `+3V3` is written `"net.+3V3"` in a reference, and a pin `1` of `C1` is `"C1.1"`. File paths and part numbers are always strings.

## Read next

- [Names, references and selectors](/docs/rml/names-and-selectors)
- [What RML is](/docs/rml)
