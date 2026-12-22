---
description: Import parts, assemblies, circuits and studies in MATLAB-language scripts. Use design_run to sweep public inputs and read results in SI units.
keywords: [scripting, sweeps, MATLAB, .m script, design_run, inputs, quantities, geometry, circuits, studies]
---
# Scripting and sweeps

Import a design, then call `design_run` once for each set of input values. Typed script imports are [not yet in the current release](pending:design.tools.cad-matlab-api).

## Values from functions

A `let` or a feature parameter can call a function in the part's folder, `private/`, or a `+package` above it, with named arguments:

```part fragment
let base = camBaseRadius(lift = input.lift, rise = input.rise, max_pressure = input.max_pressure) as m
```

The Desktop and the browser run the function in the runtime and regenerate the part with its result. The Outline's Values folder lists each value, marks the computed ones, and links each to its function's file. See [Calling MATLAB from EML](/docs/eml/calling-matlab) for resolution, units, determinism and caching.

## One run at chosen inputs

`design.inspect` and `design.export` take `set`, a map from input name to value text. The part or assembly regenerates with those values for that call only:

```json
{ "path": "arm.part", "set": { "thickness": "3.5 mm" }, "sections": ["mass"] }
```

- An unknown name is an `unknown_input` error that lists the inputs the design declares.
- A value outside the input's `minimum` and `maximum` is an error at the input, never a silent clamp.
- `density` gives `design.inspect` a density in kg/m³ for mass properties of bodies with no material.

The agent uses runs to answer what-if questions ("how heavy is the arm at 3.5 mm?") without proposing an edit, and `design.export` with `set` writes geometry at chosen inputs, such as a STEP file for a study.

## Reading a design in a script

Import the name declared in the file or give the whole file a local name with `import * as localName`. A relative path starts in the script's folder. A path starting with `//` starts at the outermost ancestor containing `runmat.toml`. MATLAB package imports such as `import pkg.*` keep their usual meaning.

`design_run(design, name, value, ...)` reads the file defaults and applies all the pairs for that call. Pass a unit-bearing literal such as `"3 mm"` or a dimensionless number for a plain numeric input. Pass every override you need on each call. The original design and its source stay unchanged. An unknown or private input, an incompatible unit or a value outside the declared limits stops the call.

Quantities expose `kind`, `unit` and `si`. Use `.si` for arithmetic. For example, a length declared as `3 mm` has unit `"mm"` and SI value `0.003`. The optional `minimum` and `maximum` are SI numbers. Material properties such as `arm.materials.steel.mass_density.si` follow the same convention. Direct imports from a `.module` retain numeric SI values.

### Sweep a part

Save this as `disc.part` beside the script.

```part file=disc.part
part disc {
    input h : length = 5 mm
    sketch s on origin.xy {
        c = circle(center = [0 mm, 0 mm], radius = 7 mm)
    }
    feature disc = extrude(profile = sketch.s, distance = input.h)
    output disc = { body = feature.disc.body }
}
```

```matlab
import { disc } from "./disc.part"
for h = [2 8 2]
    p = design_run(disc, "h", sprintf("%g mm", h));
    assert(p.ok, p.diagnostics);
    disp(p.volume.si)
end
```

Native OCCT supplies geometry. Check `available` for kernel support and `ok` for regeneration success. Read `diagnostics` on failure. A successful run can supply `area` in m², `volume` in m³ and `bbox` as two rows of XYZ bounds in metres. A part's `region_areas` maps face regions to area quantities. When all densities are known, `mass` is in kg, `cg` is a row in metres and `inertia` is a 3×3 matrix in kg·m² about the centre of gravity. Read `mass_issue` if the total is unavailable. The `outputs` group identifies output bodies and `published` holds exported values and references.

### Move an assembly occurrence

Save this as `rack.assembly` beside the disc.

```assembly file=rack.assembly
import { disc } from "./disc.part"
assembly rack {
    input shift : length = 100 mm
    instance wheel : disc = {
        placement = offset(translation = [input.shift, 0 mm, 0 mm])
    }
}
```

```matlab
import { rack } from "./rack.assembly"
r = design_run(rack, "shift", "25 mm");
assert(r.ok, r.diagnostics);
disp(r.occurrences(1).world)
```

Each occurrence has a name, hierarchical path, definition file, bounding box and 4×4 local and world transforms. The last column gives translation in metres. Use a direct occurrence name and input such as `"wheel.h"` to override one component.

### Inspect a circuit

Save this as `sensor.circuit`.

```circuit file=sensor.circuit
circuit sensor {
    param supply = 3.3 V
    sheet main {
        component U1 : "LDO-3V3-SOT23"
        component R1 : "R0402-1K"
        connect [net.OUT, U1.VOUT, R1."1"]
    }
}
```

```matlab
import { sensor } from "./sensor.circuit"
board = design_run(sensor, "supply", "5 V");
disp(board.inputs.supply.si)
disp(board.pins.U1.VOUT.net)
disp(board.checks)
```

`parts` lists components by designator. Each logical pin has a `connected` flag, a net name and ordered pads. An unconnected pin has an empty net name. `pads` gives the reverse mapping. `nets` lists connected pins. Inspect `checks` for elaboration and electrical rule findings.

### Run a study

Save the script in `docs/simulation/examples` in the source tree. Importing a study reads its declarations. Calling `design_run` requires a host study runner. The native CLI stages a temporary file beside the study, so the folder must be writable.

```matlab
import { cantilever_static as beam } from "./cantilever-static.fea"
r = design_run(beam);
disp(r.checks.deflection_limit.status)
disp(r.outputs.tip_deflection.value.si)
u = fea.field(fea.results(r.results), fea.StructuralField.displacement());
disp(max(vecnorm(u.values, 2, 2)))
```

Use a file with one runnable study. A study's `ok` describes numerical acceptance. Read each assessment's `status` for its engineering verdict. A check can also carry a `summary_line`. An assessed output has a scalar `value` when the solver published a measurement. Use `fea.results` and `fea.field` for field data.
