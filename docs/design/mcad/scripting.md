---
description: Drive RunMat MCAD designs from MATLAB-language code. Compute design values in .m functions, regenerate a part at chosen input values for one run, and sweep inputs from a script with cad.evaluate, cad.study and cad.check, under runmat test.
keywords: [scripting, sweeps, parameter sweep, design of experiments, MATLAB, .m script, cad.evaluate, cad.study, cad.check, cad.inputs, parfor, runmat test, design automation, what-if]
---
# Scripting and sweeps

MATLAB-language code works with a design in three ways:

- **Inside the design:** a value in a `.part` calls a `.m` function, and the part regenerates when the function's inputs change.
- **One run at chosen inputs:** a tool call regenerates a part or an assembly at input values for that run and leaves the file unchanged.
- **From a script:** a `.m` script sets inputs, regenerates the design, reads its mass and published values, runs a study on it, and checks the results against limits, in a loop or a `parfor` sweep.

In every case the design file stays the one description of the design. A run uses the same regeneration as the editor's Rebuild.

## Values from functions

A `let` or a feature parameter can call a function in the part's folder, `private/`, or a `+package` above it, with named arguments:

```part fragment
let base = camBaseRadius(lift = input.lift, rise = input.rise, max_pressure = input.max_pressure) as m
```

The Desktop and the browser run the function in the RunMat runtime and regenerate the part with its result. The Outline's Values folder lists each value, marks the computed ones, and links each to its function's file. See [Calling MATLAB from RML](/docs/rml/calling-matlab) for resolution, units, determinism and caching.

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

A `.m` script or function imports a part, an assembly or a module with the same import line a design file uses:

```matlab
import * as arm from "mechanical/arm/arm.part"
import { carbon_fiber, wall_t as t } from "materials.module"

L = arm.inputs.length;                 % 0.0882 (m)
rho = carbon_fiber.mass_density;       % kg/m^3
fprintf("arm: %.1f g\n", arm.mass * 1e3);
```

- **Paths** resolve as in design files. A plain, `./` or `../` path is relative to the folder of the file that holds the import, or to the working folder at the command line. A `//` path starts at the project root, the outermost folder above that file that holds a `runmat.toml`: `import { oak } from "//lib/shop.module"` reads `lib/shop.module` at the root wherever the script is. Without a `runmat.toml` above it, a `//` import stops the script with *`//lib/shop.module` is root-relative, and no runmat.toml marks the project root*.
- **`import * as arm`** binds `arm` to a struct of the whole file. A module gives one field per exported input and material. A part or an assembly gives `path`, `inputs` (each public input at its default) and `materials` (the materials it imports). It also gives `mass`, `volume`, `cg` (1×3) and `inertia` (3×3, about `cg`) when RunMat can regenerate the design in process, which the Desktop and the CLI do.
- **`import { a, b as c }`** binds each name to its value. A part offers its public inputs and the materials it imports; a module offers what it exports.
- **Values are in SI units:** an input of `88.2 mm` reads as `0.0882`. A material is a struct of its properties, with groups as nested structs (`steel.elastic.youngs_modulus`) and `color` and `source` as text.
- **Errors:** a missing file, a name the file doesn't offer, or a feature definition, profile, table or rule (which have no value in `.m` code) stops the script at the import line, with a message such as *import: `materials.module` has no `wal_t`: it offers `carbon_fiber`, `wall_t`; did you mean `wall_t`?*
- **MATLAB's `import pkg.fn` and `import pkg.*`** keep their meaning. RunMat reads a line as a design import only when it has `* as` or `{ … }` and a quoted `from` path.
- **In the editor,** hover on an imported name shows its kind, its `///` comment and its value; completion offers a file's names inside `{ }` and a struct's fields after `arm.` or `arm.inputs.`; go to definition opens the declaration. An import whose file or name doesn't resolve is marked on the line. This works in the Desktop and in the browser, where the editor loads the imported files for the language server.

The import reads a design at its defaults. To regenerate it at other input values, use `cad.evaluate`, below.

## Sweeps from a script

The `cad` functions call the same tools from MATLAB-language code [not yet in the current release](pending:design.tools.cad-matlab-api).

| Function | Does |
|---|---|
| `r = cad.evaluate(path, Set=…, Configuration=…, Density=…)` | Regenerates a `.part` or `.assembly` with `Set` applied and returns a result struct. |
| `s = cad.study(path, Set=…)` | Runs a `.fea` study, whose own inputs flow to the part it names, and returns its checks and fields. |
| `cad.check(r, Name=Limit…)` | True when the run regenerated with no error and every limit holds. With no output it throws `cad:limitFailed`, naming each failed limit with its value. |
| `cad.inputs(path)` | A table of the design's inputs: name, kind, unit, default, minimum, maximum and the configurations that override each. |

`Set` takes a struct or name/value pairs. A value is a quantity string (`"3.5 mm"`) or a number in SI units (`0.0035`).

The result of `cad.evaluate` holds the run's values in SI units:

| Field | Holds |
|---|---|
| `r.inputs` | every input's value for this run |
| `r.mass`, `r.volume`, `r.area` | kg, m³, m² |
| `r.cg`, `r.inertia` | the center of gravity (1×3, m) and the inertia about it (3×3, kg·m²) |
| `r.bbox` | the bounding box's min and max corners (2×3, m) |
| `r.published` | the design's published plain values |
| `r.parts` | assemblies: a table of occurrence, design, mass and center of gravity |
| `r.diagnostics`, `r.ok` | the run's diagnostics, and whether it regenerated with no error |

### Mass against thickness

```matlab
t = (2.5:0.25:4) * 1e-3;            % m
m = zeros(size(t));
parfor k = 1:numel(t)
    r = cad.evaluate("mechanical/arm/arm.part", Set={"thickness", t(k)});
    m(k) = r.mass;
end
plot(t * 1e3, m * 1e3, "o-"); xlabel("Thickness (mm)"); ylabel("Mass (g)");
yline(18, "--", "limit");
```

Each `parfor` iteration regenerates on its own worker. A point with the same sources and inputs as an earlier run comes from the regeneration cache.

### A study at each point

`cad.study` runs a study whose geometry block names the part by symbol and binds its inputs, so the part regenerates at each point with no export step [not yet in the current release](pending:design.fea.part-geometry):

```matlab
t = [2.5 3 3.5] * 1e-3;
f1 = zeros(size(t));
parfor k = 1:numel(t)
    s = cad.study("simulation/arm_modal.fea", Set={"arm_thickness", t(k)});
    f1(k) = s.checks{"first_flap", "value"};
end
```

### Limits under `runmat test`

A test function checks a design against its limits. `runmat test` reports a failed `cad.check` as a test failure with the limit and the value:

```matlab
% tests/test_arm.m
function test_arm
    r = cad.evaluate("mechanical/arm/arm.part");
    cad.check(r, Mass=[0 0.018]);      % fails above 18 g
    s = cad.study("simulation/arm_modal.fea");
    cad.check(s);                      % every study check passes
end
```

## Next

- [Calling MATLAB from RML](/docs/rml/calling-matlab) covers values computed in `.m` code.
- [Formatting, editor and agent tools](/docs/rml/tools) lists every design tool and its inputs.

## Read next

- [Draw a schematic](/docs/ecad/guides/draw-a-schematic)
- [Lay out a board](/docs/ecad/guides/lay-out-a-board)
