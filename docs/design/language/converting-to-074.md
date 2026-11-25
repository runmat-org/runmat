# Converting design files to 0.7.4

RunMat 0.7.4 reads one syntax across `.part`, `.assembly`, `.drawing`, `.circuit` and `.circuit.layout` files, and it reads only that syntax. A file written for 0.7.2 or earlier starts with the lines `runmat 0.7` and `std 1`, and RunMat reports those lines as errors until the file is converted.

Conversion changes how a file is written, never what it describes: every converted example parses to the same model it had before, and a test in the RunMat repository checks this for every design file in the examples.

## Convert files from the command line

The converter is a Node.js script in the RunMat repository. It rewrites design files, design code blocks in Markdown, and design sources inside Rust and TypeScript string literals:

```sh
node scripts/design/convert-074.mjs path/to/project
```

With `--check`, it writes nothing, lists the files that would change, and exits with status 1 when any would. Comments, blank lines and the layout of unchanged statements stay as they are.

## What changes

| Before (0.7.2) | After (0.7.4) |
|---|---|
| `runmat 0.7` and `std 1` at the top of each file | No header. The project's `runmat.toml` states the RunMat version once, in `[package] runmat-version`. |
| `extrude(profile = sketch.s1, distance = 10 mm, suppressed)` | `extrude(profile = sketch.s1, distance = 10 mm, suppressed = true)`: an option is always `name = true`. |
| `expect = at_least_one` | `expect = one_or_more`, the spelling `.fea` studies use. |
| `publish top = region(region = top)` | `export top = region(region = top)` |
| `view hero = { from = [0.8, 0.6, 0.4], up = [0, 0, 1] }` in a part or assembly | `camera hero = { from = [0.8, 0.6, 0.4], up = [0, 0, 1] }`. A drawing view keeps the word `view`. |
| `model "NMOS-40V" = { library = "esc.lib", subckt = NMOS40, pins = [D, G, S] }` in a circuit simulation | `spice_model "NMOS-40V" = { … }` |
| `component U2 = { part = "LDO-3V3-SOT23" }` | `component U2 : "LDO-3V3-SOT23"`: the library entry is the component's type. Other fields follow in a record, as in `component R1 : "R0402-10K" = { value = 10 kohm }`. An MPN that is a plain identifier needs no quotes. |
| `variants = { lite = { part = "C0805-10U" } }` in a component | `variants = { lite = { device = "C0805-10U" } }`: an alternate fitting names its library entry with `device`. |
| `analysis response = ac { from = 1 Hz, to = 100 kHz, points = 100 }` | `analysis response : ac = { from = 1 Hz, to = 100 kHz, points = 100 }`, and `analysis point : op` for an operating point |
| `material = "material.aluminum"` | `material = material.aluminum`: a material is named by a reference, never by a string. |
| `material = { body = feature.manifold.body, material = material.pex }` in a part | `assign material.pex to feature.manifold.body`: a body's own material is a relation. |
| `connect = [port.IN, net.IN, "R1.1"]` | `connect [port.IN, net.IN, R1."1"]`: a connection is a relation, and every endpoint is a reference. |
| `"net.+5V"`, `"U1.A.IN+"` as endpoints | `net."+5V"`, `U1."A.IN+"`: a name or pin that is not an identifier is a quoted segment of the reference. |
| `placement = { placement = offset, offset = { translation = [44 mm, 52 mm, 24 mm] } }` | `placement = offset(translation = [44 mm, 52 mm, 24 mm])` |
| `rotation = { rotation = euler, yaw = 56.3 deg }` | `rotation = euler(yaw = 56.3 deg)` |
| `columns = [{ column = { column = item } }]` in a BOM table | `columns = [{ column = item() }]`: a column with no settings is a call, so the entry doesn't read as a record tagged by its first field. |
| `use part arm from "./parts" as a { … }` in an assembly | `import { arm } from "./parts/arm.part"` at the top of the file and `instance a : arm = { … }`. The converter finds the file that declares the design in the folder, in the file's own folder (`use part arm as a`) and in a package folder (`from hardware`). A second design with the same name from another file is imported as `arm_2`. |
| `override "rib@ribs[7]" { suppressed = true  input.t = 2 mm }` in an occurrence | `overrides = { "rib@ribs[7]" = { suppressed = true, inputs = { t = 2 mm } } }` in the instance's record |
| `use material aluminum from "./materials"`, `use "./lib" as lib` at the top of a file | `import { aluminum } from "./materials"`, `import * as lib from "./lib"` |
| `model = { part = arm, from = "../arm" }` in a drawing view | `model = arm`, with `import { arm } from "../arm/arm.part"` |
| `{ frame = interface, part = skeleton, from = "../wing", name = top }` | `{ frame = interface, part = skeleton, name = top }`, with `skeleton` imported |
| `family = { kind = part, name = hi_lok, from = "../library" }` | `family = hi_lok`, with `hi_lok` imported |
| `replace = part(galley, from = "./galley", revision = "B")` in an override | `replace = galley`, with `import { galley } from "./galley/galley.part" @ "B"`. Write this one by hand; the converter leaves it. |
| `use circuit io` at the top of a board | `import { io } from "./io.circuit"`, and `circuit = io` as the first statement of the layout block |
| `use sheet buck from "./power" as reg` in a circuit | `import { buck as reg } from "./power"` |
| `use "../library/parts.circuit"` in a circuit | `import { "GPS-M12", sot23 } from "../library/parts.module"`: the converter imports the library entries the file names. |
| A library `.circuit`: `footprint`, `symbol` and `part` declarations and no `circuit` | The same declarations in a `.module` file of the same name. The converter renames the file, and the imports that name it name the `.module`. |
| A `.fea` file that holds only `material` declarations | The same materials as records in a `.module` file of the same name: `material copper { thermal { … } }` becomes `material copper = { thermal = { … } }`. The converter renames the file, and the imports that name it name the `.module` (rule `materials`). |
| `sheet "1" = { format = a3, scale = [1, 2] }` in a drawing, and `sheet = "1"` in its views and tables | `sheet s1 { format = a3  scale = [1, 2]  view front = …  table bom = … }`: the sheet is a block that holds its views and tables, and they no longer name it. A sheet named by a number is named `s<number>`; its number in the title block is its position. |
| `at = [100, 80]` and `scale = [1, 2]` in a drawing | `at = [100, 80] mm` and `scale = 1/2`: a sheet position carries its unit, and a scale is a fraction. |
| `at = [10.5, 20]`, `width = 0.25` and `rotation = 90` in a layout, and lengths in footprints and symbols | `at = [10.5, 20] mm`, `width = 0.25 mm` and `rotation = 90 deg`: every board length and angle carries its unit. |
| `track GND = { … }`, `arc SW = { … }` and `via GND = { … }` in a layout | `route GND = { tracks = [ … ] vias = [ … ] }`: each net's copper is one route, with one track or via per line, and an arc is a track with `mid`. Copper with no net goes in `route = { … }`. |
| `probe = ["net.+5V", "L1.1"]`, `max = "RO.2"` in a simulation | `probe = [net."+5V", L1."1"]`, `max = RO."2"`: a simulation names its nets and pins by reference. |
| `size = { size = iso, name = A3 }`, `source = { source = scale }` in a sheet format, `plane = { plane = explicit, … }` in a mirror, `datum = { datum = feature, … }` | `size = iso(name = A3)`, `source = scale()`, `plane = explicit(…)`, `datum = feature(…)`: a field that holds a plain value in other records writes its variant as a call, one with no settings included. |
| `package = none` in a part wired in the field | `wiring = field`. Design files have no `none`: an absent value is a field left out, and a part with neither `package` nor `wiring = field` is an error. |
| `drill = none` in a footprint pad that goes through the board | `drill = no_hole`. A through pad with no `drill` is an error, so a forgotten hole is caught. |
| `material = material.aluminum_2024` with no declaration (0.7.2 read the density from a built-in table of names) | `import { aluminum_2024 } from "../materials.module"` and `material aluminum_2024 = { mass_density = 2780 kg/m^3, color = "#c7ccd4" }` in the project's `materials.module`. 0.7.4 has no material table: a material that no import declares is an error. Run `node scripts/design/convert-074.mjs --only=material_table <project folder>` once per project. It writes only the materials the project names, each with the density, display color and section lining that 0.7.2 gave it by its name, so masses, colors and section views don't change. 0.7.4 reads a material's color and section lining from its declaration only. A name the table didn't know gets an empty record, `material li_ion_cell = {}`, since its mass was unknown before; add its `mass_density` to give the part a mass. A material the module already declares keeps that declaration. A material written as a label, `material = "Aluminum 6061"`, becomes the name `material.aluminum_6061`, declared with the label as its `///` comment. |
| `text([0, 0] mm, "${REFERENCE}")` on a footprint's fabrication or silkscreen layer | `text([0, 0] mm, "{reference}")`: placeholders in text use one syntax in every file type, as a drawing note's `{part_number}` does. `${VALUE}` becomes `{value}`, and a literal brace is written `{{` or `}}`. Boards exchanged with other tools keep `${REFERENCE}`; the importer and exporter translate it. A path such as `model = "${RUNMAT_3DMODELS}/x.step"` stays as written. |
| `;` between two statements on one line | A line break |

A variant inside a value is written as a call to the variant: `placement`, `rotation`, `spacing`, `when`, `anchor`, `motion` and the feature options (`extent`, `mode`, `layout`, `end`) take this form. A record whose fields name another record's kind stays a record.

## How records and lists are laid out

The formatter writes one printed form, and the converter writes the same one:

- A record on one line separates its entries with `, `. Written over several lines, a record has one entry per line and no commas:

  ```text
  part plate {
      output plate = {
          body = feature.body.body
          part_number = "PL-100"
          material = material.aluminum
      }
  }
  ```

- A call or a list written over several lines has one item per line, each followed by a comma, including the last.
- A record entry ends at the end of its line once its value is complete. A line that ends with an operator, `=`, `,` or an open bracket continues on the next line.
- Strings use double quotes. `'…'` is an error.
