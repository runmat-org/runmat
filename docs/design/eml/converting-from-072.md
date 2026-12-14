---
description: Convert .part, .assembly, .drawing, .circuit, .circuit.layout and .fea files written for release 0.7.2 to Engineering Model Language (EML) in release 0.7.3, and look up what changed when reading an old file.
keywords: [convert, converter, RunMat 0.7.2, RunMat 0.7.3, old files, runmat 0.7 header, std 1, EML]
---
# Converting from 0.7.2

Releases are still 0.x, and the file formats were expected to change before 1.0. Release 0.7.3 made that change early: `.part`, `.assembly`, `.drawing`, `.circuit`, `.circuit.layout`, `.fea` and `.module` files now share one syntax, Engineering Model Language (EML), so their shape stays stable from here on. Release 0.7.3 reads only EML. A file written for 0.7.2 or earlier gets errors from `runmat check` that name the form to write instead.

Conversion changes how a file is written, never what it describes or computes. Every converted design parses to the same model it had before, and each converted study setting selects the same solver policy. A test in the RunMat repository checks this for every example file.

## Run the converter

In RunMat Desktop, open the project and run **Convert project**. Desktop offers it in a notice when a project holds 0.7.2 files, on each 0.7.2-format problem, and in the command bar. Desktop reads every model file in the project, converts them together in memory, and lists the files it will change. Choose **Convert** to write them all at once; if a write fails, Desktop restores every file it wrote. For a project on RunMat Server, Desktop saves a snapshot named "Before converting to 0.7.3" before writing and one named "After converting to 0.7.3" after, so the project history holds both versions. A local folder project gets no snapshots. Desktop then checks the project and lists any file that still has errors.

From the command line, run the two converter scripts from a checkout of the RunMat repository, one for design files and one for studies:

```sh
node scripts/design/convert.mjs path/to/project
node scripts/fea/convert.mjs path/to/project
```

Each script rewrites the files, the code blocks in Markdown pages, and sources held in Rust and TypeScript string literals. With `--check`, a script writes nothing, lists the files that would change, and exits with status 1 when any would. Comments, blank lines and the layout of unchanged statements stay as they are.

Projects that name materials without declaring them need one more step, once per project:

```sh
node scripts/design/convert.mjs --only=material_table path/to/project
```

It writes each material the project names into the project's `materials.module`, with the density, display color and section lining 0.7.2 gave it, so masses, colors and section views don't change. A name 0.7.2 didn't know gets an empty record, such as `material li_ion_cell = {}`; add its `mass_density` to give the part a mass.

Then check the result:

```sh
runmat check path/to/project
```

Review the diff before you commit it. The converter leaves one form for you to write by hand: an override that replaces a part at a pinned revision (see the table).

## What changed

This table is for reading files written for 0.7.2. The converter makes every change in it except the one marked.

| 0.7.2 | 0.7.3 |
|---|---|
| `runmat 0.7` and `std 1` at the top of each file | No header. `runmat.toml` states the version once: `[package] runmat-version`. |
| `;` between statements on one line | A line break |
| An option written bare, `suppressed` | `suppressed = true` |
| `none` (`package = none`, `drill = none`, `static_correction = none`, `truncation_correction = none`, `compression = none`) | A word for what it selects: `wiring = field`, `drill = no_hole`, `static_correction = off`, `truncation_correction = off`, `compression = uncompressed`. A part with neither `package` nor `wiring = field`, and a through pad with no `drill`, are errors. |
| `expect = at_least_one` | `expect = one_or_more` |
| `publish top = region(…)` | `export top = region(…)` |
| `view hero = { … }` in a part or assembly | `camera hero = { … }`. A drawing view keeps `view`. |
| `use part arm from "./parts" as a { … }`, `use material aluminum from "./materials"`, `use "./lib" as lib`, `use circuit io`, `use sheet buck from "./power" as reg` | `import { arm } from "./parts/arm.part"` with `instance a : arm = { … }`; `import { aluminum } from "./materials"`; `import * as lib from "./lib"`; `import { io } from "./io.circuit"` with `circuit = io` first in the layout; `import { buck as reg } from "./power"`. A second design with the same name from another file is imported as `arm_2`. |
| `import material aluminum from "./aluminum.fea"`, `import geometry bracket …` and `import mesh bracket …`, `import function impactPulse from "./impactPulse.m"` in a study | `import { aluminum } from "./aluminum.module"`, one `import { bracket } from "./bracket.fea"`, `import { impactPulse } from "./impactPulse.m"`. An imported name brings in every top-level declaration of that name. |
| `function.impactPulse`, `function = function.verify_peak` | `impactPulse`, `function = verify_peak` |
| `geometry arm { file = "./arm_study.assembly" … }` | `import { arm_study } from "./arm_study.assembly"` and `geometry arm { design = arm_study … }`, without `units`. STEP, IGES and BREP files keep `file = "…"`. |
| `material steel { elastic { … ; … } }` in a study, or a `.fea` file of materials | `material steel = { elastic = { …, … } }` in a `.module` file, imported by the study. A study's own materials move to `materials.module` beside it. When that module already declares a material of the same name with the same properties, the study imports it from there; a material the module lacks is added to it. A material whose name the module declares with different properties moves to `<study>.materials.module`, and the conversion reports the clash. A material read from the study's CAD file stays in the study. |
| `material = "material.aluminum"`, a material from the built-in table, `material = "Aluminum 6061"` | `material = material.aluminum`, declared in a `.module` and imported; a label becomes `material.aluminum_6061` with the label as its `///` comment. |
| `name = "S355 …"`, `law = "j2_isotropic_linear_hardening"` in a material | `/// S355 …` above the material; `law = j2_isotropic_linear_hardening` |
| `material = { body = …, material = material.pex }` in a part | `assign material.pex to feature.manifold.body` |
| A library `.circuit` of `footprint`, `symbol` and `part` declarations; `use "../library/parts.circuit"` | The same declarations in a `.module` file; `import { "GPS-M12", sot23 } from "../library/parts.module"` |
| `component U2 = { part = "LDO-3V3-SOT23" }`, `variants = { lite = { part = "C0805-10U" } }` | `component U2 : "LDO-3V3-SOT23"`, `variants = { lite = { device = "C0805-10U" } }` |
| `model "NMOS-40V" = { … }` in a circuit simulation; `analysis response = ac { … }` | `spice_model "NMOS-40V" = { … }`; `analysis response : ac = { … }`, `analysis point : op` |
| `connect = [port.IN, net.IN, "R1.1"]`, `"net.+5V"`, `probe = ["net.+5V", "L1.1"]` | `connect [port.IN, net.IN, R1."1"]`, `net."+5V"`, `probe = [net."+5V", L1."1"]` |
| `placement = { placement = offset, offset = { … } }`, `rotation = { rotation = euler, … }`, `size = { size = iso, name = A3 }`, `columns = [{ column = { column = item } }]`, `anchor = { anchor = published, name = mate_face1 }` | `placement = offset(…)`, `rotation = euler(…)`, `size = iso(name = A3)`, `columns = [{ column = item() }]`, `anchor = published(name = mate_face1)`: a field that selects a variant (`placement`, `rotation`, `anchor`, `motion`, `mode`, `size`, `column` and the other variant fields) takes a call, and a record tagged by the field's own name is an error that names the call to write. |
| `override "rib@ribs[7]" { suppressed = true  input.t = 2 mm }` | `overrides = { "rib@ribs[7]" = { suppressed = true, inputs = { t = 2 mm } } }` in the instance record |
| `model = { part = arm, from = "../arm" }`, `{ frame = interface, part = skeleton, from = "../wing", … }`, `family = { kind = part, name = hi_lok, from = "../library" }` | `model = arm`, `part = skeleton`, `family = hi_lok`, each with an import |
| `replace = part(galley, from = "./galley", revision = "B")` | `replace = galley` with `import { galley } from "./galley/galley.part" @ "B"`. Write this one by hand. |
| `sheet "1" = { format = a3, scale = [1, 2] }` and `sheet = "1"` in views and tables | `sheet s1 { format = a3  scale = 1/2  view front = … }`: the sheet block holds its views and tables |
| Bare numbers for drawing positions and board lengths and angles: `at = [100, 80]`, `width = 0.25`, `rotation = 90` | `at = [100, 80] mm`, `width = 0.25 mm`, `rotation = 90 deg` |
| `track`, `arc` and `via` per net in a layout | `route GND = { tracks = [ … ] vias = [ … ] }`; an arc is a track with `mid`; copper with no net goes in `route = { … }` |
| `"${REFERENCE}"` in footprint text | `"{reference}"`; `{{` and `}}` write literal braces. Boards exchanged with other tools keep `${REFERENCE}`. |

## Read next

- [What Engineering Model Language is](/docs/eml)
- [Checks and diagnostics](/docs/eml/checks-and-diagnostics)
