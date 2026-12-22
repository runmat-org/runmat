---
description: In Engineering Model Language (EML), a file names every other design, material, module, study declaration and MATLAB function it uses through an import at the top of the file. Import forms, folders and +package folders, aliases, pins, .fea modules and errors.
keywords: [.fea modules, material import, composition, source identity, modules, folders, use, packages, +package, imports, name resolution, design reuse, libraries, monorepo CAD]
---
# Imports, modules and materials

An Engineering Model Language (EML) file names the other parts, assemblies, materials and modules it uses through imports at the top of the file: `import { plate } from "./plate.part"`. The path names the file that declares the part, or a folder that holds it. An assembly then places the part with `instance <name> : plate = { … }`, and a drawing shows it with `model = plate`. Every `.m` function in a file's folder can still be called with no import.

## One folder

This folder holds `plate.part`, a package folder `+hardware/` with `standoff.part`, and `base.assembly`. The assembly imports the plate from its file and the standoff from the package folder.

```part file=plate.part
part plate {
    sketch s on origin.xy {
        l1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])
        l2 = line(start = [80 mm, 0 mm], end = [80 mm, 50 mm])
        l3 = line(start = [80 mm, 50 mm], end = [0 mm, 50 mm])
        l4 = line(start = [0 mm, 50 mm], end = [0 mm, 0 mm])
    }
    feature body = extrude(profile = sketch.s, distance = 6 mm)
    output plate = { body = feature.body.body, part_number = "PL-080" }
}
```

```part file=+hardware/standoff.part
part standoff {
    sketch s on origin.xy {
        c = circle(center = [0 mm, 0 mm], radius = 3 mm)
    }
    feature body = extrude(profile = sketch.s, distance = 10 mm)
    output standoff = { body = feature.body.body, part_number = "SO-M3-10" }
}
```

```assembly file=base.assembly
import { plate } from "./plate.part"
import { standoff } from "./+hardware"

assembly base {
    instance plate : plate
    instance post : standoff = {
        placement = offset(translation = [10 mm, 10 mm, 6 mm])
    }
}
```


## Other folders and packages

A design in another folder is imported from its folder or its file, or reached through a namespace import. Here `fixtures/clamp.part` is placed three ways: from its folder, through the namespace `fx`, and from its file under the local name `clamp_2`.

```part file=fixtures/clamp.part
part clamp {
    sketch s on origin.xy {
        l1 = line(start = [0 mm, 0 mm], end = [20 mm, 0 mm])
        l2 = line(start = [20 mm, 0 mm], end = [20 mm, 12 mm])
        l3 = line(start = [20 mm, 12 mm], end = [0 mm, 12 mm])
        l4 = line(start = [0 mm, 12 mm], end = [0 mm, 0 mm])
    }
    feature body = extrude(profile = sketch.s, distance = 8 mm)
    output clamp = { body = feature.body.body, part_number = "CL-20" }
}
```

```assembly file=fixture.assembly
import * as fx from "./fixtures"
import { plate } from "./plate.part"
import { clamp } from "./fixtures"
import { clamp as clamp_2 } from "./fixtures/clamp.part"

assembly fixture {
    instance plate : plate
    instance clamp_a : clamp = {
        placement = offset(translation = [0 mm, 0 mm, 6 mm])
    }
    instance clamp_b : fx.clamp = {
        placement = offset(translation = [60 mm, 0 mm, 6 mm])
    }
    instance clamp_c : clamp_2 = {
        placement = offset(translation = [120 mm, 0 mm, 6 mm])
    }
}
```

## The forms of `import`

| Form | Brings in |
|---|---|
| `import { plate } from "./plate.part"` | the design `plate` that the file declares |
| `import { clamp } from "./fixtures"` | the design `clamp` from any file in the folder; `..`, `../wing` and `./a/b` work |
| `import { clamp as clamp_c } from "./fixtures/clamp.part"` | the same design under the local name `clamp_c` |
| `import { skeleton } from "//wing/skeleton/skeleton.part"` | a file by its path from the project root |
| `import { skeleton } from "//wing/skeleton/skeleton.part" @ "R3"` | the same, pinned to the released revision `R3` |
| `import { standoff } from "../+hardware/standoff.part"` | a design in a `+hardware/` package folder |
| `import * as fx from "./fixtures"`, then `instance clamp_b : fx.clamp` | a folder under a namespace, and a design through it |
| `import { aluminum } from "./materials"` | a material from another folder |
| `import * as shop from "./shop.module"`, then `shop.oak`, `shop.boss(h = 8 mm)`, `gauges = shop.steel_gauges` | every name a module exports, each under the namespace |

- **Kinds are not written.** Each imported name keeps the kind its file declares it with, and the editor shows it on hover.
- **In `.m` code,** import the declared design name from a `.part`, `.assembly`, `.circuit` or `.fea` file. For example, `import { arm } from "arm.part"` gives access to `arm.inputs.length.si` when the part declares a public length input. Module imports still expose ordinary SI numbers and material records. See [Reading a design in a script](/docs/mcad/scripting#reading-a-design-in-a-script).
- **In an assembly,** `instance <occurrence> : <design> = { … }` places an imported design. Its record holds the placement, configuration and other occurrence fields, and `overrides = { <target> = { … } }` for descendants. See [Occurrences and mates](/docs/mcad/assembly/mates).
- **Drawings, interface frames and fasteners** name an imported design by its local name: `model = hinge_mount`, `to = { frame = interface, part = skeleton, name = wing_ref }`, `fastener = { family = hi_lok }`.
- **Unused imports** of designs are removed when an edit reprints the file.

## Modules and `private`

A `.module` file holds declarations other files import, and nothing else: no geometry, circuits or studies. A module may hold:

| Declaration | Example |
|---|---|
| Material | `material oak = { mass_density = 700 kg/m^3, elastic = { youngs_modulus = 11 GPa, poisson_ratio = 0.35 } }` |
| Input or constant | `input wall_t : length = 3 mm` |
| Feature definition | `feature_def boss { input h : length = 5 mm … }`, called in a part as `boss(h = 8 mm)`; see [Feature definitions](/docs/mcad/part/features#feature-definitions) |
| Weldment profile | `profile rect_20 : rect_tube = { width = 20 mm, height = 20 mm, wall = 1.5 mm }` |
| Gauge or bend table | `table steel_gauges : gauge = { rows = [{ gauge = 16, thickness = 1.519 mm, bend_radius = 1.5 mm, k = 0.44 }] }`, named in a part's `sheet_metal`; see [Gauges and bend tables](/docs/mcad/guides/sheet-metal#gauges-and-bend-tables) |
| Design or drafting rule | `rule shop_k : k_factor = { k = 0.42 }`, a bend rule named in a part's `sheet_metal`. A module may also declare a rule of another type, such as `rule min_wall : minimum_thickness = { value = 1.5 mm }`; no check reads one yet, and the module and each file that imports it say so with a warning. |
| Circuit library entry | `footprint`, `symbol` and `part`; see [Footprints](/docs/ecad/footprints#libraries) |

A module exports every top-level declaration, and an importer names the ones it uses: `import { oak, "LDO-3V3" } from "../library/shop.module"`. A namespace import, `import * as shop from "../library/shop.module"`, brings in every name the module exports, and the file writes each one as `shop.<name>` where it would write a named import's local name. Here `library/shop.module` declares a constant, a feature definition, a gauge table, a bend rule and a material:

```module file=library/shop.module
input wall_t : length = 3 mm
feature_def boss {
    input h : length = 5 mm
    sketch s on origin.xy {
        q1 = line(start = [60 mm, 10 mm], end = [70 mm, 10 mm])
        q2 = line(start = [70 mm, 10 mm], end = [70 mm, 20 mm])
        q3 = line(start = [70 mm, 20 mm], end = [60 mm, 20 mm])
        q4 = line(start = [60 mm, 20 mm], end = [60 mm, 10 mm])
    }
    feature e = extrude(profile = sketch.s, distance = input.h)
}
table steel_gauges : gauge = { rows = [{ gauge = 16, thickness = 1.519 mm, bend_radius = 1.5 mm, k = 0.44 }] }
rule shop_k : k_factor = { k = 0.42 }
material oak = { mass_density = 700 kg/m^3, elastic = { youngs_modulus = 11 GPa, poisson_ratio = 0.35 } }
```

A part in `designs/` reads all five through the namespace `shop`:

```part file=designs/plate.part
import * as shop from "../library/shop.module"

part plate {
    let rim = shop.wall_t * 2
    sketch s on origin.xy {
        l1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])
        l2 = line(start = [80 mm, 0 mm], end = [80 mm, 50 mm])
        l3 = line(start = [80 mm, 50 mm], end = [0 mm, 50 mm])
        l4 = line(start = [0 mm, 50 mm], end = [0 mm, 0 mm])
    }
    feature body = extrude(profile = sketch.s, distance = 6 mm)
    feature boss1 = shop.boss(h = 8 mm, mode = add)
    sheet_metal = { gauges = shop.steel_gauges, gauge = "16", bend_table = shop.shop_k }
    output plate = { body = feature.body.body, material = shop.oak }
}
```

Both forms resolve the same way, so `shop.boss(h = 8 mm)` and `boss(h = 8 mm)` after `import { boss }` make the same feature. A weldment profile is imported by name (`import { rect_20 }`), since a member group's `profile` field also names sketches. A module may import other modules and pass names on with `export { s235 } from "./steel.module"`; an importer of the first module can then import `s235` from it.

### Materials

```module
/// White oak, air dry
material oak = {
    mass_density = 700 kg/m^3
    elastic = { youngs_modulus = 11 GPa, poisson_ratio = 0.35 }
    thermal = { conductivity = 0.17 W/(m*K), specific_heat = 1700 J/(kg*K) }
    color = "#a0703c"
    section_lining = wood
    source = "Wood Handbook, FPL-GTR-282, Table 5-3a"
}
material oak_dry = { extends = oak, mass_density = 650 kg/m^3 }
```

- **Fields:** `mass_density`, the groups `elastic`, `orthotropic_lamina`, `rayleigh_damping`, `thermal`, `acoustic`, `porous`, `fluid`, `electrical` and `plastic`, and `extends`, `color`, `section_lining` and `source`. The property names and groups are the `.fea` material block's. Each property has the dimension the property registry gives it, so `mass_density = 7 GPa` is an error.
- **Display.** `color = "#a0703c"` is the color a part or body made of the material draws in, in the editor and in exported 3MF and glTF files; `#RRGGBBAA` adds opacity. `section_lining = wood` is the lining a drawing's section view draws in a cut through it: `general` (the default), `steel`, `concrete`, `wood`, `insulation`, `rigid_insulation`, `gypsum` or `earth`. A material without a `color` draws in the default grey. Both come from the declaration only, never from the material's name. Interference checks leave out bodies whose material is lined `insulation`, since batts and loose fill give way around a pipe or cable.
- **`extends = oak`** copies `oak`, then applies this material's fields. A field inside a group replaces one property: `oak_dry` above keeps `oak`'s elastic and thermal properties. `extends` names a material of the same module or one the module imports. A cycle is an error that names the chain.
- **No defaults.** A material holds what it writes and what it extends. A part's mass needs `mass_density`; a part whose material has none reports its mass as unknown, *material `foam` (lib/shop.module) has no `mass_density`*.
- **Every material is declared.** There is no built-in table of material names. A part, assembly or member group that names a material the file doesn't import is an error, *material `steel_1018` is not declared*. The editor's quick fix adds the material to the project's `materials.module` (the nearest one in the file's folder or above it, or a new one beside the file) and imports it. A material from the picker's list gets its density, color and section lining; any other name gets an empty record to fill in. Choosing a material in the editor's material picker makes the same two edits: the declaration goes into the project's `materials.module`, unless that module already declares the material, and the part imports it.
- **Using a material:** a part imports it and names it on an output, `import { oak } from "//lib/shop.module"`, then `output top = { body = feature.body.body, material = material.oak }`. The material's `mass_density` sets the part's mass. A part passes on the materials it imports, so a study or an assembly that imports `oak` from the part gets the same material.
- **One name, two modules:** a material is its declaration, the module file and the name together. Two modules can each declare `steel` with different fields. In an assembly whose parts import different `steel` declarations, each occurrence draws, sections and weighs by the declaration its own part imports. An occurrence's `material = material.steel` names the declaration the assembly imports, and that declaration's `mass_density` sets the occurrence's mass unless the part has its own `density` property. One file can't import both under one name: the second import is an error that names both modules, and its quick fix gives it a local name, `import { steel as steel_shop } from "./shop.module"`.
- **In the editor,** hovering `material.oak` shows the material's properties, its `extends` chain and its `///` comment, and go to definition opens the declaration in the module. Completion inside a material offers its fields, or a group's properties inside a group record. After `material = ` in a part or assembly, completion lists the materials the file imports, then the ones the project's `materials.module` declares (choosing one adds the import), then the picker's materials marked *library, not declared*; the quick fix declares a library material after you choose it.

### Constants and profiles

A part or assembly that imports a module's `input` reads it as a constant of its own. In this project, `runmat.toml` marks the root that a `//` path starts at, and `lib/shop.module` declares a constant and a weldment profile:

```toml file=runmat.toml
[package]
runmat-version = "0.7.3"
```

```module file=lib/shop.module
input wall_t : length = 3 mm
profile rect_20 : rect_tube = { width = 20 mm, height = 20 mm, wall = 1.5 mm }
```

```part file=stand.part
import { wall_t, rect_20 } from "//lib/shop.module"

part stand {
    let rim : length = wall_t * 2
    sketch feet on origin.xy {
        front = line(start = [0 mm, 0 mm], end = [400 mm, 0 mm])
        rear = line(start = [0 mm, 300 mm], end = [400 mm, 300 mm])
    }
    feature frame = weldment.structural_member(
        groups = [{ sketch = feet, segments = [front, rear], profile = rect_20 }]
    )
}
```

- **Inputs:** an imported input reads like a let: `wall_t`, alone (`distance = wall_t`) or inside an expression (`wall_t * 2`), or `let.wall_t`. The formatter writes it as `wall_t`, the name its import gives it. Its value is checked against its declared kind where the module declares it, so `input wall_t : length = 3 kg` fails as a unit mismatch. It needs a number or a quantity as its value. A file that also declares an input or let of the same name gets an error on the import line.
- **Profiles:** a member group's `profile = rect_20` takes the imported profile's family and sizes; the part is the same as one that writes `profile = rect_tube(width = 20 mm, height = 20 mm, wall = 1.5 mm)`. Printing the part writes `profile = rect_20` back.
- Imported feature definitions and tables are read and checked in the module, but parts don't use them yet.

### `private`

`private` before a declaration keeps it out of the file's interface:

- **In a module,** a private entry serves the module's own declarations. `private footprint pad_test = { … }` can be a package of the module's parts, and an import of `pad_test` is an error that names the module.
- **In a part or assembly,** inputs are part of the interface, so an assembly can set them on an instance. `private input wall : length = 2 mm` is set only by the file itself and its configurations: an instance that sets `wall` is an error, *input `wall` is private to `bracket.part`; only that file sets it*.

`private` goes only before a declaration. Anywhere else it is an error that shows the form, `private input t : length = 3 mm`.

## How a name resolves

1. **A local name.** A name in a design position (an instance's type, a drawing's `model`) must come from an import of the file; otherwise the error names the import to add.
2. **The import's path.** The folder or design file it names, relative to the referring file, or from the project root with `//`.
3. **`.m` functions.** Every `.m` function in the referring file's folder (including `private/`) is in scope with no import. A `.m` function outside the folder comes from the MATLAB path, as in MATLAB: the project's source roots, its dependencies, then `+pkg` folders as `pkg.fn`.

## Errors

| Problem | Diagnostic |
|---|---|
| An imported table or rule with the name of a built-in one (`steel`, `aluminum`, `din6935`) | information at the import: *the imported `steel` takes the place of the built-in gauge table `steel`; import it under another name (`import { steel as shop_steel }`) to use the built-in one*. The import is used. |
| A `rule` of a type no check reads yet (`minimum_thickness`) | a warning at the rule's name in the module and at each import of it: *rule `min_wall` is a `minimum_thickness` rule, which is not used by any check yet; a part reads only bend rules (`k_factor`, `din6935`, `bend_deduction`, `bend_allowance`)*. Naming it as a part's `bend_table` is an error with the same text. |
| A design name with no import | *`platter` is not imported: add `import { platter } from "./platter.part"`* |
| The design is not in the folder | *no `part platter` in `./parts` (did you mean part.plate?)*, at the import |
| Two designs of one kind and name in one folder | an error naming both files |
| Folders that import each other in a cycle | an error at the import that closes the cycle. Shared and skeleton folders must flow one way. |
| A `from` that names neither a design file nor a folder of designs | *`./l_bracket.part` is neither a design file nor a folder in the workspace; did you mean `../l_bracket.part`?*, with the nearest real file or folder when one is close |
| A `from` file that doesn't declare the design | *no `part flange` in `../l_bracket.part`; it holds part l_bracket* |
| A `from` file of another kind | *`../rig.assembly` holds assembly rig, not a part* |
| A module that doesn't declare the name | *`/lib/shop.module` declares no `titanium`*, or *`oka` is not declared in `/lib/shop.module`; did you mean `oak`?* when an export is close. The quick fix writes the suggestion on the import. |
| Two imports that give one local name | *`steel` is imported from "./materials.module" and from "./shop.module": these are two declarations, so give this one its own name (`import { steel as steel_shop } from "./shop.module"`)*. The quick fix adds the `as`. |
| A design named by a `file` key (`file = "arm.part"`, `model = { file = … }`) | an error at the reference. Import the design and write its name, such as `model = arm`. STEP sources keep their file paths. |

This assembly names a file in a `parts/` folder that doesn't exist, so the check stops at the import and suggests `./plate.part`:

```part file=plate.part
part plate {
    sketch s on origin.xy {
        c = circle(center = [0 mm, 0 mm], radius = 10 mm)
    }
    feature body = extrude(profile = sketch.s, distance = 2 mm)
    output plate = { body = feature.body.body }
}
```

```assembly file=by_file.assembly fails
import { plate } from "./parts/plate.part"

assembly by_file {
    instance base : plate
}
```

## Printing and edits

Structured edits from the editor's commands and the agent reprint an assembly or drawing in the forms above.

## Studies: .fea files as modules

Each `.fea` file is a module. A module may declare several geometries, meshes, models, studies, sweeps and execution policies. Materials live in `.module` files, which a study imports from. There is no one-study-per-file rule and no file-wide include.

A top-level declaration has a kind, a name and a body:

```fea fragment
mesh bracket on geometry.bracket {
    tetrahedra {
        order = quadratic
        target_size = 5 mm
        maximum_deviation = 0.1 mm
    }
}
```

[References in .fea files](/docs/eml/names-and-selectors#references-in-fea-files) covers how declarations are named.

### Import declarations by name

An import lists the names it takes from another file:

```fea
import { bracket } from "./geometry/bracket.fea"
import { aluminum, steel } from "./materials/library.module"
import { mounting as base_mounting } from "./models/mounting.fea"
```

From a `.fea` file, an imported name brings in every top-level declaration of that name in the file, each in its own namespace. If `bracket.fea` declares both `geometry bracket` and `mesh bracket`, the first line above makes `geometry.bracket` and `mesh.bracket` available. References keep the namespace, as they do for local declarations: `material.aluminum`, `model.base_mounting`.

`name as alias` gives the name a different local name in every namespace. The third line makes the imported model available as `model.base_mounting`.

The import takes only the names it lists. In a `.fea` file, imports precede local declarations, and there are no wildcard imports. Each path appears on one import line, which lists every name taken from that file.

Paths are resolved relative to the importing file and must remain inside the admitted project or dependency source graph. The check reports an error for a name the file does not declare, an import cycle, a path outside the project, and source bytes that changed after the project revision was frozen.

0.7.2 files named a kind on each import, as in `import material aluminum from "./aluminum.fea"`. That form is an error in 0.7.3, and the message gives the import to write in its place. The [converter](/docs/eml/converting-from-072) rewrites these lines.

### Materials in a study

A study's materials are declared in a `.module` file and imported by name:

```module file=materials.module
/// Aluminum 6061-T6, rolled plate
material aluminum_6061 = {
    mass_density = 2700 kg/m^3
    elastic = { youngs_modulus = 68.9 GPa, poisson_ratio = 0.33 }
}
```

```fea fragment
import { aluminum_6061 } from "./materials.module"

model bracket {
    assign material.aluminum_6061 to geometry.part.region.body
}
```

The study names each material `material.<name>`, as it would a local declaration, and `name as alias` gives it a local name. The check reports a name the module does not export, a `private` material, a name that is not a material (an `input` or a `profile`) and an `extends` cycle at the import. A property the module writes with the wrong dimension is reported in the module. Parts, assemblies and circuits read the same `.module` files, so a material declared once has the same properties in a design and in a study.

A `material` declaration in a `.fea` file is an error in 0.7.3, and the message gives the module form to write. A material read from the study's CAD file, `material x from geometry.g.cad_material("…") { … }`, stays in the study, because it names the study's geometry. The [converter](/docs/eml/converting-from-072) moves materials into `.module` files.

### A MATLAB function in a study

A study imports a function defined in a `.m` file the same way:

```fea
import { impactPulse } from "./impactPulse.m"
```

The `.m` extension makes the name a `.m` function. A study names the function by its bare name, without a namespace:

```fea
generated by impactPulse {
    arguments { peak = 1 kN }
}
```

The file must provide the named function entrypoint with a compatible typed signature. A script, an ambiguous definition, unapproved effects, or a changed source digest fails before numerical execution. Writing `function.impactPulse` is an error that names the bare form. See [In a .fea file](/docs/eml/calling-matlab#in-a-fea-file) for generated signals and geometry.

A function cannot take the name of a `.fea` word, such as `linear`, `static` or `mm`, because a bare word keeps one meaning in every `.fea` file. Import such a function under another name:

```fea
import { linear as linear_ramp } from "./linear.m"
```

### A part or assembly in a study

A geometry reads an MCAD part or assembly through an import:

```fea
import { arm_study } from "./arm_study.assembly"

geometry arm {
    design = arm_study
    region arm : solid { select name "arm"; expect exactly_one }
}
```

A `.part` or `.assembly` path imports the design that file declares, and the import must list that design's name. `arm_study.assembly` declares `assembly arm_study`, so the import lists `arm_study`. With `as`, the geometry uses the local name: `import { arm_study as arm } from "./arm_study.assembly"` and `design = arm`. The geometry's `design` field takes the name, not a path, and the geometry writes no `units`.

A design import binds the name in the importing file only. Another `.fea` file that needs the same part or assembly imports it from its `.part` or `.assembly` file. 0.7.2 files named the design file with `file = "./arm_study.assembly"`. That form is an error in 0.7.3, and the message gives the import and `design` field to write. STEP, IGES and BREP files keep `file = "…"`. See [Parts and assemblies](/docs/simulation/geometry#parts-and-assemblies) for how the study reads the part or assembly.

### Composition is explicit

A model may include another model:

```fea
import { mounting } from "./mounting.fea"

model bracket {
    include model.mounting
}
```

Inputs on the included model are bound by name. Composition retains the defining module for every object and rejects cycles, duplicate physical ownership, and conflicting assignments. Source order does not define precedence.

### Source identity

The compiler records each logical module path, source digest, declaration span, imported symbol, and resolved dependency. The digests include each `.module` the study imports materials from and each module or part read to resolve them, so a change to a material changes the study's identity. Workers receive the resulting typed contracts and content-addressed artifacts; they do not receive source text and do not resolve imports again.

## Boards and their circuits

A board file belongs to one circuit and imports it, as other designs do: `import { flight_controller } from "./flight_controller.circuit"` at the top of `flight_controller.circuit.layout`. A circuit reuses another circuit, sheet, interface or net class the same way: `import { power } from "./power/power.circuit"`, or `import { buck as reg } from "./power"` for the sheet `buck` of the circuit in the folder `power`. The layout names the circuit it lays out with its first statement, `circuit = flight_controller`. A circuit imports library entries by name from a module: `import { "LDO-3V3", sot23 } from "../library/parts.module"`. See [Board layout](/docs/ecad/layout).

## Read next

- [Calling MATLAB from EML](/docs/eml/calling-matlab)
- [.module files](/docs/eml/files/module)
