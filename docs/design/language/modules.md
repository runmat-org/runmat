---
description: In RunMat, a design file names every other design it uses through an import at the top of the file. Import forms, folders and +package folders, aliases, pins and errors.
keywords: [modules, folders, use, packages, +package, imports, name resolution, design reuse, libraries, monorepo CAD]
---
# Folders, modules and imports

A design file names the other designs it uses through imports at the top of the file: `import { plate } from "./plate.part"`. The path names the file that declares the design, or a folder that holds it. An assembly then places the design with `instance <name> : plate = { … }`, and a drawing shows it with `model = plate`. Every `.m` function in a file's folder can still be called with no import.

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

- **Kinds are not written.** Each imported name keeps the kind its file declares it with, and the editor shows it on hover.
- **In an assembly,** `instance <occurrence> : <design> = { … }` places an imported design. Its record holds the placement, configuration and other occurrence fields, and `overrides = { <target> = { … } }` for descendants. See [Occurrences and mates](/docs/mcad/assembly/mates).
- **Drawings, interface frames and fasteners** name an imported design by its local name: `model = hinge_mount`, `to = { frame = interface, part = skeleton, name = wing_ref }`, `fastener = { family = hi_lok }`.
- **Unused imports** of designs are removed when an edit reprints the file.

## Modules and `private`

A `.module` file holds declarations other files import, and nothing else: no geometry, circuits or studies. Today a module holds circuit library entries (`footprint`, `symbol` and `part`); see [Footprints](/docs/ecad/footprints#libraries). A module exports every top-level declaration, and an importer names the ones it uses: `import { "LDO-3V3", sot23 } from "../library/parts.module"`.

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
| A design name with no import | *`platter` is not imported: add `import { platter } from "./platter.part"`* |
| The design is not in the folder | *no `part platter` in `./parts` (did you mean part.plate?)*, at the import |
| Two designs of one kind and name in one folder | an error naming both files |
| Folders that import each other in a cycle | an error at the import that closes the cycle. Shared and skeleton folders must flow one way. |
| A `from` that names neither a design file nor a folder of designs | *`./l_bracket.part` is neither a design file nor a folder in the workspace; did you mean `../l_bracket.part`?*, with the nearest real file or folder when one is close |
| A `from` file that doesn't declare the design | *no `part flange` in `../l_bracket.part`; it holds part l_bracket* |
| A `from` file of another kind | *`../rig.assembly` holds assembly rig, not a part* |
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

## Boards and their circuits

A board file belongs to one circuit and imports it, as other designs do: `import { flight_controller } from "./flight_controller.circuit"` at the top of `flight_controller.circuit.layout`. A circuit reuses another circuit, sheet, interface or net class the same way: `import { power } from "./power/power.circuit"`, or `import { buck as reg } from "./power"` for the sheet `buck` of the circuit in the folder `power`. The layout names the circuit it lays out with its first statement, `circuit = flight_controller`. A circuit imports library entries by name from a module: `import { "LDO-3V3", sot23 } from "../library/parts.module"`. See [Board layout](/docs/ecad/layout).
