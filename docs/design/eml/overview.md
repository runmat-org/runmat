---
description: Engineering Model Language (EML) describes parts, assemblies, drawings, circuits, boards, studies and shared modules as text files. Learn the file kinds, how EML pairs with MATLAB code, the shared statement forms, and how the files connect.
keywords: [EML, Engineering Model Language, RunMat MCAD, RunMat ECAD, .part, .assembly, .drawing, .circuit, .circuit.layout, .fea, text CAD, code CAD, parametric CAD]
---
# What Engineering Model Language is

Engineering Model Language (EML) is a text format for parts, assemblies, drawings, circuits, boards, simulation studies and the modules shared across them. It is designed to capture electromechanical system definitions and physics models. Each kind of definition has its own file type, and all of them share one grammar: the same values, units, names, imports, comments and statement forms. The editor, the agent and the command line read and write the same text, so a change made in any of them is a reviewable diff.

EML files hold what you design and how you simulate it: geometry, connections, materials, loads and each study's settings. Calculations stay in `.m` files written in MATLAB syntax. An EML file calls a MATLAB function when it needs a computed value, and MATLAB code reads a study's results. [Calling MATLAB from EML](/docs/eml/calling-matlab) shows how a value comes from a function.

## File kinds

| File | Declares | Holds |
|---|---|---|
| `.part` | `part <name> { … }` | One part: inputs, sketches, a feature history, outputs, regions, published values, materials, configurations and PMI. |
| `.assembly` | `assembly <name> { … }` | Occurrences of parts and assemblies, connectors, mates, patterns, mirrors, fasteners, configurations and views. |
| `.drawing` | `drawing <name> { … }` | Sheet formats, sheets, views of a part or an assembly, annotations and tables. |
| `.circuit` | `circuit <name> { … }` | A schematic: sheets, ports, components, nets, buses, net classes, variants and simulation sections. |
| `.circuit.layout` | `layout <name> { … }` | The board for one circuit: outline, stackup, footprints, tracks, vias, pours, rules and fabrication settings. |
| `.fea` | `geometry`, `mesh`, `model`, `study` and other declarations | A simulation study: the geometry it reads, its mesh, materials, loads, steps and outputs. See [.fea files](/docs/eml/files/fea). |
| `.module` | `material`, `footprint`, `symbol`, `part` and other entries | Shared declarations other files import, such as materials or a circuit library's footprints, symbols and parts. Entries written `private` stay in the module. See [.module files](/docs/eml/files/module). |

The file kinds connect in one direction:

```mermaid
flowchart TB
    part[".part: a part"] --> assembly[".assembly: parts placed and mated"]
    assembly --> drawing[".drawing: views and annotations"]
    part --> drawing
    circuit[".circuit: the schematic"] --> layout[".circuit.layout: the board"]
    layout --> assembly
    assembly --> fea[".fea: a study of the exported geometry"]
    part --> fea
```

- An assembly places parts and other assemblies by name. A drawing shows a part or an assembly by name.
- A board reads its circuit: the components, nets and classes come from the `.circuit`, and the layout adds where they go.
- A study imports a part or an assembly and reads its geometry with the region names that part or assembly gives it. A study can also read a STEP file.

These docs call a part or an assembly a *design*: the thing an assembly places, a drawing shows and a study's `design` field names.

## A first file

This part is a plate with three inputs. Every value carries its unit, and the feature names the sketch it extrudes.

```part
// A flat plate. Change the inputs to resize it.
part plate {
    input width : length = 80 mm
    input depth : length = 50 mm
    input thickness : length = 6 mm

    sketch outline on origin.xy {
        l1 = line(start = [0 mm, 0 mm], end = [input.width, 0 mm])
        l2 = line(start = [input.width, 0 mm], end = [input.width, input.depth])
        l3 = line(start = [input.width, input.depth], end = [0 mm, input.depth])
        l4 = line(start = [0 mm, input.depth], end = [0 mm, 0 mm])
    }
    feature body = extrude(profile = sketch.outline, distance = input.thickness)

    output plate = { body = feature.body.body, part_number = "PL-100" }
}
```

## The RunMat version

A project states the RunMat version it needs once, in `runmat.toml`:

```toml
[package]
runmat-version = "0.7.3"
```

When the installed RunMat doesn't meet that requirement, the project reports it once when it opens. A file outside a project is read by the installed RunMat. [Projects and runmat.toml](/docs/get-started/projects) describes the project file.

Comments start with `//` and run to the end of the line. Blank lines and indentation carry no meaning; the formatter (`runmat fmt`) writes four spaces per level and keeps comments and blank lines between statements where they are written.

A doc comment starts with `///` and documents the statement on the next line. Consecutive `///` lines form one comment. The editor shows it when you hover over the name or a reference to it, beside the name in completion, and in the outline:

```part
part bracket {
    /// The width across the flange, set by the mounting rail.
    input width : length = 80 mm
}
```

A blank line or a plain `//` line between a doc comment and its statement detaches the comment, and it then documents nothing.

## Statements

A design file holds one declaration (`part`, `assembly`, `drawing`, `circuit` or `layout`) with a block of statements. A `.fea` file and a `.module` file hold several top-level declarations; [.fea files](/docs/eml/files/fea) and [.module files](/docs/eml/files/module) list them. Most statements have one of three shapes:

| Shape | Example | Used for |
|---|---|---|
| `<word> <name> = <value>` | `feature body = extrude(…)`, `net GND = { global = true }` | Named items: features, outputs, regions, mates, nets, components |
| `<word> <name> on <target> { … }` | `sketch outline on origin.xy { … }` | Blocks that hold their own statements: sketches, sheets, stackups |
| `<field> = <value>` | `part_number = "AX-100"`, `root = main` | Fields of the declaration itself |

These statement forms are shared by every EML file kind that takes them:

| Form | Meaning | Page |
|---|---|---|
| `input <name> : <kind> = <default>` | A parameter that configurations, runs and sweeps may set. | [Values and units](/docs/eml/values-and-units) |
| `let <name> = <value>` | A private named value. | [Values and units](/docs/eml/values-and-units) |
| `import { <name> [as <alias>] } from "<path>" [@ "<pin>"]`, `import * as <alias> from "<folder>"` | Brings parts, assemblies and materials from another file or folder into scope. | [Imports, modules and materials](/docs/eml/imports-and-modules) |
| `export <name> = <value>` | A value, region or frame other files may read. | [Outputs, regions and published values](/docs/mcad/part/regions-and-publish) |
| `link <kind> <item> to "<target>"` | A traceable link to another file: `derived_from`, `verifies`, `supersedes`, `supplier_doc`. | [Outputs, regions and published values](/docs/mcad/part/regions-and-publish#links) |
| `constrain <relation>` | A sketch constraint. | [Sketches and constraints](/docs/mcad/part/sketches) |

## Values, names and references

Values are numbers with units (`80 mm`, `30 deg`, `10 kohm ± 1 %`), strings, words, lists `[…]` and records `{ key = value }`. A reference names an item by its kind and name: `input.width`, `sketch.outline`, `feature.body.face.end`, `net.GND`. The kind keyword in front keeps references unambiguous when two items share a name.

- [Values, units and expressions](/docs/eml/values-and-units) lists the value forms and units.
- [Names and selectors](/docs/eml/names-and-selectors) describes how references reach faces, edges, occurrences, pins and nets.
- [Calling MATLAB from EML](/docs/eml/calling-matlab) shows how a value can come from a `.m` function in the same folder.

## Folders are modules

A file imports every part or assembly it uses: an assembly writes `import { bracket } from "./bracket.part"` at the top and `instance left : bracket` to place the bracket. The path may name the `.part` file itself or the folder that holds it. See [Imports, modules and materials](/docs/eml/imports-and-modules).

## Checking a file

The editor checks a file as you type. The agent and the command line run the same check:

```sh
runmat check board/flight_controller.circuit
```

Every problem has a severity, a code, the place it is written and, for a root cause, the features that failed because of it. See [Checks and diagnostics](/docs/eml/checks-and-diagnostics).

## Read next

- [Values, units and expressions](/docs/eml/values-and-units), the first page of Learn EML.
- A first file for your domain: [First part](/docs/get-started/first-part), [First circuit](/docs/get-started/first-circuit) or [First simulation](/docs/get-started/first-simulation).
- Files written for RunMat 0.7.2: [Converting from 0.7.2](/docs/eml/converting-from-072).
