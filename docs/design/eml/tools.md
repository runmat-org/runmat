---
description: The design tools the RunMat agent, MCP clients and scripts call over parts, assemblies, drawings, circuits and boards, the runmat command line for checks and exports, and the editor's language server features and safe rename across .fea and .m files.
keywords: [agent tools, language server, rename symbol, formatting, MCP, design.check, design.inspect, design.export, design.propose_edit, command line, CLI, automation, CI]
---
# Formatting, editor and agent tools

One set of tools works on every Engineering Model Language (EML) file kind. The in-app agent calls them, MCP clients see them in the server's tool list, and the `runmat` command line runs the checks and exports from scripts. Each tool is a pure function of its input and the files it reads, so the editor, the agent, the server and a CI job get the same answer from the same files.

## Tools

| Tool | What it does |
|---|---|
| `design.check` | Regenerates a file and returns the editor's diagnostics: root causes, the features that failed because of each, source ranges, and the resolved inputs. |
| `design.inspect` | Named faces, regions, published values, inputs, features, mates, the BOM, mass properties, components, nets and rooms, filtered by name or path. `set` regenerates with input values for one run without editing the file: `{"set": {"thickness": "3.5 mm"}}`. |
| `design.render` | A PNG of a view, by named view or camera, in a display mode. |
| `design.drc`, `design.erc` | A board's and a circuit's rule violations: rule, objects, location and source range. |
| `design.simulate` | Runs a circuit's simulation section and returns its measures against their limits. |
| `design.import` | KiCad projects, XML schematics and boards, and STEP files in, as EML sources staged for review, with a report of what did not carry over. |
| `design.export` | STEP, STL, 3MF, glTF, DXF and DWG, PDF drawing sheets, KiCad out, a board's fabrication set, and KiCad, SPICE, EDIF and IPC-D-356A netlists. |
| `design.overview` | What a file is, its state, the files linked to it, the decisions its guides still need, and next steps. |
| `design.propose_edit` | A source change or an editor command with its values, staged as a diff with the diagnostics after it. Nothing is written until the change is kept. |

An agent works in three steps: read with `design.inspect` and `design.check`, change with `design.propose_edit`, then confirm with `design.check` on the staged result. A proposed change shows in the editor as a diff with Keep and Undo.

## Inputs for one run

`design.inspect` with `set` answers a what-if without editing the file: the part regenerates with the given input values, and the rest of the file stays as written. An unknown name is an `unknown_input` error that lists the declared inputs. `design.export` takes `set` the same way, so a study's geometry can come from a part at chosen input values.

## The command line

```sh
runmat check <file> [--json] [--no-simulate] [--interference] [--root <dir>]
runmat fmt <file or folder>... [--check] [--root <dir>]
runmat design export <file> --format <format> [options]
runmat design run <file> <command> [--values <json>] [--select <outline id>]... [--dry-run] [--json]
```

`check` is described in [Checks and diagnostics](/docs/eml/checks-and-diagnostics#checking-from-the-command-line).

`fmt` rewrites `.part`, `.assembly`, `.drawing`, `.circuit`, `.module` and `.circuit.layout` files in their canonical form, the form the Desktop's structured edits and the editor's Format Document write. Comments, `///` doc comments and blank lines between statements stay where they are written. A folder is formatted with every design file under it. With `--check`, `fmt` writes nothing, lists the files that are not formatted, and exits with status 1 when there are any, so a CI job can require formatted files:

```sh
runmat fmt designs/
runmat fmt --check .
```

A file with errors is not formatted: `fmt` prints its diagnostics with their codes, leaves the file as it is, and exits with status 1.

`export` writes files to `--out` (the current folder by default) and lists them on stdout:

| Format | Writes |
|---|---|
| `step` | STEP AP242 of a part or an assembly, with PMI |
| `3mf`, `stl`, `gltf` | meshes of a part or an assembly |
| `dxf`, `dwg` | drawing sheets and sheet-metal flat patterns |
| `pdf` | drawing sheets |
| `bom` | a bill of materials |
| `kicad` | a KiCad project from a circuit and its board |
| `fabrication` | a board's fabrication set (see [Fabrication outputs and netlists](/docs/ecad/fabrication)) |

| Option | Effect |
|---|---|
| `--configuration <name>` | Export one configuration. |
| `--all-configurations` | A product family: a part's STEP, or every drawing sheet as DXF, once per configuration. |
| `--sheet <name>` | One drawing sheet. |
| `--outputs <list>` | With `fabrication`: `gerber`, `drill`, `drill-map`, `drawing`, `pick-place`, `bom`, `ipc2581`, `odb`, `ipc356`. |
| `--variant <name>` | With `fabrication`: the assembly files of one variant (repeat for several; `""` is the default variant). |
| `--include-through-hole` | With `fabrication`: through-hole parts in the pick-and-place file. |
| `--root <dir>` | The workspace root. |

The workspace is the file's folder and everything under it, unless `--root` names another.

## The editor

For `.fea` files the shared language server provides:

- syntax highlighting and semantic tokens;
- source and semantic diagnostics;
- declaration and member completion;
- hover types, quantities, units, and declaration ownership;
- operation signature help;
- document and workspace symbols;
- go to definition and references across `.fea` modules and imported `.m` functions;
- safe rename;
- canonical formatting.

The formatter is idempotent and preserves comments. Editor overlays may be checked for immediate
feedback; execution uses a saved, frozen project revision.

## Renaming

Use the editor's **Rename Symbol** action on the declaration or any bound reference. Rename is
semantic: it follows the declaration identity established by the checked module graph, rather than
replacing matching text. A material named `steel` can therefore be renamed without changing an
unrelated model, region, or comment that happens to contain the same word.

For a `.fea` declaration, rename updates:

- its declaration;
- references in the declaring module;
- explicit imports and references in dependent `.fea` modules throughout the workspace;
- references reached through transitive imports.

Rename a material that a study imports from a `.module` from a `material.<name>` reference in the
study. The edit changes the declaration in the `.module`, each `extends` in that
module that names the material, and the import and references in every study in the workspace.

The operation is rejected if the new name is a keyword, is not a `.fea` identifier, or would
collide with another declaration of the same kind in an affected scope. The language server checks
unopened `.fea` files under the workspace roots as well as unsaved editor overlays before it builds
the edit.

### Rename an imported `.m` function and its file

An imported function is one symbol across `.m` code and `.fea` files. Rename the function from
its `.m` declaration, a call in `.m` code, the `.fea` import, or a bound `.fea` use:

```fea
import { impactPulse } from "../signals/impactPulse.m"

signal impact {
    generated by impactPulse {
        arguments {
            scale = 4.0
        }
        domain = time
        quantity = acceleration
        sample at 0 s .. 20 ms step 0.1 ms
    }
}
```

If `impactPulse` becomes `dropPulse`, the workspace edit changes the function declaration and
calls in `.m` code, the `.fea` import and bound uses, and—when the source file is named
`impactPulse.m`—renames the file to `dropPulse.m` and updates import paths atomically. Package
qualifiers are retained; renaming `signals.impactPulse(...)` changes only its final identifier.

Parameter names of `.m` functions also cross the language boundary. Renaming `scale` in the function below
updates checked `.fea` named arguments, including arguments in `generated by` blocks:

```matlab
function value = impactPulse(time, scale)
    arguments
        time (1,:) double
        scale (1,1) double
    end
    value = scale .* sin(2 .* pi .* 100 .* time);
end
```

Rename fails closed when the function definition is ambiguous, the replacement is invalid in
either language, or the new name would collide with an existing function, local binding, import,
declaration, or named argument. Save or resolve invalid source first: the server does not guess
through an unchecked study graph.

## How records and lists are laid out

`runmat fmt` writes one printed form for every EML file, and the converter writes the same one:

- A record on one line separates its entries with `, `. Written over several lines, a record has one entry per line and no commas:

  ```part fragment
  import { aluminum } from "./materials.module"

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

## Read next

- [.part files](/docs/eml/files/part) and the other file kinds
- [Edit commands](/docs/eml/reference/commands)
