---
description: How the compiler checks Engineering Model Language (EML) files and reports problems. Root causes and cascades, diagnostic codes, typed repairs, the circuit checks that gate continuous integration, and runmat check and runmat plan on .fea studies.
keywords: [diagnostics, .fea diagnostics, runmat check, runmat plan, logical plan, design check, root cause, regeneration errors, ERC, DRC, CI, continuous integration, error codes, repairs]
---
# Checks and diagnostics

The editor checks an Engineering Model Language (EML) file on every change, and the agent and the command line run the same check. A check regenerates what the file declares: a part rebuilds its feature history, an assembly resolves its occurrences and solves its mates, a drawing compiles against the models its views show, and a circuit elaborates and runs its electrical rules. The result lists every problem with where it is written and what it affects.

## What a diagnostic holds

| Field | Meaning |
|---|---|
| `severity` | `error`, `warning` or `info`. An error stops the design from regenerating cleanly. |
| `code` | A stable code, such as `cad.ref.not_generated`, `cad.asm.mate_conflict` or `lang.syntax.expected_token`. Every diagnostic in a design file has one. |
| `message` | What is wrong, naming the item: *`body` ran but no longer makes `body.side(l9)`*. |
| `cause` | `root` (fix this one) or `cascade` (failed because of a root). |
| `root` | For a cascade: the root diagnostic it follows from. |
| `subject` | The item it is about, by canonical ID: `feature.round`, `mate.hinge`, `occurrence.wing/rib@ribs[2]`, `U3`. |
| `failed_features` | For a root: the features that failed or were blocked because of it. |
| `range` | Where it is written in the file. |
| `repairs` | Typed fixes the compiler offers; the editor applies one with a click, and the agent can apply it too. |

A broken reference fails its own feature and blocks the features after it that use what it made. The check reports one root and lists the blocked features under it, so a single broken fillet never reads as a dozen errors.

## Example: a reference that no longer resolves

The fillet below names the side face of a sketch line `l9` that the sketch does not have. The check fails at the fillet, and the rest of the part still regenerates.

```part fails
part bracket {
    sketch s1 on origin.xy {
        l1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])
        l2 = line(start = [80 mm, 0 mm], end = [80 mm, 50 mm])
        l3 = line(start = [80 mm, 50 mm], end = [0 mm, 50 mm])
        l4 = line(start = [0 mm, 50 mm], end = [0 mm, 0 mm])
    }
    feature body = extrude(profile = sketch.s1, distance = 10 mm)
    feature round = fillet(
        edges = [edges_between(feature.body.face.side(s1.l9), feature.body.face.end)],
        radius = 1 mm,
    )
    output bracket = { body = feature.body.body, part_number = "BR-100" }
}
```

The check reports *`body` ran but no longer makes `body.side(l9)`* as a root cause on `feature.round`, with the range of the reference.

## Code families

[Diagnostic codes](/docs/eml/reference/diagnostic-codes) lists every code, generated from the checkers' sources. The families:

| Prefix | Covers |
|---|---|
| `cad.ref.*` | References: an entity the maker no longer makes (`not_generated`), a reference to a later feature (`forward_reference`), ambiguous or empty selections, kind mismatches |
| `cad.xref.*` | Reads from other files: an unknown file, a name it does not publish, a missing pinned revision |
| `cad.sketch.*` | Sketches: over- or under-constrained, redundant constraints, open profiles, profiles whose sides cross (named with the crossing point) |
| `cad.regen.*`, `cad.kernel.*` | Regeneration: cascades, operations the geometry kernel could not build |
| `cad.value.unit`, `circuit.value.unit` | A value whose unit measures something other than what its field needs. The message, underline and quick fixes are the same in every language; see [Wrong units](/docs/eml/values-and-units#wrong-units) |
| `cad.body.disconnected` | Added material that touches none of the body it joins, or a body in separate pieces; each piece is named by the features that made it |
| `cad.region.expectation` | A region that found more or fewer entities than its `expect` |
| `cad.asm.*` | Assemblies: unknown designs and occurrences, cycles, mates that conflict, are redundant or leave parts under-defined, configuration problems, interference and clearance |
| `cad.fastener.*` | Fastener sets: paths, exceptions, fits and tables |
| `cad.pmi.*`, `cad.drawing.*` | PMI references and semantics, drawing references, hole tables |
| `cad.property.*` | Missing or invalid properties |
| `cad.model.*` | A record the model doesn't read: a field it doesn't take (`unknown_field`), a field it needs (`missing_field`), a variant it doesn't have (`unknown_variant`), another invalid value (`invalid`) |
| `cad.import.*` | Imports in part, assembly and drawing files: a design named in a way the file can't import (`invalid`), two designs of one kind and name in a folder, or folders that import each other (`conflict`) |
| `cad.value.invalid`, `cad.ref.invalid`, `cad.sketch.invalid`, `cad.asm.instance_form` | A value, reference, sketch item or instance written in a form its field doesn't take |
| `cad.asm.operation_failed`, `cad.asm.unbuilt`, `cad.drawing.title_block`, `cad.drawing.check_failed` | An assembly feature that didn't apply, a design that draws as its box or not at all, a title block logo that didn't load, a drawing check that didn't run |
| `lang.syntax.*` | Text that doesn't parse, in every design file: `lexical`, `expected_token`, `expected_identifier`, `expected_string`, `expected_declaration`, `import_kind_word`, `function_prefix`, `import_after_declaration`, `unclosed_block`, `invalid_expression` |
| `lang.declaration.*` | The file's declaration: missing (`missing`), more than one (`duplicate`), named differently from its file (`name_mismatch`), an entry declared twice (`duplicate_name`) |
| `lang.import.*` | `use` lines, which `import` replaces (`use_replaced`), an import that writes a kind (`kind_written`), a re-export outside a module (`reexport_outside_module`), an imported name that doesn't resolve (`unresolved`) |
| `lang.statement.*` | A word that starts no statement here (`unknown`), and statements written in the wrong form: `expected_assignment`, `missing_value`, `not_assignable`, `entry_form`, `assign_relation`, `assign_not_allowed`, `private_not_allowed`, `unexpected_clause`, `unexpected_type` |
| `lang.scope.*`, `lang.record.duplicate_field` | Scopes: nested where they can't be (`nested`), without a name (`unnamed`), an item outside its scope (`misplaced`), a field the scope already gives (`redundant_field`); a field set twice |
| `lang.value.*`, `lang.link.*` | Values in the wrong form (`expected_form`, `invalid_form`, `invalid`), a unit for the wrong quantity in a file with no domain code (`unit`), links a file doesn't take or writes wrongly |
| `design.value.*`, `design.pending` | Values from `.m` functions: unit mismatches, nondeterminism, failures (`failed`); a file waiting for designs or values that haven't loaded yet (`pending`, information) |
| `fea.source.*`, `fea.module.*`, `fea.binding.*`, `fea.semantic.*`, `fea.operation.*` | `.fea` studies: source text, module paths and identity, imports, then types, units, references, meshes, models, studies and outputs; see [Checking a study](#checking-a-study) |

Circuit, module and layout files report under `circuit.*`:

| Prefix | Covers |
|---|---|
| `circuit.declaration.*` | The file's declarations: invalid, duplicate, or named differently from the file |
| `circuit.part.invalid`, `circuit.symbol.invalid`, `circuit.footprint.invalid` | Library entries: fields, pins, pads, drills and drawings |
| `circuit.form.replaced` | A form the language replaced; the message names what to write, and the editor's quick fix rewrites it (`drill = none` → `drill = no_hole`, `package = none` → `wiring = field`) |
| `circuit.record.*` | Records and lists: invalid, or a field given twice |
| `circuit.value.*` | Values: an invalid value, an unknown unit (`unknown_unit`), a unit for the wrong quantity (`unit`) |
| `circuit.simulation.invalid` | Simulation blocks: analyses, sources, probes and measures |
| `circuit.layout.*`, `circuit.board.*` | Layouts: the declaration, the circuit it imports (`circuit_import`), board items, the stackup (`stackup`) and the design rules (`rules`) |
| `circuit.library.*`, `circuit.module.no_circuit`, `circuit.file.unreadable`, `circuit.lock.invalid`, `circuit.fabrication.no_board` | Libraries that don't resolve or hold errors, a module checked as a circuit, a file that can't be read, a lock section that doesn't read, fabrication outputs asked of a circuit with no board |
| ERC and DRC rule names | Each finding carries its rule's name as its code, such as `pin-unconnected` or `multiple-drivers` |

A circuit check reports ERC findings (unconnected pins, outputs driven together, missing power flags), and a board check adds DRC findings, unrouted connections and schematic changes the board has not taken yet. See [Rules and checks](/docs/ecad/circuit/rules-and-checks).

## Quick fixes in the editor

Where a fix is mechanical, the editor offers it on the underlined text, and every design file type offers the same fixes:

- **Units.** A value whose unit measures the wrong quantity offers the same number in each unit the field takes.
- **Replacements.** A message that says what to write in place of what is written offers that rewrite on the same line. For example, `package = none` reports that a part wired in the field writes `wiring = field` in place of `package = none`, and the fix rewrites the line.
- **Nearest names.** A misspelled field or name whose message lists the names it takes, or asks *did you mean `width`?*, offers the closest name when it differs by a few letters.

## Checking from the command line

`runmat check` checks a circuit or a board, prints each finding, and exits with status 1 when the file has an error, so a CI job or a coding agent can gate on it:

```sh
runmat check board/flight_controller.circuit.layout
runmat check board/flight_controller.circuit --json
```

| Option | Effect |
|---|---|
| `--json` | Print the reports as JSON. |
| `--no-simulate` | Skip the simulation sections' measures. |
| `--interference` | On an assembly, also check for overlapping parts. |
| `--root <dir>` | On a part, assembly or drawing, the workspace root, when it is not the file's folder. |

`runmat check <file>.circuit` and `runmat test` run the same circuit checks beside `.m` and `.fea` files, with the same `--no-simulate` option.

`runmat check` also checks `.part`, `.assembly` and `.drawing` files with the editor's check: it regenerates the part, resolves the assembly's occurrences, mates and patterns, or compiles the drawing's views, prints each diagnostic with its line, and exits with status 1 on any error. `--interference` also checks an assembly for parts that share material, the Evaluate tab's interference check, and fails on any overlap; parts that only touch don't count. Every body of a multi-body part is checked, and each overlap names the first pair of bodies found. Bodies of compressible fill (batt and loose-fill insulation) are left out and counted, because a cable, pipe or box in an insulated cavity displaces the fill:

```sh
runmat check house/house.assembly --interference --root house
```

`runmat test` takes those files too [not yet in the current release](pending:design.tools.runmat-check-design).

## Checking a study

The parser, semantic compiler, CLI, and language server use the same `.fea` frontend. An editor
diagnostic and `runmat check` therefore refer to the same source rule.

```sh
runmat check bracket.fea
runmat check bracket.fea --study static
runmat check bracket.fea --sweep load_envelope --json
```

`check` parses the module graph, resolves imports, binds references, checks types and units, and
validates the authored geometry, model, procedure, output, sweep, and execution contracts. It also
applies every rule `runmat run` applies before meshing, through the same code, so a study that
checks clean is not refused later for a static reason, and a refused study carries the same
diagnostic code from both commands:

- the family and procedure must be one the release runs
  ([family and procedure matrix](/docs/simulation/reference/procedures#families-and-procedures)); a planned combination
  names its `pending:<id>` key;
- the procedure graph, constraint kinds, initial conditions and output observations must be ones the
  selected family solves;
- `select name` must resolve against names authored in the CAD file, with the cardinality the
  region expects;
- `accelerators = required` must name families with a device solve path;
- `--study` or `--sweep` must name a root of the document; with several roots, `check` lists them.

It does not generate a mesh, validate element-level property coverage, or run a solver.

The command reports one of three states:

- **valid**: source and available project facts are sufficient for the selected root;
- **invalid**: a syntax, resolution, type, unit, topology, or semantic rule failed;
- **incomplete**: checking needs a project fact that is not available in the current host.

Machine output includes the root module, selectable studies and sweeps, status, and structured
diagnostics. Planning is a separate command.

`runmat check` accepts `.fea` files as well as `.m` files and prints located diagnostics in the
same form for both: the code and message, the `file:line:column` location, the source line with its
leading indentation removed, a caret underline with a label, and a summary line. A unit mismatch
names what the value must measure, an example SI unit, and what the authored unit measures:

```text
$ runmat check cantilever.fea
error[fea.semantic.model]: traction needs a unit of force per area such as Pa; N measures force
 --> cantilever.fea:28:48
   |
28 | traction on geometry.beam.region.tip = [0, 0, -100000] N
   |                                        ^^^^^^^^^^^^^^^^^ expected Pa
checked cantilever.fea: 1 error(s), 0 warning(s)
```

A failure is reported once, where it occurs. A study that depends on a model which failed to check
is not reported again, and a value whose unit or reference already failed is not re-reported by
the declaration that uses it. `runmat check`, `plan`, and `run` print the same located
diagnostics to standard error before any geometry, meshing, or solve work starts; `--json` keeps the
structured form, including each diagnostic's span and label.

### Inspect the logical plan

```sh
runmat plan bracket.fea --study static
runmat plan bracket.fea --study static --json
```

`plan` selects one root and reports its bound geometry, mesh, model, execution policy, case count,
and logical phases. It does not perform those phases. Realized geometry, mesh quality, exact
property projection, solver admission, and numerical resource evidence appear only when their work
has actually run.

### Read diagnostics literally

Diagnostics identify a phase and source span. Correct the declaration that owns the problem rather
than suppressing it downstream. Typical failures include:

- a region with the wrong topology role or cardinality;
- a quantity with the wrong physical dimension;
- a model input that was not bound;
- incomplete or overlapping property ownership;
- an analysis consuming a missing or incompatible state;
- a field operation invalid for its location or quantity;
- a sweep case outside an input bound;
- a placement request unavailable to the selected procedure.

For example, this assignment fails in a study: a material on a face declares a shell domain, and
the study's `model` block gives that shell no section or layup, so the solid body would be left without material:

```fea
model incorrect {
    assign material.steel to geometry.bracket.region.load_face
}
```

Assign the material to the solid region and keep the face for the load:

```fea
model corrected {
    assign material.steel to geometry.bracket.region.body
    load service_force {
        force on geometry.bracket.region.load_face = [0, -1, 0] kN
    }
    load_case service { include load.service_force }
}
```

Warnings do not convert unsupported execution into support. The [current status](/docs/simulation/validation/status) page
separates language coverage, executable procedure coverage, and validation evidence.

## Read next

- [Formatting, editor and agent tools](/docs/eml/tools)
- [Calling MATLAB from EML](/docs/eml/calling-matlab)
