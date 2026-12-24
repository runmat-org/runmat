---
description: Reference for drawing files. Sheet formats and title blocks, standard, projected, section, detail, auxiliary and broken-out views, dimensions, hole callouts, GD&T frames from the part's PMI, surface finish and weld symbols, wrapped notes and general notes, balloons, level marks, plan grids and door swings, and BOM, hole, revision, bend, weld and cut-list tables.
keywords: [engineering drawing, 2D drawing, title block, section view, detail view, dimensions, GD&T, feature control frame, surface finish symbol, BOM table, hole table, revision table, cut list, third angle projection]
---
# Drawing views and annotations

A `.drawing` file lays out sheets of views of a part or an assembly, and annotates them by referring to that part or assembly. A dimension names the faces it measures and a GD&T frame names a tolerance in the part's PMI, so the drawing updates when the part or assembly changes and a reference that stops resolving is an error on the annotation.

The part's material is declared in the project's `materials.module`, which the part imports:

```module file=materials.module
/// Aluminum 6061
material aluminum_6061 = { mass_density = 2700 kg/m^3 }
```

```part file=bracket.part
import { aluminum_6061 } from "./materials.module"
part bracket {
    input width : length = 80 mm
    input depth : length = 50 mm
    input thickness : length = 10 mm

    sketch s1 on origin.xy {
        l1 = line(start = [0 mm, 0 mm], end = [input.width, 0 mm])
        l2 = line(start = [input.width, 0 mm], end = [input.width, input.depth])
        l3 = line(start = [input.width, input.depth], end = [0 mm, input.depth])
        l4 = line(start = [0 mm, input.depth], end = [0 mm, 0 mm])
    }
    feature body = extrude(profile = sketch.s1, distance = input.thickness)
    feature mount = hole(face = feature.body.face.end, at = { a = point(15 mm, 25 mm, 10 mm), b = point(65 mm, 25 mm, 10 mm) }, diameter = 6.6 mm, through_all = true)
    feature round = fillet(edges = [edges_between(feature.body.face.side(s1.l1), feature.body.face.end)], radius = 1.5 mm)

    output bracket = { body = feature.body.body, part_number = "BR-100", material = material.aluminum_6061 }

    region top : face = { select = [feature.body.face.end], expect = exactly_one }
    region mounting : face = { select = [feature.mount.face.wall(a), feature.mount.face.wall(b)], expect = one_or_more, label = "Mounting bores" }
    export top = region(region = top)
    export thickness = value(input = thickness)

    datum A = { on = feature.body.face.start }
    datum B = { on = feature.body.face.side(s1.l1) }
    tolerance top_flat = { characteristic = flatness, on = [feature.body.face.end], tolerance = 0.05 mm }
    tolerance top_parallel = { characteristic = parallelism, on = [feature.body.face.end], tolerance = 0.1 mm, datums = [{ label = A, modifier = rfs }] }
    size bore = { on = [feature.mount.face.wall(a)], size = 6.6 mm ± [0.1 mm, 0 mm] }
    location bore_to_edge = { from = feature.body.face.side(s1.l4), to = feature.mount.face.wall(a), distance = 15 mm ± 0.1 mm }
    finish seat = { on = [feature.body.face.start], ra = 1.6 um }

    configuration long = { inputs = { width = 120 mm }, part_number = "BR-120" }
    configuration plain = { suppress = [feature.round], part_number = "BR-100-P" }
    configuration thick = { features = { body = { distance = 12 mm } }, part_number = "BR-100-T" }

    link verifies feature.body to "checks/bracket_static.fea#check.max_stress"
}
```

```drawing file=bracket.drawing
import { bracket } from "./bracket.part"

drawing bracket {
    format a3 = {
        size = iso(name = A3)
        title_block = [
            { label = "Title", source = literal(text = "Mounting bracket") },
            { label = "Part number", source = property(name = part_number) },
            { label = "Material", source = property(name = material) },
            { label = "Scale", source = scale() },
            { label = "Sheet", source = sheet_number() },
            { label = "Rev", source = revision() },
        ]
    }

    sheet s1 {
        format = a3
        scale = 1/1
        projection = third_angle

        view front = standard(orientation = front, model = bracket, at = [150, 200] mm, display = hidden_lines)
        view top = projected(from = front, direction = up, model = bracket, at = [150, 100] mm, display = hidden_lines)
        view iso = standard(orientation = isometric, model = bracket, at = [330, 120] mm, display = visible_lines)

        table holes = hole(view = top, origin = feature.body.face.side(s1.l4), at = [20, 40] mm)
    }

    annotation thickness = dimension(style = linear, references = [feature.body.face.start, feature.body.face.end], view = front)
    annotation bore_size = hole_callout(hole = feature.mount.face.wall(a), view = top)
    annotation flat = gdt(tolerance = top_flat, view = front)
    annotation datum_a = datum_symbol(label = A, view = front)
    annotation seat = surface_finish(on = feature.body.face.start, view = front)
    annotation n1 = note(text = "PART {part_number} REV {revision}", view = top)
}
```

## Formats and sheets

`format <name> = { size, title_block }` defines a sheet format:

- `size = iso(name = A3)` for an ISO size, `size = ansi(name = D)` for an ANSI size, or `size = custom(…)` dimensions. A size, a title-block source and the other variants of fields that also hold plain values are always calls, so a source with no settings is written `scale()`.
- `title_block` lists fields, each a label and a source: `literal` text, a `property` of the model (`part_number`, `material`, `description`, `drawn_by`), the `revision`, the `sheet_number`, the `sheet_count`, the `scale`, or an `image`: `{ label = "", source = image(file = "logo.svg") }` draws an SVG logo's outlines in its cell. A property reads the active configuration's value, so each configuration's drawing carries its own part number.
- The title block is laid out once (ISO 7200: 180 mm wide with 10 mm rows, a second column once it has more than four fields, and the projection symbol beside it) and drawn the same way on the sheet and in every export.

`sheet <name> { … }` adds a sheet. Its block sets `format`, `scale` and `projection` (`first_angle` or `third_angle`), and holds the sheet's views and tables. A scale is a fraction of whole numbers: `scale = 1/2` draws one unit on the sheet for two of the model, and `scale = 2/1` draws the model twice its size. The sheet's number in the title block is its position in the file: the first sheet is sheet 1.

## Views

`view <name> = <kind>(…, model, at, scale, display)`, written inside its sheet. Every view names its model (`model = bracket`, a design the drawing imports), its position on the sheet with its unit (`at = [100, 80] mm`; inches convert to millimeters) and its display (`visible_lines`, `hidden_lines` or `shaded`), and optionally its own scale. `exclude` leaves occurrences out of an assembly view, and `exploded` shows a named exploded state.

| Kind | Parameters | Shows |
|---|---|---|
| `standard` | `orientation` (`front`, `back`, `top`, `bottom`, `left`, `right`, `isometric`, `dimetric`, `trimetric`) or `frame` | a model view |
| `projected` | `from`, `direction` (`up`, `down`, `left`, `right`) | a view projected from another |
| `section` | `from`, `plane`, `label`, `aligned` | a cut through the model by a face or datum plane |
| `detail` | `from`, `center`, `radius`, `label` | an enlarged circle of another view |
| `auxiliary` | `from`, `edge`, `label` | a view perpendicular to a model edge |
| `broken_out` | `from`, `boundary`, `depth` | material removed inside a boundary |

A view's `model` names a design the drawing imports. The import names the design's file (`"../bracket.part"`) or the folder that holds it (`".."`). A drawing kept in a `drawings/` folder reaches the bracket one level up either way:

```drawing file=drawings/bracket_shop.drawing
import { bracket } from "../bracket.part"
import { bracket as bracket_2 } from ".."

drawing bracket_shop {
    format a3 = {
        size = iso(name = A3)
        title_block = [{ label = "Sheet", source = sheet_number() }]
    }

    sheet s1 {
        format = a3
        scale = 1/1
        projection = third_angle

        view front = standard(orientation = front, model = bracket, at = [150, 165] mm, display = hidden_lines)
        view top = standard(orientation = top, model = bracket_2, at = [150, 80] mm, display = hidden_lines)
    }
}
```

```drawing fragment
import { bracket } from "./bracket.part"

sheet s1 {
    format = a3
    scale = 1/1
    projection = third_angle

    view a_a = section(from = front, plane = feature.body.face.start, label = A, model = bracket, at = [100, 100] mm, display = hidden_lines)
    view b = detail(from = a_a, center = feature.body.face.end, radius = 20 mm, label = B, model = bracket, at = [300, 100] mm, scale = 2/1, display = hidden_lines)
}
```

In the Desktop, Projected view takes a view picked on the sheet and places the new view where you click, aligned with its parent. Here a side view joins the hinge mount's front view, and Smart dimension then dimensions the clevis height:

<!-- design:clip:mcad/drawing -->

### Edit a view

Edit view (`drawing.edit-view`, on a view's right-click menu) opens the selected view's properties in one panel and writes them into its `view` line:

- **Scale:** `1:2`, `2:1`, or `sheet` to draw at the sheet's scale. A projected view that drew at its parent's scale changes with it, so views in projection keep one scale (ISO 5456-2).
- **Orientation:** a standard view's orientation. A projected, section, detail or auxiliary view looks the way its parent sets, so change the parent instead.
- **Display:** hidden lines removed (`visible_lines`), hidden lines visible (`hidden_lines`) or shaded.
- **Label:** a section's, detail's or auxiliary view's letter, or the title printed under any other view (`title = "REAR ELEVATION"`). An empty label gives a view back the title its kind prints.
- **Place at:** click the sheet to move the view's center there.

The panel starts with the view's current values, and the sheet previews the edit while it is open. Dimensions and annotations name their view, so they move and scale with it. Undo and redo restore the view's line as it was.

## Annotations

`annotation <name> = <kind>(…, view, at)`:

| Kind | Parameters | Draws |
|---|---|---|
| `dimension` | `style`, `references`, `pmi`, `group`, `reference`, `basic`, `condition` | a dimension: `linear`, `aligned`, `angular`, `radius`, `diameter`, `ordinate`, `baseline` or `chain`. `pmi` names a `size` in the part, whose tolerance the dimension shows; `reference` makes it a driven dimension in parentheses; `basic = true` draws its value in a box, as a basic (theoretically exact) dimension that locates a GD&T tolerance zone. |
| `hole_callout` | `hole` | the hole's size, depth and form from the hole feature |
| `gdt` | `tolerance` | the feature control frame of a tolerance in the part's PMI |
| `datum_symbol`, `datum_target` | `label` | a datum symbol or target from the part's PMI |
| `surface_finish` | `on` | the finish symbol of the face's `finish` |
| `weld` | `on`, `symbol`, `size`, `all_around`, `field` | a weld symbol |
| `note` | `text`, `leader`, `width` | text; `{part_number}`, `{revision}` and other `{property}` fields fill in, and `{{` or `}}` writes a literal brace. The text wraps at spaces to `width` (a length on the sheet, such as `60 mm`), otherwise to the room it has; `\n` starts a new line |
| `balloon` | `occurrence`, `table` | a balloon numbered by a BOM table |
| `center_mark`, `centerline` | `on`, `between` | center marks and centerlines |
| `level` | `label`, `on` or `datum`, `occurrence` | a level mark: a line from a face's or a datum plane's height to a target symbol, the label above the line and the elevation below it |
| `grids` | `occurrence`, `datums`, `labels` | grid lines across a plan, each label in a bubble, and a row of dimensions between neighboring grids |
| `door_swing` | `door`, `hinge`, `swing` | a door's leaf open 90° from its hinge and the quarter arc it sweeps |

Annotations read PMI from the part instead of restating it: change the flatness tolerance in the `.part` and the frame on every drawing changes with it.

### Annotations on assembly views

On an assembly view, a reference names a face of one occurrence's part. A dimension lists the occurrence of each reference in `occurrences`, one path per reference and in the same order. A level mark names its face's occurrence in `occurrence`, or names a datum plane that occurrence publishes in `datum` (a skeleton's `second_floor`). The drawing measures each face where the assembly places that occurrence, so moving a wall in the assembly moves its dimension and changes the value.

```drawing fragment
annotation overall_ns = dimension(style = linear, references = [feature.top1.face.start, feature.top1.face.start], occurrences = [[{ name = framing }, { name = wall_a_l1 }], [{ name = framing }, { name = wall_d_l1 }]], view = first)
annotation slab = level(label = "T.O. SLAB", on = feature.slab.face.end, occurrence = [{ name = foundation }, { name = slab }], view = south, at = [60, 253] mm)
annotation floor_2 = level(label = "2ND FLOOR", datum = second_floor, occurrence = [{ name = skeleton }], view = south)
```

A level mark prints the level's height above the model's origin in the sheet's units. In feet and inches the elevation always carries its feet: `EL. 0'-0"`, `EL. -0'-8"`, `EL. 10'-1 3/4"`.

`grids` reads the datum planes an occurrence's part publishes (`export grid_1 = datum(…)` in a skeleton) and pairs each with a label. Each grid line runs across the view as a chain line and ends in a bubble beyond the view's dimension rows. Grids measured left to right put their bubbles on the side the view's horizontal dimensions use; grids measured bottom to top use the vertical dimensions' side. The dimensions between neighboring grids join the view's dimension rows as a chain.

`door_swing` draws from the door occurrence's own geometry. The leaf is the door's thinnest body across the wall (the slab, not the frame), and the leaf is as wide as that body. `hinge = start` hangs the leaf at the door's x = 0, `hinge = end` at the far end of the opening. `swing = positive` opens it toward the door's +y, `swing = negative` toward -y.

```drawing fragment
annotation grids_ew = grids(occurrence = [{ name = skeleton }], datums = [grid_1, grid_2, grid_3, grid_4, grid_5], labels = ["1", "2", "3", "4", "5"], view = first)
annotation swing_d1 = door_swing(door = [{ name = envelope }, { name = d1_a_l1_2 }], hinge = start, swing = positive, view = first)
```

## Tables

`table <name> = <kind>(…, at)`, written inside its sheet. `at` is the table's corner on the sheet when you place it by hand, `[0, 0] mm` included; leave it out and the table takes its standard place.

| Kind | Lists |
|---|---|
| `bom(view, include_fasteners)` | the bill of materials of an assembly view, with item numbers the balloons use |
| `hole(view, origin)` | every hole in a view with its position from an origin face, size and form |
| `revision(rows)` | revisions: `rows = [{ rev = "B", description = "…", date = "2026-11-05", by = "NA" }]` |
| `notes(rows, width)` | the general notes: a numbered list under "NOTES:", one note per row, each wrapping with a hanging indent in a column `width` wide (the title block's width when unset) |
| `bend(view)` | the bends of a sheet-metal flat pattern |
| `weld(view)` | the welds in a view |
| `cut_list(view)` | a weldment's structural members, one row per group of identical members: item, quantity, profile, material, cut length and end angles |

```drawing fragment
sheet s1 {
    format = a3
    scale = 1/1
    projection = third_angle

    table bom = bom(view = front, include_fasteners = true)
    table revs = revision(rows = [{ rev = "A", description = "First release", date = "2026-11-05", by = "NA" }], at = [300, 280] mm)
}
```

### General notes

Sheet-wide notes go in one `notes` table, with one note per row. Write each note as one string; the sheet wraps it. Unless placed with `at`, the list sits on the title block's top edge and grows upward. A `{property}` field fills in from the part or assembly shown in the sheet's first view.

```drawing fragment
sheet s1 {
    format = a3
    scale = 1/1
    projection = third_angle

    table notes = notes(
        rows = [
            "MATERIAL: {material}.",
            "BREAK SHARP EDGES 0.2 TO 0.5 MM; DEBURR ALL HOLES BOTH SIDES.",
            "GENERAL TOLERANCES: ISO 2768-mK WHERE NO INDIVIDUAL TOLERANCE IS SHOWN.",
        ],
    )
}
```

### Notes on the sheet

Notes, tables and views never overprint each other, the title block or the border:

- A note placed with `at` wraps to its `width`. Without a width, it wraps at the room to its right, up to the border, the title block or the next item.
- A note with no room at its `at` moves to the nearest free spot, and the check warns: "Note n2 at [20, 30] has no room there: …".
- A note or table that fits nowhere on the sheet stays where it was put, and the check warns with what to change: "Note n2 doesn't fit on the sheet: it needs 200 x 60 mm of free space …".

The sheet sets note text in capitals, as ASME Y14.2 and ISO 3098 lettering expect, with filled `{property}` fields included: `MATERIAL: {material}.` prints `MATERIAL: ALUMINUM 6061.` for a part whose material is `Aluminum 6061`. A unit symbol written after a number keeps the case it was written in, so `3 mm` and `25kg` print as written. The file and the model's properties keep their own case.

The sheet, the PDF and the DXF break notes at the same words. Each line is its own text entity in the DXF and its own line of text in the PDF.

## Laid out for you

The Auto-drawing command (`drawing.auto`) writes a drawing for a part or an assembly: three orthographic views, a section through the first hole, overall dimensions, hole callouts and tables, at the largest scale that fits the chosen sheet (A4 to A2, ANSI B or D). Fasteners are left out of assembly views. Auto-balloon numbers an assembly view's occurrences against its BOM table. The result is an ordinary `.drawing` to edit.

## Check a drawing

Check drawing (`drawing.check`, on the Drawing tab) compiles the drawing, lays out its sheets and lists what it finds in the results under the sheet. Selecting a finding selects the view, annotation, table or sheet it names. The Standard field picks the scale rules: the sheets' own standard, ISO or ASME.

| Rule | Finds |
|---|---|
| Reference | An annotation whose model references no longer resolve, such as a dimension to a face the part lost, and the drawing's own reference errors (an error). |
| Model | A view whose model file is missing, doesn't compile or builds no solid, so the sheet draws no model lines for it and the view is out of date with its model (an error). |
| Title block | An empty title-block field, such as a material the part doesn't set, and a title block without a title or an identification number (ISO 7200). |
| Overlap | Views or tables that overlap each other, annotation texts drawn over each other, and what the layout reports: a view or table with no room, views closer than the standard gap, a projected view out of line with its parent, a balloon whose part other parts hide in its view. |
| Border | A view, table, note or callout that reaches past the drawing's border, with how far it reaches and at which side. An exploded view is often larger than the assembled one. |
| Scale | A sheet or view scale outside the preferred scales (ISO 5455: 1, 2 and 5 times a power of ten; inch ASME sheets also allow 1:4, 1:8 and 1:16, and feet-and-inches sheets the architectural scales 1:12 to 1:384), a projected view at a different scale from its parent, and a detail view no larger than its parent. |

Errors list first, then warnings, then notes. A note is something the layout settled itself, such as a view it moved clear of the notes.

## Exports

`runmat design export bracket.drawing --format pdf` writes the sheets as PDF, and `--format dxf` or `dwg` as CAD drawings, one file per sheet (`--sheet <name>` for one). See [Import and export](/docs/mcad/import-export).

## Not yet built

- **Drawing standards:** ISO and ASME presets for line weights, text, arrowheads and tolerance display [not yet in the current release](pending:design.mcad.drawing.standards).

## Read next

- [Evaluate](/docs/mcad/evaluate)
- [Import and export](/docs/mcad/import-export)
