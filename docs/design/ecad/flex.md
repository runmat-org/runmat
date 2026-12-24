---
description: Reference for flex and rigid-flex boards. Layer stacks per region, laminate materials and pressing order, bends and folding, coverlay, stiffeners and tape, rules by region and bend, and the bend-radius and spacing checks.
keywords: [flex PCB, rigid flex, flexible circuit, bend radius, dynamic flex, coverlay, stiffener, polyimide, rolled annealed copper, FPC connector, stackup]
---
# Flex and rigid-flex boards

A flex board is a [board layout](/docs/ecad/layout) whose stackup is `flexible`, and a rigid-flex board gives parts of its outline their own stackup. The layout also holds the bends, the order they fold in, the coverlay and the stiffeners. DRC checks copper, holes, film and stiffeners against all of them.

This side-key flex has one copper layer on a polyimide base. A connector tongue is backed at one end, the board folds once, and two key contacts sit over mounting tape at the other end:

```circuit.layout fragment
stackup flex {
    finish = ENIG
    flexible = true
    layer "F.Coverlay" = { kind = coverlay, thickness = 0.0125 mm, material = polyimide }
    layer "F.Coverlay adhesive" = { kind = adhesive, thickness = 0.0145 mm, material = acrylic_adhesive }
    layer "F.Cu" = { kind = copper, thickness = 0.018 mm, weight = 0.5, foil = rolled_annealed, grain = 0 deg, material = copper }
    layer base = { kind = core, thickness = 0.025 mm, material = polyimide }
}
outline = [[0, 0], [25, 0], [25, 5], [0, 5]] mm
bend side = { from = [15, 0] mm, to = [15, 5] mm, radius = 0.7 mm, angle = 90 deg, duty = install }
folding = { fixed = J1 }
fold_state installed = { kind = service }
coverlay top = { side = top, windows = [{ outline = [[1, 0.5], [5, 0.5], [5, 4.5], [1, 4.5]] mm, exposure = 1 mm, exposure_length = 3 mm }] }
stiffener tongue = { side = bottom, outline = [[0, 0], [6, 0], [6, 5], [0, 5]] mm, material = polyimide, thickness = 0.225 mm, attach = { kind = bonded, material = acrylic_adhesive, thickness = 0.025 mm }, finished = { thickness = 0.3 mm, tolerance = 0.03 mm } }
tape mount = { side = bottom, outline = [[18, 0], [25, 0], [25, 5], [18, 5]] mm, material = psa, thickness = 0.05 mm }
flex_limits = { install_one_layer = 6 }
```

## Statements

| Statement | Declares |
|---|---|
| `region <name> = { stackup, outline }` | a part of the board built with another stackup |
| `bend <name> = { from, to, radius, angle, … }` | a bend: its line, inside radius and angle |
| `folding = { fixed, steps }` | what stays still, and the order the bends fold in |
| `fold_state <name> = { kind, angles }` | a named pose of the folded board |
| `coverlay <name> = { side, outline, overlap, windows, pad_windows }` | the coverlay of one side and its openings |
| `stiffener <name> = { side, outline, material, thickness, attach, … }` | a plate bonded to the board |
| `tape <name> = { side, outline, material, thickness }` | adhesive tape on the board, with no plate |
| `flex_limits = { … }` | the process limits agreed with the fabricator |

## Stackups and regions

The board's first stackup is the main construction, and it lists every copper foil of the board from top to bottom. Each `region` gives part of the outline another stackup. A foil with the same name in both is one sheet of copper running through both, so an inner foil of the rigid stack can come out as an outer foil of the tail:

```circuit.layout fragment
stackup rigid {
    lamination = [["bond 1", "bond 2"]]
    layer "F.Cu" = { kind = copper, thickness = 0.035 mm, weight = 0.5, plating = 0.017 mm, material = copper }
    layer "bond 1" = { kind = low_flow, thickness = 0.2 mm, tolerance = 0.02 mm, material = fr4 }
    layer "In1.Cu" = { kind = copper, thickness = 0.018 mm, weight = 0.5, foil = rolled_annealed, material = copper }
    layer base = { kind = core, thickness = 0.025 mm, material = polyimide }
    layer "In2.Cu" = { kind = copper, thickness = 0.018 mm, weight = 0.5, foil = rolled_annealed, material = copper }
    layer "bond 2" = { kind = low_flow, thickness = 0.2 mm, tolerance = 0.02 mm, material = fr4 }
    layer "B.Cu" = { kind = copper, thickness = 0.035 mm, weight = 0.5, plating = 0.017 mm, material = copper }
}
stackup tail {
    flexible = true
    layer "F.Coverlay" = { kind = coverlay, thickness = 0.0125 mm, material = polyimide }
    layer "F.Coverlay adhesive" = { kind = adhesive, thickness = 0.015 mm, material = acrylic_adhesive }
    layer "In1.Cu" = { kind = copper, thickness = 0.018 mm, weight = 0.5, foil = rolled_annealed, material = copper }
    layer base = { kind = core, thickness = 0.025 mm, material = polyimide }
    layer "In2.Cu" = { kind = copper, thickness = 0.018 mm, weight = 0.5, foil = rolled_annealed, material = copper }
}
region tail = { stackup = tail, outline = [[20, 7], [50, 7], [50, 13], [20, 13]] mm }
```

Regions share edges and don't overlap. Several regions may use one stackup, and a region may run over a cutout. Stackups that share foils must agree on each foil's order, base thickness, material and type, and on the spacing between shared foils. Plating may differ, because a panel is plated in some areas only.

A via drilled through every foil a region has is a through via there, whatever the rigid stack has beyond it.

A surface land normally sits on `F.Cu` or `B.Cu`. Where the outer foil is another one, name it on the footprint: `land = In1.Cu`.

### Layers

| Field | On | Meaning |
|---|---|---|
| `kind` | every layer | `copper`, `core`, `prepreg`, `low_flow` (prepreg that stays out of the flex), `bondply`, `adhesive`, `air`, `coverlay`, `mask`, `silkscreen` or `paste` |
| `thickness`, `tolerance` | every layer | the finished thickness, adhesive as cured and copper with its plating, and how far it may be off |
| `foil` | copper | `rolled_annealed` or `electrodeposited` |
| `plating` | copper | how much of the thickness is plating |
| `grain` | copper | the rolling direction, as an angle on the board |
| `temper` | copper | the supplier's temper name |

`flexible = true` marks a stackup that bends. `lamination` lists the pressing cycles in order, each as the bonding layers it cures. An `air` layer leaves the films on either side of it unbonded, so they bend as separate leaves.

### Materials

A material is a name (`copper`, `fr4`, `polyimide`, `acrylic_adhesive`, `epoxy_adhesive`, `psa`, `stainless_steel`, `solder_mask`, `air`) or a record. Besides the electrical and thermal values, a record takes `youngs_modulus`, `poisson_ratio` and `elongation`, the dielectric values at each measured frequency (`loss`), the `source` of the data and the `temperature` range it holds over:

```circuit.layout fragment
stackup flex {
    flexible = true
    layer "F.Cu" = { kind = copper, thickness = 0.018 mm, weight = 0.5, material = copper }
    layer base = { kind = core, thickness = 0.025 mm, material = { name = "PI 25", dk = 3.4, df = 0.003, conductivity = 0, k_inplane = 0.2, k_through = 0.12, density = 1420, cp = 1090, cte_ppm = 20, loss = [{ hz = 1e9, dk = 3.4, df = 0.002 }, { hz = 1e10, dk = 3.3, df = 0.004 }], source = "Supplier data sheet", temperature = [-40 degC, 125 degC] } }
}
```

## Bends

A `bend` line runs right across the board, from edge to edge, inside flexible regions.

| Field | Meaning |
|---|---|
| `from`, `to` | the ends of the line on the flat board. Their order has no meaning. |
| `radius` | the inside radius |
| `angle` | how far the moving side turns, up to 180°. Positive folds it toward the top of the board, negative toward the bottom. |
| `duty` | `install` for a bend made once, `repeated` for one flexed in service |
| `motion` | for `repeated`: `{ from, to, cycles, travel, temperature }`. `travel` is how far a rolling bend moves along the board. |
| `keepout` | a wall on each side of the line that holes, lands, parts, slots and stiffeners stay behind, besides the limits below |
| `neutral` | the depth of the neutral surface from the inside face; the middle of the stackup when it isn't written |
| `exception` | `{ radius, reference }`: a tighter radius the supplier agreed to, and the document that says so |

The bend curves a strip of the flat board as long as `|angle in radians| × (radius + neutral depth)`, half of it on each side of the line. A rolling bend adds its travel.

```circuit.layout fragment
bend hinge = { from = [40, 0] mm, to = [40, 12] mm, radius = 12 mm, angle = 120 deg, duty = repeated, motion = { from = 0 deg, to = 120 deg, cycles = 100000, travel = 0 mm, temperature = [-20 degC, 60 degC] } }
bend camera = { from = [70, 0] mm, to = [70, 12] mm, radius = 1.5 mm, angle = -90 deg, duty = install }
folding = { fixed = J1, steps = [[camera], { name = close, bends = [hinge] }] }
fold_state flat = { kind = flat }
fold_state open = { kind = service, angles = { hinge = 0 deg } }
```

`fixed` names the footprint, or the point, whose part of the board stays still. Each step folds its bends together, and the steps run in order. With no `steps`, the bends fold one at a time in the order they are written. A `fold_state` is a pose of kind `flat`, `assembly` or `service`; a bend it doesn't list is at its full angle.

The 3D view draws the board at its local thickness, films, adhesive and stiffeners included, flat or in a fold state. The neutral surface keeps its length: a point on it is as far along the folded board as it is along the flat one. Every bend runs as a circular arc of one radius, which is a prescribed shape. RunMat doesn't solve for springback or for how the material settles.

## Coverlay

Coverlay covers every region whose stackup has a `coverlay` layer. `overlap` carries the film into the rigid material beside it. Each entry of `windows` opens the film over an area, and `pad_windows = 0.1 mm` opens a window around each land that much larger than the land.

`exposure` is the bare width each land under the window must keep, and `exposure_length` the bare length, for a contact that slides. DRC measures both with the film shifted by `coverlay_registration` in eight directions and the window narrowed by `coverlay_flow` on every side.

## Stiffeners and tape

`attach` says how a stiffener is held: `kind = bonded` for cured adhesive or `psa` for pressure-sensitive adhesive, with its material and thickness. Give `attach` an `outline` when the adhesive covers less than the plate. Holes in the outline (`holes`) clear leads and fasteners.

`finished = { thickness, tolerance }` is the total thickness a connector grips. DRC adds the board, the adhesive, the plate and anything on the other side, at both ends of their tolerances, where contacts are bare over the stiffener. With no contact there, it checks the whole stiffener.

## Drawing a flex board

In Desktop these commands are on the Board tab. Each one writes only the statements it changes; comments and the order of the rest of the layout stay as they are.

| Command | Use it to |
|---|---|
| Flex stackup | make a flexible stackup for a region, from the foils that run on out of the main stackup, or for the whole board |
| Region, Split region, Merge regions | draw a part of the board that has its own stackup, cut it along a line, or join touching parts |
| Bend, Reverse bend | draw a bend line with its inside radius, angle and direction, or fold it the other way |
| Folding order, Fold state | choose the part that stays still, the order the bends fold in, and named poses |
| Coverlay, Coverlay window | cover one side with film, and open it over contacts |
| Stiffener, Mounting tape | bond a plate behind a connector, or lay mounting tape |

A bend line needs two points and runs on to the board's edges. A region ends at the board's edge and at the regions next to it. The Board tab draws the strip each bend curves, the band kept clear of holes, lands and parts, and an arrow toward the part that moves. In the 3D tab, the Pose menu shows the board flat, in any of its fold states, or fully folded, and the bar below folds it step by step.

## A folded board in an assembly

An assembly places a flex board flat unless the instance names a pose. Write the pose as the instance's configuration: the name of a fold state, or `folded` for every bend at its full angle.

The camera board below starts as a schematic, `camera_tail.circuit`, with its regions and folds in `camera_tail.circuit.layout`:

```circuit file=camera_tail.circuit
circuit camera_tail {
    root = main
    sheet main {
    }
}
```

The assembly places it in its `installed` fold state:

```assembly fragment
import { camera_tail } from "./camera_tail.circuit"

instance camera : camera_tail = {
    configuration = { select = named, name = installed }
}
```

The view, the envelope box, the mass and center of mass, and the interference and clearance checks all use that pose. The board is solid at its local thickness, each bend is a true arc, and its stiffeners, tapes and components are separate bodies, so a finding names the one it is about: `camera (stiffener:backing)`. Where the board's edge crosses a bend at a slant, the solid follows it in steps that reach at most 0.05 mm past the edge.

An edit to a bend radius, a stackup or a fold state changes the solids the next time a check runs. If the board can't fold into the pose, the assembly reports the reason and draws the board flat.

Export STEP takes the same names in its Pose field, and `runmat design export <file> --format step --pose installed` does the same from the command line. The file holds one product for the board and one for each stiffener, tape and component. Solder mask is a product on each side that has any. Turn on **Copper layers** to write the outer copper of each region, with the pours filled, at its own height in the stack. The coverlay over it is then a product too. Without the copper, coverlay is part of the board's solids. Where a track crosses a bend at a slant, its solid follows the track in steps of at most 0.02 mm.

Exporting an assembly to STEP writes each board it places as a sub-assembly of the same products, in the pose its occurrence names.

## Folding and collisions

The bar under the 3D tab folds the board from flat to the pose in the Pose menu, one folding step after another. Fold and Unfold play the motion in either direction and Pause stops it. The slider goes to any point, and the label beside it gives the step and the angle of each bend that is turning. The camera and the selection stay as they are, and unfolding to the start shows the flat board again.

**Folding check** follows the same motion with the board's exact solids and lists what touches on the way. A flex board can clear its housing both flat and installed, and still hit it halfway.

- On the board's 3D tab, it checks the board against itself: its rigid parts, bent strips, stiffeners, tapes and components.
- On an assembly's Evaluate tab, it also checks the board against every other component. Pick the board when the assembly has more than one that folds. The other components stay where the assembly places them, including parts mounted on the end of the board that moves.

Each row names the two parts, the step and bend angles where contact starts and ends, and the largest volume they share. The view opens at the first contact with the touching parts in red, or with the whole board in red in an assembly. Set **Minimum clearance** to list parts that come closer than that distance without touching. When nothing touches, the summary gives the closest approach.

The bends turn as prescribed arcs at their written radius. The check doesn't solve for the shape the flex takes under load, and it doesn't add the tolerances of the board or the housing, so set the clearance to cover them. The check spaces the moments by the gap at each one, so that nothing on the board can cross that gap before the next. Close to contact the farthest point of the board still moves up to 0.5 mm between moments, and a touch shorter than that can be missed. Parts that touch on the flat board, such as a strip and the rigid part it leaves, are checked for overlap, at least every 3° of bend, and not for clearance. Pairs that already overlap on the flat board are listed as a note.

## Rules by region and bend

`:in-region(<region>)` and `:in-bend(<bend>)` narrow a [rule](/docs/ecad/layout#design-rules) to the copper in that place. The main construction goes by its stackup's name. They combine with the net, class and layer selectors:

```circuit.layout fragment
stackup rigid {
    layer "F.Cu" = { kind = copper, thickness = 0.035 mm, weight = 1, material = copper }
    layer core = { kind = core, thickness = 0.8 mm, material = fr4 }
}
stackup flex {
    flexible = true
    layer "F.Cu" = { kind = copper, thickness = 0.035 mm, weight = 1, material = copper }
    layer base = { kind = core, thickness = 0.025 mm, material = polyimide }
}
region tail = { stackup = flex, outline = [[20, 7], [50, 7], [50, 13], [20, 13]] mm }
rule battery = { select = "track:net(VBAT):in-region(tail)", track_width_min = 1.2 mm }
rule camera = { select = "track:in-region(tail):diff-pair", diff_gap = 0.12 mm }
rule tail_space = { between = ["track:in-region(tail)", "copper"], clearance = 0.12 mm }
rule tail_vias = { select = "via:in-region(tail)", annular_min = 0.2 mm }
```

A track that crosses a seam is checked piece by piece, each piece under the rules of the place it is in. Where two items sit on different sides of a seam, the larger of the two places' clearances holds. Within a place, the usual order applies: priority first, then the more specific selector, then the later rule. A finding names the rule that set the value.

DRC reports `rule-conflict` when the rules for a net in one place can't all be met, such as a minimum width above the maximum, so a conflict shows before anything is routed.

## Flex limits

Write the values your fabricator agrees to in `flex_limits`. A finding against a written limit is an error. A limit you leave out takes the default in the table, and a finding against a default is a warning.

| Key | Default | Limit |
|---|---|---|
| `install_one_layer` | 10 × thickness | Least inside radius of a bend made once, over the thickness: one copper layer |
| `install_two_layer` | 10 × thickness | Least inside radius of a bend made once, over the thickness: two copper layers |
| `install_multilayer` | 20 × thickness | Least inside radius of a bend made once, over the thickness: three or more copper layers |
| `repeated_one_layer` | 100 × thickness | Least inside radius of a bend flexed in service, over the thickness: one copper layer |
| `repeated_two_layer` | 150 × thickness | Least inside radius of a bend flexed in service, over the thickness: two copper layers |
| `repeated_multilayer` | none | Least inside radius of a bend flexed in service, over the thickness: three or more copper layers; the construction needs qualifying |
| `bend_setback` | 0.5 mm | Holes, lands and parts to the edge of a bend |
| `stiffener_to_bend` | 0.5 mm | Stiffener edge to the edge of a bend |
| `bend_to_transition` | 0.5 mm | Edge of a bend to rigid material |
| `rigid_setback` | 1 mm | Plated holes in rigid material to the flex |
| `flex_setback` | 1 mm | Holes, lands and parts on flex to rigid material |
| `inside_radius` | 0.8 mm | Inside corner radius of the outline and cutouts in flex |
| `coverlay_web` | 0.35 mm | Coverlay left between two windows |
| `coverlay_radius` | 0 mm | Corner radius of a coverlay window |
| `coverlay_registration` | 0.1 mm | How far the coverlay may shift from the copper |
| `coverlay_flow` | 0.1 mm | How far coverlay adhesive flows into a window |
| `coverlay_overlap` | 0.3 mm | How far the coverlay reaches into rigid material |
| `stiffener_to_edge` | 0 mm | Stiffener edge to the board edge, inside the outline |
| `stiffener_setback` | 1.27 mm | Plated holes in flex to the edge of a stiffener |
| `stiffener_hole` | 0.2 mm | Stiffener hole edge to the edge of the board hole under it |

The defaults are screening values, drawn from the design guidance in IPC-2223 and from published fabricator guidelines. The `coverlay_registration` and `coverlay_flow` defaults are RunMat's own assumptions. Confirm all of them with your fabricator before you order.

The radius check multiplies the ratio by the finished thickness where the bend is, counting plating, cured adhesive and coverlay at the thick end of their tolerances. A two-layer flex 0.15 mm thick needs a 1.5 mm inside radius when it is bent once, and 22.5 mm when it flexes in service. A bend in unbonded leaves is checked leaf by leaf and reported for review. A bend of three or more copper layers in service is reported for qualification, because no ratio covers it.

## Fabrication outputs

The [fabrication set](/docs/ecad/fabrication) of a flex board has more layers than a rigid board's:

| Layer | Draws |
|---|---|
| `F.Coverlay`, `B.Coverlay` | the film as it is cut: its outline with the windows removed |
| `F.Stiffener.<name>`, `B.Stiffener.<name>` | a stiffener's plate |
| `F.Adhesive.<name>`, `B.Adhesive.<name>` | a stiffener's adhesive, or a tape |
| `Region.<name>` | the outline of a region, and of the main construction |
| `Bends` | the bend lines |

A copper layer is one file for the whole board, because a foil that runs through several regions is one sheet of copper. The solder mask file is open wherever the board has no mask, such as on a tail. A side with no mask at all has no mask file.

A Gerber set describes one stackup, so the set also has `<board>-regions.json`. For each region it lists the layers from top to bottom with their materials, thicknesses and tolerances, the file that holds each layer's artwork, and the drill files with holes in the region and the layers those holes pass. It also lists the coverlays, the stiffeners with their adhesives and finished thicknesses, and the bends in folding order. Send it with the Gerber files.

IPC-2581 and ODB++ carry the regions themselves. IPC-2581 has a stackup and a zone for each construction, and a bend area for each bend. ODB++ has a zone for each region, and coverlay, stiffener, adhesive, bend, flex and rigid layers of the matching types. Its coverlay layer draws the windows, as the format asks. Neither has a field for foil grain and temper, the pressing order or a stiffener's finished thickness, so the ODB++ job also holds the region list in its `user` folder. The export's notes name what each format leaves out.

### Fabrication and fold drawings

The `drawing` output of a flex board makes two sheets, as Gerber and PDF, and each names the other.

`<board>-fab-drawing` describes the flat blank:

- **Plan.** Every transition, bend line and stiffener edge has its distance from the datum, the lower left corner of the board's extent. A table repeats those positions, adds the coverlay and its windows, and names the Gerber file that holds each outline.
- **Stackups.** Each construction has a table titled with the regions that use it. Copper rows give the weight, foil, grain and plating. A dash means the layout states no value.
- **Finished thickness.** For each region: the nominal thickness, the least and most that the stated layer tolerances allow, and the thickness where the coverlay is open.
- **Stiffeners and connector gauge.** The plate, the adhesive and how it bonds, the thickness built up under the connector's contacts, and the thickness the connector needs.
- **Sections.** Each section is cut through the bends, with more cuts for any region or stiffener the first ones miss. Heights are stretched so thin films show, and the scale is written above the section.

`<board>-fold-drawing` describes the folding:

- **Operations.** For each fold, in order: the bend's axis, the face it folds toward, the angle, the inside radius, the depth of the neutral surface and the developed length.
- **Duty.** How often each bend moves in service, over what range and at what temperature, and any radius the fabricator agreed to.
- **Views.** The board after each step, then installed. Installed is the first `service` fold state, or every bend at its full angle when the layout has no service state.
- **Installed positions.** X, Y and Z of each part and stiffener, with the direction its face points. A board with more than 12 parts lists the fixed part and the largest part on each piece between bends. The views and positions come from the same pose as the 3D view and STEP.

The developed length of a bend is its angle in radians times the sum of the inside radius and the neutral depth. A 90° bend with a 1.2 mm inside radius in a 0.116 mm tail has its neutral surface 0.058 mm deep, so it takes 1.976 mm of the flat blank.

A layout has no field for the performance class, coupon design or acceptance tests. Write them as `notes` in the [fabrication settings](/docs/ecad/fabrication#settings-saved-with-the-board), and both sheets print them. Each sheet also lists the assumptions RunMat makes where no note says otherwise, such as one microsection coupon for each stackup on a panel. Agree those with the fabricator.

## Checks

| Code | Finds |
|---|---|
| `region-outline`, `region-overlap`, `region-seam` | a region off the board or with no area; two regions that overlap; a sliver of the main construction left along a region's edge |
| `foil-order`, `foil-mismatch`, `stack-step` | stackups that disagree on the order, the copper or the height of a foil they share |
| `lamination` | bonding layers that no pressing cycle cures, or a cycle in an impossible order |
| `layer-not-in-region` | copper on a layer the construction doesn't have there, with the size of the part that is out of place |
| `land-not-outer` | a surface land on a foil that isn't outermost there, or behind the base film |
| `transition-setback` | a plated hole, land or part too near the line between flex and rigid material, with a limit for each side |
| `inside-corner` | an inside corner of flex tighter than `inside_radius` |
| `bend-shape`, `bend-span`, `bend-overlap` | a bend with no radius or angle; one that doesn't cross the board; two that curve the same strip |
| `fold-fixed`, `fold-order`, `fold-state`, `fold-loop` | folding with nothing fixed; a bend in no step or in two; a pose past a bend's angle; a closed loop of board that folding would tear |
| `bend-radius`, `bend-duty`, `bend-qualification` | an inside radius under its limit; a bend with no `duty`; a bend no ratio covers |
| `bend-foil` | a bend flexed in service on electrodeposited copper, or with the grain more than 45° from across the line |
| `via-in-bend`, `hole-in-bend`, `land-in-bend`, `part-in-bend` | a via, hole, land or part in a bend or within `bend_setback` of it |
| `cutout-in-bend`, `outline-in-bend` | a slot that ends in a bend; a board edge that changes width in one |
| `stiffener-in-bend`, `coverlay-in-bend`, `track-in-bend` | a stiffener edge in or near a bend; a coverlay edge in one; a track that turns or changes width in one |
| `bend-in-rigid`, `bend-to-transition` | a bend in rigid material, or too near it |
| `coverlay-web`, `coverlay-corner`, `coverlay-overlap` | film too narrow between windows; a window corner too tight; film that stops short in rigid material |
| `coverlay-exposure`, `land-covered` | a land with too little bare width or length; a land with no window |
| `stiffener-outline`, `stiffener-clash`, `stiffener-hole`, `stiffener-setback` | a stiffener off the board or too near its edge; on a land, a part or another stiffener; too near a lead's hole; a plated hole too near its edge |
| `finished-thickness` | a backed connector thinner or thicker than its connector takes |
| `rule-conflict` | rules for one net in one place that can't all be met |

## Read next

- [Board layout](/docs/ecad/layout)
- [Fabrication outputs and netlists](/docs/ecad/fabrication)
