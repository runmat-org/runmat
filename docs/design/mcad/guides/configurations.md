---
description: Build a product family in RunMat MCAD. Give one part several configurations with their own sizes, suppressed features and part numbers, make left- and right-hand versions, place each configuration in an assembly, give the assembly its own configurations and display states, and export and draw every member of the family.
keywords: [product family, configurations, design table, dash numbers, part numbers, suppress feature, left hand, right hand, opposite hand, mirror, family of parts, assembly configuration, display state]
---
# Product families and configurations

A product family is one design sold or built in several versions: lengths, thicknesses, with or without a feature, left and right hand. In RunMat MCAD the family lives in one `.part` file as a list of configurations, and every assembly, drawing, BOM and export can name a member by its configuration.

This guide makes a family of angle brackets: a standard size, a long version, a thick version, a version without its stiffening rib, and a left-hand version.

## 1. One part with inputs

Start from a part whose sizes are inputs. Each configuration then sets inputs instead of copying geometry.

```part file=angle_bracket.part
part angle_bracket {
    input length : length = 60 mm
    input width : length = 30 mm
    input thickness : length = 4 mm
    input bolt_at : length = 12 mm

    sketch s on origin.xy {
        l1 = line(start = [0 mm, 0 mm], end = [input.length, 0 mm])
        l2 = line(start = [input.length, 0 mm], end = [input.length, input.width])
        l3 = line(start = [input.length, input.width], end = [0 mm, input.width])
        l4 = line(start = [0 mm, input.width], end = [0 mm, 0 mm])
    }
    feature body = extrude(profile = sketch.s, distance = input.thickness)
    sketch r on origin.xy {
        b1 = line(start = [10 mm, 13 mm], end = [50 mm, 13 mm])
        b2 = line(start = [50 mm, 13 mm], end = [50 mm, 17 mm])
        b3 = line(start = [50 mm, 17 mm], end = [10 mm, 17 mm])
        b4 = line(start = [10 mm, 17 mm], end = [10 mm, 13 mm])
    }
    feature rib = extrude(profile = sketch.r, distance = 8 mm, mode = add)
    feature bolt = hole(face = feature.body.face.end, at = { a = point(input.bolt_at, 6 mm, input.thickness) }, diameter = 5.5 mm, through_all = true)

    output angle_bracket = { body = feature.body.body, part_number = "AB-060", description = "Angle bracket, 60 mm" }

    configuration long = {
        inputs = { length = 90 mm }
        part_number = "AB-090"
        description = "Angle bracket, 90 mm"
    }
    configuration thick = { features = { body = { distance = 6 mm } }, part_number = "AB-060-T", description = "Angle bracket, 6 mm plate" }
    configuration plain = { suppress = [feature.rib], part_number = "AB-060-P", description = "Angle bracket, no rib" }
    configuration left = {
        inputs = { bolt_at = 48 mm }
        part_number = "AB-060-L"
        description = "Angle bracket, left hand"
    }
}
```

## 2. What each configuration changes

- `long` sets an input: the length is 90 mm, and everything built from `input.length` follows.
- `thick` sets a feature's own parameter, the extrude distance, without adding an input for it.
- `plain` suppresses the rib. Features after a suppressed feature rebuild without it.
- `left` moves the bolt hole to the other end, which makes it the right-hand bracket's mirror image about its mid-plane (x = 30 mm), and gives it its own part number. An assembly's mirror places it as the other hand (step 4).

Every configuration sets its own `part_number` and `description`, and these flow to the BOM, the title blocks and STEP product names. Fields a configuration leaves out keep the part's defaults. A configuration that names an input, a feature or a parameter the part doesn't have is an error on the configuration.

In the Desktop, the Configurations list activates a member and recompiles the part in it. An edit made while a member is active can apply to all configurations, to the active one only, or to members you pick, and the Outline marks the features a member suppresses or sets.

## 3. Place members in an assembly

An occurrence selects a member by name, or sets inputs directly for a one-off size:

```assembly file=frame.assembly
import { angle_bracket } from "./angle_bracket.part"

assembly frame {
    instance standard : angle_bracket
    instance long_one : angle_bracket = {
        configuration = { select = named, name = long }
        placement = offset(translation = [0 mm, 50 mm, 0 mm])
    }
    instance custom : angle_bracket = {
        inputs = { length = 75 mm }
        placement = offset(translation = [0 mm, 100 mm, 0 mm])
    }
}
```

The Outline labels each occurrence with its member or its input values in display units (`length 75 mm`), and the BOM lists each part number with its count.

## 4. Left and right hand

A mirror in an assembly reflects occurrences about a plane. For a part that is its own mirror image, `hand = symmetric(…)` reuses the same design. For a handed part, `hand = opposite(…)` places the opposite-hand member, so the BOM lists both part numbers. Its `point` and `normal` give the plane, in the part's own coordinates, about which that member mirrors the seed:

```assembly file=pair.assembly
import { angle_bracket } from "./angle_bracket.part"

assembly pair {
    instance right : angle_bracket
    mirror left_side = {
        seeds = [right]
        plane = explicit(point = [0 mm, 0 mm, 0 mm], normal = [1, 0, 0])
        hand = opposite(source = { definition = { kind = part, name = angle_bracket } }, configuration = { select = named, name = left }, point = [30 mm, 0 mm, 0 mm], normal = [1, 0, 0])
    }
}
```

## 5. Export and draw the family

```sh
runmat design export angle_bracket.part --format step --configuration long --out step
runmat design export angle_bracket.part --format step --all-configurations --out step
```

`--all-configurations` writes one STEP file per member. A drawing's title block reads the part number and description of the configuration it shows, so the same `.drawing` exported as DXF with `--all-configurations` writes every sheet once per member, each with its own part number.

To try a size without adding a member, use a run instead: `design.inspect` with `set` regenerates the part at the given input values and leaves the file unchanged. See [Scripting and sweeps](/docs/mcad/scripting).

## 6. Configurations and display states of an assembly

An assembly has configurations of its own. Each one sets some of the assembly's inputs and can suppress components. A display state changes only what the view shows: it hides components and leaves the BOM, mass properties and studies as they are.

```assembly file=rack.assembly
import { angle_bracket } from "./angle_bracket.part"

assembly rack {
    input spacing : length = 50 mm
    instance first : angle_bracket
    instance second : angle_bracket = {
        placement = offset(translation = [0 mm, input.spacing, 0 mm])
    }
    instance spare : angle_bracket = {
        placement = offset(translation = [0 mm, 150 mm, 0 mm])
    }

    configuration wide = { inputs = { spacing = 90 mm }, suppress = [spare] }
    display_state no_spare = { hidden = [spare] }
}
```

In this example, `wide` moves the second bracket to 90 mm and drops the spare from the assembly, its BOM and its mass. `no_spare` keeps the spare in the assembly and hides it in the view.

To add or change one in the Desktop, run **Configurations and display states** (Manage tab). Choose **Configuration** or **Display state** and give it a name. A configuration takes its input values as `spacing = 90 mm, depth = 20 mm`, and each name must be one of the assembly's inputs. Pick the components it suppresses in **Suppressed components**. A display state takes **Hidden components** instead. Giving the name of an existing configuration or display state changes it in place.

The Outline lists both kinds under **Configurations**. To edit one, open the Configurations command from its row. To remove one, delete its row. The document bar's **Configuration** menu switches the active configuration: the view, BOM, checks and exports follow it, and its row reads `(active)`. To apply a display state, run **Display state** from its row; **Visibility > Show all** shows every component again.

## Next

- [Configurations](/docs/mcad/part/configurations) lists every field a configuration takes.
- [Patterns, mirrors and fasteners](/docs/mcad/assembly/patterns-and-mirrors#mirrors) covers mirrors in full.

## Read next

- [MCAD file reference](/docs/mcad/files)
- [Sketches and constraints](/docs/mcad/part/sketches)
