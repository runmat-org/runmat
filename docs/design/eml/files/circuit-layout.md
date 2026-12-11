---
description: "A .circuit.layout file declares the board for one circuit in Engineering Model Language (EML): outline, stackup, footprints, routes, vias, pours, rules and fabrication settings."
keywords: [EML, Engineering Model Language, .circuit.layout, file kind]
---
# .circuit.layout files

A `.circuit.layout` file is the Engineering Model Language (EML) file kind for a printed circuit board. It holds one declaration, `layout <name> { … }`, and sits beside the `.circuit` it lays out.

## What it declares

A layout imports its circuit and names it with `circuit = <name>` as its first statement. It then holds the board outline, the stackup, footprint placements, one route per net with its tracks and vias, pours, rules and fabrication settings. [Board layout](/docs/ecad/layout) is the full reference.

## What it connects to

- The components, nets and net classes come from the `.circuit`; the layout adds where they go.
- An `.assembly` can place the board, and fabrication outputs come from the layout. See [Fabrication outputs and netlists](/docs/ecad/fabrication).

## Read next

- [Lay out a board](/docs/ecad/guides/lay-out-a-board)
- [.fea files](/docs/eml/files/fea)
