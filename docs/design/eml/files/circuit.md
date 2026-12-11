---
description: "A .circuit file declares a schematic in Engineering Model Language (EML): sheets, ports, components, nets, net classes, variants and simulation sections."
keywords: [EML, Engineering Model Language, .circuit, file kind]
---
# .circuit files

A `.circuit` file is the Engineering Model Language (EML) file kind for a schematic. It holds one declaration, `circuit <name> { … }`.

## What it declares

A circuit holds its top sheet, design parameters, net classes, interfaces, variants, sheets and simulation sections. Each sheet holds ports, components, nets, buses, harnesses, sheet instances and connections. [Electrical CAD file reference: statements](/docs/ecad/files#statements) lists every statement with its reference page.

## What it connects to

- A `.circuit.layout` beside it holds the board for the circuit.
- Library footprints, symbols and parts come from `.module` files through imports. See [Electrical CAD file reference: library files and imports](/docs/ecad/files#library-files-and-imports).
- A component value can call a `.m` function. See [Calling MATLAB from EML](/docs/eml/calling-matlab#circuit-values).

## Read next

- [First circuit](/docs/get-started/first-circuit)
- [Draw a schematic](/docs/ecad/guides/draw-a-schematic)
- [.circuit.layout files](/docs/eml/files/circuit-layout)
