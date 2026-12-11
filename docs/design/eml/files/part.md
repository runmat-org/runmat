---
description: "A .part file declares one part in Engineering Model Language (EML): inputs, sketches, a feature history, outputs, regions, materials and configurations."
keywords: [EML, Engineering Model Language, .part, file kind]
---
# .part files

A `.part` file is the Engineering Model Language (EML) file kind for one mechanical part. It holds one declaration, `part <name> { … }`, and the name matches the file name: `bracket.part` holds `part bracket`.

## What it declares

A part holds inputs and `let` values, sketches, a feature history, the outputs it delivers, named regions, published values, materials, semantic PMI and 3D annotations, and configurations. [Mechanical CAD file reference: .part](/docs/mcad/files#part) lists every statement with its reference page.

## What it connects to

- An `.assembly` imports the part and places it with `instance`. A `.drawing` imports it and shows it in views.
- A `.fea` study imports the part and reads its geometry and region names.
- The part imports materials, profiles and feature definitions from `.module` files, and calls `.m` functions in its folder for computed values. See [Calling MATLAB from EML](/docs/eml/calling-matlab).

## Read next

- [First part](/docs/get-started/first-part)
- [Model a part](/docs/mcad/guides/model-a-part)
- [.assembly files](/docs/eml/files/assembly)
