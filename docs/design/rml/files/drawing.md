---
description: "A .drawing file lays out sheets, views of a part or an assembly, annotations and tables in RunMat Model Language (RML)."
keywords: [RML, RunMat Model Language, .drawing, file kind]
---
# .drawing files

A `.drawing` file is the RunMat Model Language (RML) file kind for a technical drawing. It holds one declaration, `drawing <name> { … }`.

## What it declares

A drawing holds sheet formats and sheets. Each sheet holds its views of a part or an assembly, its annotations (dimensions, callouts, GD&T frames, notes, balloons) and its tables (BOM, hole, revision, bend, weld and cut-list). [Mechanical CAD file reference: .drawing](/docs/mcad/files#drawing) lists every statement with its reference page.

## What it connects to

A drawing imports the parts and assemblies its views show and names each one with `model = <name>`. When a part or assembly changes, the views and dimensions that show it update to match.

## Read next

- [Make a drawing](/docs/mcad/guides/make-a-drawing)
- [Drawing views and annotations](/docs/mcad/drawing/views-and-annotations)
- [.circuit files](/docs/rml/files/circuit)
