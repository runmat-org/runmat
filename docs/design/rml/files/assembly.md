---
description: "An .assembly file places parts and other assemblies in RunMat Model Language (RML) and mates them."
keywords: [RML, RunMat Model Language, .assembly, file kind]
---
# .assembly files

An `.assembly` file is the RunMat Model Language (RML) file kind for a product made of parts. It holds one declaration, `assembly <name> { … }`.

## What it declares

An assembly imports the parts and assemblies it uses and places each one as an `instance`. It holds connectors, mates, patterns, mirrors, fasteners, sketches and features in the assembly, exploded views, motion studies and configurations. [Mechanical CAD file reference: .assembly](/docs/mcad/files#assembly) lists every statement with its reference page.

## What it connects to

- Each instance names a design that an `import` at the top of the file brings in. See [Imports, modules and materials](/docs/rml/imports-and-modules).
- A `.drawing` shows the assembly, and a `.fea` study imports it for its geometry.
- A board from a `.circuit.layout` can be placed in an assembly.

## Read next

- [Build an assembly](/docs/mcad/guides/build-an-assembly)
- [Occurrences and mates](/docs/mcad/assembly/mates)
- [.drawing files](/docs/rml/files/drawing)
