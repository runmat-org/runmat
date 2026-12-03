---
description: "A .module file holds shared RunMat Model Language (RML) declarations that other files import: materials, inputs, feature definitions, profiles, tables, rules and circuit library entries."
keywords: [RML, RunMat Model Language, .module, file kind]
---
# .module files

A `.module` file is the RunMat Model Language (RML) file kind for shared declarations. It holds only declarations other files import: no geometry, circuits or studies.

## What it declares

A module may hold materials, inputs and constants, feature definitions, weldment profiles, gauge and bend tables, design and drafting rules, and circuit library entries (`footprint`, `symbol` and `part`). It exports every top-level declaration except those written `private`. [Modules and private](/docs/rml/imports-and-modules#modules-and-private) lists each declaration with an example, and [Materials](/docs/rml/imports-and-modules#materials) describes material records.

## What it connects to

Every other file kind imports from modules: a part or a study imports its materials, a circuit imports its library parts, and a module can import and pass on names from another module.

## Read next

- [Imports, modules and materials](/docs/rml/imports-and-modules)
- [Checks and diagnostics](/docs/rml/checks-and-diagnostics)
