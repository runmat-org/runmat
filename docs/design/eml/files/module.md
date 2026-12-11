---
description: "A .module file holds shared Engineering Model Language (EML) declarations that other files import: materials, inputs, feature definitions, profiles, tables, rules and circuit library entries."
keywords: [EML, Engineering Model Language, .module, file kind]
---
# .module files

A `.module` file is the Engineering Model Language (EML) file kind for shared declarations. It holds only declarations other files import: no geometry, circuits or studies.

## What it declares

A module may hold materials, inputs and constants, feature definitions, weldment profiles, gauge and bend tables, design and drafting rules, and circuit library entries (`footprint`, `symbol` and `part`). It exports every top-level declaration except those written `private`. [Modules and private](/docs/eml/imports-and-modules#modules-and-private) lists each declaration with an example, and [Materials](/docs/eml/imports-and-modules#materials) describes material records.

## What it connects to

Every other file kind imports from modules: a part or a study imports its materials, a circuit imports its library parts, and a module can import and pass on names from another module.

## Read next

- [Imports, modules and materials](/docs/eml/imports-and-modules)
- [Checks and diagnostics](/docs/eml/checks-and-diagnostics)
