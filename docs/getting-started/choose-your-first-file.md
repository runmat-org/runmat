---
description: Pick the RunMat file kind for what you want to do first, MATLAB code, a part, a circuit or a simulation study, and go to its first tutorial.
keywords: [get started, first file, .m, .part, .assembly, .circuit, .fea, EML, MATLAB syntax]
---
# Choose your first file

RunMat keeps all work in text files in a project folder. Math is written in MATLAB syntax in `.m` files. Models (parts, assemblies, circuits, boards and simulation studies) are written in Engineering Model Language (EML). Start with the file kind for the job you came to do:

| To | Write | Start with |
|---|---|---|
| Compute or plot with MATLAB code | `.m` | [First math script](/docs/get-started/first-math-script) |
| Model a part or an assembly | `.part`, `.assembly` | [First part](/docs/get-started/first-part) |
| Draw a schematic or lay out a board | `.circuit` | [First circuit](/docs/get-started/first-circuit) |
| Simulate stress, heat, flow or fields | `.fea` | [First simulation](/docs/get-started/first-simulation) |

The file kinds work together in one project. A part can take a value from a `.m` function, a study imports a part's geometry, and `.m` code reads a study's results.

## Read next

- [Projects and runmat.toml](/docs/get-started/projects)
- [What Engineering Model Language is](/docs/eml)
