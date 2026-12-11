---
description: The Math tab covers RunMat's MATLAB-syntax language and runtime. Write .m scripts and functions, call builtins, plot, run on the GPU, and learn how the compiler and runtime execute your code.
keywords: [RunMat math, MATLAB syntax, .m files, MATLAB compatibility, builtins, GPU, plotting, runtime]
---
# Math

Math in RunMat is written in MATLAB syntax, in `.m` scripts and functions. RunMat Desktop, the `runmat` command line and the agent run the same `.m` files, on the CPU and, where it pays off, on the GPU. The compatibility target is MATLAB R2026a; [MATLAB compatibility](/docs/runtime/matlab-compatibility) lists what that covers.

`.m` code is also the computation behind the model files. A part, a circuit or a `.fea` study written in Engineering Model Language (EML) calls `.m` functions for computed values, generated signals and generated geometry; see [Calling MATLAB from EML](/docs/eml/calling-matlab). Libraries in Python, C and C++, Java and Fortran are called from `.m` code through [Interop](/docs/interop).

## Where to start

| To | Read |
|---|---|
| Run a first script | [First math script](/docs/get-started/first-math-script) |
| Check whether existing MATLAB code runs | [MATLAB compatibility](/docs/runtime/matlab-compatibility) |
| Look up a function's syntax and examples | [Function reference](/docs/reference/builtins) |
| Organize code into a project with dependencies | [Projects and runmat.toml](/docs/get-started/projects) and [Packages](/docs/runtime/packages) |
| Run code from scripts and CI | [Command line](/docs/runtime/getting-started/cli) |

## What the Math tab covers

| Section | What it covers |
|---|---|
| MATLAB language | Compatibility with MATLAB, the language extensions RunMat adds, the command line and configuration |
| Language and reference | Values and types, functions, classes (`classdef`), the builtin function reference and the glossary |
| Projects and packages | Module composition, packages, the hosted registry, publishing, package security, migrating toolboxes and packages in CI |
| GPU acceleration | How array work moves to the GPU, kernel fusion, and the `wgpu` backend on Vulkan, Metal, DirectX and WebGPU devices |
| Plotting | Figures and handles, rendering, replay and export |
| Sessions and execution | The session engine, workspaces, variable inspection, async, parallel and remote execution, and errors |
| Filesystem and platform | The filesystem abstraction, datasets, the WebAssembly bindings and the language server |
| Compiler and execution engines | The lexer and parser, HIR and MIR, the virtual machine, the JIT and memory management |
| Runtime development | Authoring builtins, the native extension ABI, building, testing, benchmarking and telemetry |

The compiler, execution engine and runtime development sections explain how RunMat works inside. Writing and running `.m` code needs none of them.

## Read next

- [MATLAB compatibility](/docs/runtime/matlab-compatibility)
- [First math script](/docs/get-started/first-math-script)
