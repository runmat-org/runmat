# runmat

`runmat` is the RunMat command-line tool. It runs MATLAB-syntax `.m` scripts, functions, classes and packages on CPUs and GPUs, checks code without running it, runs MATLAB-style tests, and compiles programs into standalone native executables. The same binary checks and exports CAD parts, assemblies, drawings and circuits, and meshes and runs `.fea` simulation studies. Install this crate when you want the `runmat` binary from source; for the desktop app with the visual editors, [download RunMat](https://runmat.com/download), or [try it in your browser](https://runmat.com/sandbox).

## Install

```bash
cargo install runmat
```

`cargo install` builds from source and needs the native libraries listed in the [build guide](https://runmat.com/docs/runtime/development/build-system): BLAS/LAPACK, HDF5, ZeroMQ, OpenSSL, the GPU and windowing stack, and CMake for the bundled OpenCascade (OCCT) build used by CAD import. To build without OCCT, and therefore without STEP, IGES and B-rep import:

```bash
cargo install runmat --no-default-features --features gui,blas-lapack,wgpu,jit
```

Prebuilt binaries install without a Rust toolchain:

```bash
# macOS and Linux
curl -fsSL https://runmat.com/install.sh | sh

# Homebrew
brew install runmat-org/tap/runmat
```

On Windows PowerShell, run `iwr https://runmat.com/install.ps1 | iex`. See [Install RunMat](https://runmat.com/docs/get-started/install) for every option.

## Run, check, test and compile code

```bash
runmat analysis.m                     # run a script
runmat repl                           # interactive session
runmat check analysis.m               # check code without running it
runmat test                           # discover and run the project's MATLAB-style tests
runmat compile analysis.m -o analysis # build a standalone native executable
```

Array code runs on the GPU through Metal, DirectX 12 or Vulkan when that is faster, and on the CPU otherwise. Plots open in an interactive GPU-rendered window, or export to image files in headless runs. See the [command-line guide](https://runmat.com/docs/runtime/getting-started/cli) for every command and option, and [MATLAB compatibility](https://runmat.com/docs/runtime/matlab-compatibility) for the supported language.

## CAD, circuits and simulation studies

Parts, assemblies, drawings, circuits and simulation studies are text files in [Engineering Model Language (EML)](https://runmat.com/docs/eml). The CLI checks and processes them the way it checks code:

```bash
runmat check bracket.part     # regenerate a part and report errors
runmat check board.circuit    # run a circuit's ERC, review and DRC checks
runmat fmt models/            # print design files in canonical form
runmat run bracket.fea        # run a simulation study
```

`runmat mesh` builds a solver mesh from STEP, IGES or B-rep geometry, and `runmat design export` writes a design file to an exchange format. See [CompileCAD](https://compilecad.com) for CAD and circuit design, and [RunPhysics](https://runphysics.com) for simulation.

## Parallel work, clusters and cloud projects

`parfor`, `parpool` and asynchronous functions run on local worker processes. `runmat cluster create` and `runmat cluster join` set up a cluster of your own machines, and `--cluster <name>` runs a command on it. `runmat login`, `runmat project` and `runmat remote` work with RunMat cloud projects. See [parallel execution](https://runmat.com/docs/runtime/execution/parallel) and [remote execution](https://runmat.com/docs/runtime/execution/remote).

## Use as a library

The crate also exposes its command-line definition (`runmat::Cli`) and command implementations for RunMat's own tools. That library API is internal and changes between releases. To embed RunMat in Rust, see [`runmat-core`](https://crates.io/crates/runmat-core); to embed it in a browser or Node, use the [`runmat` npm package](https://www.npmjs.com/package/runmat).

## Part of RunMat

This crate is the front door to [RunMat](https://runmat.com), the MATLAB-syntax runtime that RunMat Desktop, the browser sandbox, CompileCAD and RunPhysics share. All of them run on the same runtime, GPU math, parallel execution and sign-in.

- Product: https://runmat.com
- Docs: https://runmat.com/docs
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.

RunMat is a trademark of Dystr, Inc. MATLAB is a registered trademark of The MathWorks, Inc. RunMat is not affiliated with, endorsed by, or sponsored by The MathWorks, Inc.
