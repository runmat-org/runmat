<p align="center">
  <a href="https://runmat.com"><img src="https://raw.githubusercontent.com/runmat-org/runmat/main/.github/assets/runmat-symbol.svg" alt="RunMat" height="72"></a>
</p>

<h1 align="center">RunMat</h1>

<p align="center">
  <strong>Compiler for math, simulation, geometry and circuits.</strong>
</p>

<p align="center">
  <a href="https://github.com/runmat-org/runmat/actions"><img src="https://img.shields.io/github/actions/workflow/status/runmat-org/runmat/ci.yml?branch=main" alt="Build status"></a>
  <a href="https://runmat.com/license"><img src="https://img.shields.io/badge/license-BSL--1.1-blue.svg" alt="License: BSL 1.1"></a>
  <a href="https://crates.io/crates/runmat"><img src="https://img.shields.io/crates/v/runmat.svg" alt="crates.io"></a>
  <a href="https://www.npmjs.com/package/runmat"><img src="https://img.shields.io/npm/v/runmat.svg" alt="npm"></a>
</p>

<p align="center">
  <a href="https://runmat.com/sandbox"><strong>Try it in your browser</strong></a>
  ·
  <a href="https://runmat.com/download"><strong>Download RunMat</strong></a>
  ·
  <a href="https://runmat.com/docs">Docs</a>
  ·
  <a href="https://runmat.com/pricing">Pricing</a>
</p>

<table>
<tr>
<td width="50%"><a href="https://runmat.com/math"><picture><source media="(prefers-color-scheme: light)" srcset="https://runmat.com/home-assets/download/app-demo-light.webp"><img src="https://runmat.com/home-assets/download/app-demo-dark.webp" alt="A MATLAB-syntax script in RunMat plotting four drones mapping terrain beside each drone's position error"></picture></a><br><a href="https://runmat.com/math"><strong>Math</strong></a>: MATLAB-syntax code on CPUs and GPUs, with interactive 2D and 3D plots.</td>
<td width="50%"><a href="https://runmat.com/cad"><picture><source media="(prefers-color-scheme: light)" srcset="https://runmat.com/design-assets/airliner-rivet-app/airliner-rivet-app-light.webp"><img src="https://runmat.com/design-assets/airliner-rivet-app/airliner-rivet-app-dark.webp" alt="An airliner assembly modeled in RunMat MCAD"></picture></a><br><a href="https://runmat.com/cad"><strong>MCAD</strong></a>: parametric parts, assemblies and drawings.</td>
</tr>
<tr>
<td width="50%"><a href="https://runmat.com/pcb-design"><picture><source media="(prefers-color-scheme: light)" srcset="https://runmat.com/design-assets/daq-board-r4-app/daq-board-r4-app-light.webp"><img src="https://runmat.com/design-assets/daq-board-r4-app/daq-board-r4-app-dark.webp" alt="A data-acquisition circuit board laid out in RunMat ECAD"></picture></a><br><a href="https://runmat.com/pcb-design"><strong>ECAD</strong></a>: schematics, board layouts and circuit simulation.</td>
<td width="50%"><a href="https://runmat.com/simulation"><picture><source media="(prefers-color-scheme: light)" srcset="https://runmat.com/design-assets/bracket-sideload-app/bracket-sideload-app-light.webp"><img src="https://runmat.com/design-assets/bracket-sideload-app/bracket-sideload-app-dark.webp" alt="A bracket's von Mises stress result in RunMat"></picture></a><br><a href="https://runmat.com/simulation"><strong>Simulation</strong></a>: stress, heat, vibration and flow on your parts.</td>
</tr>
</table>

RunMat is a MATLAB-syntax runtime with GPU acceleration. Parts, circuit boards and simulations are text files you can edit by hand, in the visual editors, or from Claude Code, Codex and other MCP clients.

This repository is the RunMat runtime: the compiler, virtual machine, GPU engine, plotting and command-line tool behind the [desktop app](https://runmat.com/download) and the [browser version](https://runmat.com/sandbox).

## Install

```bash
# macOS and Linux
curl -fsSL https://runmat.com/install.sh | sh
```

```powershell
# Windows PowerShell
iwr https://runmat.com/install.ps1 | iex
```

Homebrew: `brew install runmat-org/tap/runmat`. Cargo: `cargo install runmat` builds from source and needs the [native build dependencies](https://runmat.com/docs/runtime/development). For the desktop app with the visual editors, [download RunMat](https://runmat.com/download).

## Run MATLAB-syntax code on CPUs and GPUs

RunMat runs `.m` scripts, functions, classes and packages with [2,400+ math and physics functions](https://runmat.com/docs/reference/builtins). It [fuses chains of array operations into GPU kernels](https://runmat.com/docs/runtime/gpu) on Metal, DirectX 12, Vulkan or WebGPU, and keeps small workloads on the CPU. You write ordinary array code, with no device arrays to manage.

```matlab
x = rand(10_000_000, 1, "single");
y = sin(x) .* exp(-x / single(10));
m = mean(tanh(y) + single(0.1) .* y, "all");

t = 0:0.01:10;
plot(t, sin(t)); title("Sine wave"); grid on;
```

Plots are [interactive and GPU-rendered](https://runmat.com/docs/runtime/plotting), in 2D and 3D. See [MATLAB compatibility](https://runmat.com/docs/runtime/matlab-compatibility) for the supported language.

## Command line

```bash
# Run a script
runmat analysis.m

# Check code without running it
runmat check analysis.m

# Run the project's MATLAB-style tests
runmat test

# Build a native executable
runmat compile analysis.m -o analysis
```

The [command-line guide](https://runmat.com/docs/runtime/getting-started/cli) covers every command and option.

## Parallel loops and clusters

`parfor`, `parpool` and asynchronous functions follow MATLAB's Parallel Computing Toolbox APIs. Workers run as isolated local processes in the CLI and Desktop, and as web workers in the browser.

```matlab
results = zeros(1, 100);
parfor k = 1:100
    results(k) = max(abs(eig(rand(200))));
end
```

Simulation studies fan out the same way. A sweep in Engineering Model Language (EML) runs one case per load:

```
sweep envelope over study.bracket_response {
    axis service_load {
        half = 0.5 kN
        nominal = 1.0 kN
        overload = 1.5 kN
    }
}
```

To run the same command on other machines, create a cluster once, join the machines to it, and add `--cluster`:

```bash
# Once
runmat cluster create --name engineering

# On each machine that does the work
runmat cluster join engineering

# From your computer
runmat analysis.m --cluster engineering
```

See [parallel computing](https://runmat.com/docs/runtime/execution/parallel) and [running on a cluster](https://runmat.com/docs/runtime/execution/remote).

## Read and write data in cloud object storage

File functions read and write `s3://`, `gs://`, `wasbs://` and `runmat-server://` paths, natively and in the browser. Large files in RunMat cloud projects (`runmat-server://`) transfer as parallel ranged requests. [Datasets](https://runmat.com/docs/runtime/fs/datasets) store large named arrays in chunks on local disk, browser storage or cloud object storage, and read and write them in slices. See [files and storage](https://runmat.com/docs/runtime/fs).

## Cloud projects

Cloud projects open in RunMat Desktop, the browser and the CLI. Sign in with `runmat login`, pick a project with `runmat project select`, and `runmat remote run` runs a script locally against the project's files. The CLI also covers file history, snapshots you can restore, and git-style project sync. See [the command-line guide](https://runmat.com/docs/runtime/getting-started/cli).

## CAD, PCB design and simulation

Projects also hold engineering models as text files in [EML](https://runmat.com/docs/eml), and those files can call your MATLAB-syntax functions. The same runtime powers three products:

- **[RunMat](https://runmat.com):** math and code: MATLAB-syntax scripts, functions, plots and tests (`.m`).
- **[CompileCAD](https://compilecad.com):** parametric parts, assemblies and drawings (`.part`, `.assembly`, `.drawing`), and schematics, board layouts and circuit simulation (`.circuit`, `.circuit.layout`).
- **[RunPhysics](https://runphysics.com):** stress, heat, vibration and flow studies on your parts (`.fea`).

A part is a short text file:

```
part standoff {
    sketch s on origin.xy {
        c = circle(center = [0 mm, 0 mm], radius = 3 mm)
    }
    feature body = extrude(profile = sketch.s, distance = 10 mm)
    output standoff = { body = feature.body.body, part_number = "SO-M3-10" }
}
```

RunMat checks every file the way a compiler checks code, with errors on wrong units and invalid geometry, so an AI agent can make changes and see right away whether they hold.

## Where your code runs

Your code, models and simulations run on your own computer, or on machines you add to a cluster. RunMat Server is needed only for optional multiplayer features such as shared cloud projects, for coordinating parallel and cluster runs (end-to-end encrypted), and, in the browser, for signing requests to your cloud storage so the page never holds the key. Ordinary `.m` code and local meshing and solving run offline with no account.

## Embed the runtime

The `runmat` npm package runs the same runtime in browsers, workers and Node. See the [embedding guide](https://runmat.com/docs/runtime/wasm):

```ts
import { initRunMat } from "runmat";

const session = await initRunMat();
const result = await session.executeRequest({
  source: { kind: "text", name: "<repl>", text: "A = magic(3); disp(A)" },
});
console.log(result.stdout);
```

## Documentation

- [Install](https://runmat.com/docs/get-started/install)
- [Command-line guide](https://runmat.com/docs/runtime/getting-started/cli)
- [MATLAB compatibility](https://runmat.com/docs/runtime/matlab-compatibility)
- [Function reference](https://runmat.com/docs/reference/builtins)
- [Engineering Model Language](https://runmat.com/docs/eml)
- [Build from source and contribute](https://runmat.com/docs/runtime/development)

## License

RunMat is licensed under the [Business Source License 1.1 with the RunMat Free Use grant](https://runmat.com/license). It is free for eligible individuals, education, open-source projects and smaller organizations; see [pricing](https://runmat.com/pricing) for plans. Each version becomes available under Apache License 2.0 three years after it is first published.

RunMat is a trademark of Dystr, Inc. MATLAB is a registered trademark of The MathWorks, Inc. RunMat is not affiliated with, endorsed by, or sponsored by The MathWorks, Inc.
