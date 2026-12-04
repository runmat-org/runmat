# WASM & TypeScript/JavaScript

Use the `runmat` npm package when embedding RunMat in a browser, web worker, Electron app, or Node-based tool.

```bash
npm install runmat
```

The public entrypoint is `initRunMat`. It loads the WASM module, resolves optional startup assets, creates a `RunMatSessionHandle`, and returns an object for executing MATLAB-compatible source.

## First Execution

```ts
import { initRunMat } from "runmat";

const session = await initRunMat({
  language: { compat: "matlab" }
});

const result = await session.executeRequest({
  source: {
    kind: "text",
    name: "<repl>",
    text: "A = magic(3); disp(A)"
  }
});

console.log(result.stdout);
console.log(result.workspace.values);

session.dispose();
```

`executeRequest` accepts either inline source or a path resolved through the configured filesystem provider:

```ts
await session.executeRequest({
  source: { kind: "path", path: "src/main.m" }
});
```

## Initialization Options

`initRunMat` options fall into a few practical groups.

| Group | Options | Purpose |
| --- | --- | --- |
| Runtime | `enableJit`, `language.compat` | Control native-code tiering and select the `runmat` (default), `matlab`, or `strict` language policy. |
| GPU | `enableGpu`, `wgpuPowerPreference`, `wgpuForceFallbackAdapter` | Request WebGPU acceleration and adapter preferences. |
| Filesystem | `fsProvider` | Provide file I/O for `load`, `save`, scripts, and path execution. |
| Application settings | `applicationSettings` | Select `"isolatedMemory"` for session-local preferences and user paths; omission retains browser IndexedDB persistence. |
| Plotting | `plotCanvas`, `scatterTargetPoints`, `surfaceVertexBudget` | Attach a canvas and tune plotting LOD defaults. |
| Diagnostics | `telemetryConsent`, `telemetryId`, `logLevel`, `emitFusionPlan`, `callstackLimit`, `errorNamespace` | Configure logging, telemetry, error detail, and optional fusion-plan payloads. |

GPU is requested by default, but the wrapper checks for `navigator.gpu` and falls back to CPU execution when WebGPU is unavailable.

Node hosts supply `wasmModule` bytes from the same SDK build, a filesystem provider, and `applicationSettings: "isolatedMemory"`. Preferences and user-path changes survive `resetSession()` and last for that session only. Application settings are separate from script files and package storage; an in-memory filesystem alone does not replace the browser application-settings authority.

## Results

`executeRequest` resolves to an `ExecuteResult`.

| Field | Use |
| --- | --- |
| `flow`, `valueText`, `valueJson` | Returned value or output-list information. |
| `displayEvents` | Values displayed during execution. |
| `stdout` | Buffered stdout/stderr stream entries. |
| `workspace` | Workspace snapshot with names, types, shapes, residency, previews, and preview tokens. |
| `figuresTouched` | Figure handles changed by the request. |
| `warnings` | Structured MATLAB warning entries. |
| `stdinEvents` | Prompt/response transcript for interactive input. |
| `error` | Structured syntax, semantic, compile, or runtime error details. |
| `profiling`, `fusionPlan` | Optional performance and acceleration diagnostics. |

Execution errors are exposed as structured result data and are also coerced into useful JavaScript errors on rejected wrapper calls.

## Workspace Inspection

Each workspace entry includes class, shape, dtype, residency, small previews, and an optional `previewToken`. Hosts can use those entries to build variable panes without asking MATLAB to print variables.

```ts
const entry = result.workspace.values.find((value) => value.name === "A");

if (entry?.previewToken) {
  const full = await session.materializeVariable(entry.previewToken, {
    limit: 4096
  });
  console.log(full.valueText);
}
```

`materializeVariable` can also use `{ name }` or `{ previewToken, name }` selectors. Slice options are available for large arrays.

## Filesystem Providers

RunMat file I/O is backed by a JavaScript filesystem provider. If no provider is passed, the wrapper creates a default provider that tries IndexedDB and falls back to memory.

```ts
import {
  createInMemoryFsProvider,
  createIndexedDbFsHandle,
  createRemoteFsProvider,
  initRunMat
} from "runmat";

const session = await initRunMat({
  fsProvider: createInMemoryFsProvider()
});
```

Common choices:

| Provider | Use |
| --- | --- |
| `createInMemoryFsProvider` | Tests, examples, and ephemeral sessions. |
| `createIndexedDbFsHandle` / `createIndexedDbFsProvider` | Browser persistence. |
| `createDefaultFsProvider` | IndexedDB with memory fallback. |
| `createRemoteFsProvider` | A RunMat cloud project's files, through the RunMat server (`baseUrl` is the project's API base, for example `https://api.runmat.com/v1/projects/PROJECT_ID`; options `authToken`, `headers`, `chunkBytes`, `timeoutMs`). |

The provider contract covers reads, writes, metadata, directory listing, deletion, rename, and related file operations used by MATLAB-compatible I/O builtins.

### Remote locations

File functions also read and write `s3://`, `gs://`, `wasbs://`, `hdfs://`, `runmat-server://` and `http(s)://` locations in the browser, whatever provider is installed. Pass the settings these locations need as `remoteLocations`:

```ts
const session = await initRunMat({
  remoteLocations: { serverUrl, token, projectId, azureSasToken, webhdfsUrl, hadoopUserName }
});
session.setRemoteLocations({ serverUrl, token, projectId: nextProjectId });
```

Every field is optional. `serverUrl`, `token` and `projectId` let the RunMat server sign `s3://` and `gs://` requests and serve `runmat-server://`. `setRemoteLocations(null)` clears the settings. See [Read and Write Remote Data](/docs/runtime/fs/remote-data#credentials-in-the-browser) for each field and the CORS rules each bucket needs.

## Streams And Interaction

Hosts can stream output before `executeRequest` resolves:

```ts
const id = await import("runmat").then(({ subscribeStdout }) =>
  subscribeStdout((entry) => {
    terminal.write(entry.text);
  })
);
```

For interactive prompts, register an input handler on the session:

```ts
await session.setInputHandler(async (request) => {
  if (request.kind === "line") {
    return window.prompt(request.prompt) ?? "";
  }
  return { kind: "keyPress" };
});
```

`session.cancelExecution()` cooperatively interrupts a running request. Use `session.dispose()` when tearing down a REPL, editor pane, worker, or notebook kernel.

## Package-Aware Tests

The npm package exports test preparation and execution from `runmat/testing`. Rust/WASM owns manifest test-layout parsing, frozen source identity, semantic discovery, selectors, immutable plan construction, scheduling, retries, lifecycle, result merging, reports, plugins, and coverage. JavaScript hosts supply filesystem bytes and Web Worker lifecycle only.

Use `BrowserTestSnapshotPreparer` with a resolved project revision and a session, then submit the returned snapshot and plan through `BrowserTestCoordinatorClient` or `runTests`. Preparation captures MATLAB sources for semantic discovery and all regular files in the selected source/test trees for worker-local fixtures. The project's `[runtime.language].compat` policy is retained in the frozen revision and used by discovery and worker attempts. Symlinks are excluded; snapshots are deterministic and bounded.

Each strong-isolation attempt runs in an independent Web Worker with its own WASM instance, Core session, frozen project handoff, and in-memory filesystem. The coordinator remains outside the executing worker so it can escalate cancellation from cooperative teardown to `Worker.terminate()`, recover after a trap or timeout, and still produce one canonical terminal result. Browser isolation is reported as `worker`, never as an OS process.

Browser artifacts may be retained in IndexedDB, a project filesystem, or downloaded by the host. Reload reconciliation, package-cache access, and UI presentation belong to the embedding application; they do not reinterpret the shared test protocol.

## Plotting

For simple single-canvas plotting, pass a canvas during initialization:

```ts
const canvas = document.querySelector<HTMLCanvasElement>("#plot")!;

const session = await initRunMat({
  plotCanvas: canvas
});

await session.executeRequest({
  source: { kind: "text", name: "<plot>", text: "x = 0:0.1:10; plot(x, sin(x))" }
});
```

Advanced hosts can use exported helpers such as `createPlotSurface`, `bindSurfaceToFigure`, `presentSurface`, `getPlotSurfaceCameraState`, `renderFigureImage`, `exportFigureScene`, and `importFigureScene` to support multiple canvases, saved camera state, thumbnails, and figure replay.

## Fusion And Diagnostics

Set `emitFusionPlan: true` during initialization, or call `session.setFusionPlanEnabled(true)`, when a UI needs acceleration-plan details. The package also exports `createFusionPlanAdapter` for inspector panes that should subscribe to plan changes only while visible.

`session.gpuStatus()` reports whether GPU acceleration was requested, whether it is active, and which adapter was selected. `session.memoryUsage()` reports the current WebAssembly heap size.

## Lifecycle

Each `RunMatSessionHandle` owns runtime state, workspace values, input handlers, and any session-level resources. Call `dispose()` when the surrounding UI is unmounted.

```ts
try {
  await session.executeRequest({
    source: { kind: "text", name: "<cleanup>", text: "clear" }
  });
} finally {
  session.dispose();
}
```

## Read next

- [Filesystem Abstraction](/docs/runtime/fs)
- [Datasets API](/docs/runtime/fs/datasets)
