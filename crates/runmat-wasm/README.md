# runmat-wasm

`runmat-wasm` compiles the RunMat runtime to WebAssembly with `wasm-bindgen`. It exports the JavaScript-facing API that the [`runmat` npm package](https://www.npmjs.com/package/runmat) wraps: starting a session, running source and saved programs, workspace and figure access, plotting on a canvas, file-system providers, packages, project entrypoints, source checks, parallel and cluster programs, and `.fea` study meshing and execution. With the default `gpu` feature, array code runs on WebGPU where the browser supports it and on the CPU otherwise. The crate builds only for `wasm32` targets.

This crate is the build input for the npm package and the RunMat browser app; most users want the [`runmat` npm package](https://www.npmjs.com/package/runmat) instead. Its exported functions are an internal contract with that package and are not stable for direct use. Through the npm package, a host runs code like this:

```ts
import { initRunMat } from "runmat";

const session = await initRunMat();
const result = await session.executeRequest({
  source: { kind: "text", name: "<repl>", text: "A = magic(3); disp(A)" },
});
console.log(result.stdout);
```

## Part of RunMat

The same WebAssembly runtime runs the [RunMat sandbox](https://runmat.com/sandbox) and the browser versions of CompileCAD and RunPhysics.

- Product: https://runmat.com
- Docs: https://runmat.com/docs/runtime/wasm
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
