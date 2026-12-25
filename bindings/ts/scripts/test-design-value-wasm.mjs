import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { computeDesignValue, createInMemoryFsProvider, initRunMat } from "../dist/index.js";

// A design value in the built browser package. The project, the answers and the messages are the
// ones of runmat-design-tools/tests/m_values_walls.rs, which runs them on disk and in a window.
const wasmModule = await readFile(new URL("../dist/pkg-web/runmat_wasm_web_bg.wasm", import.meta.url));
const filesystem = createInMemoryFsProvider();
const write = (path, text) => filesystem.writeFile(path, new TextEncoder().encode(text));
await write("/runmat.toml", "");
for (const folder of ["/data", "/parts"]) await filesystem.createDirAll(folder);
await write("/data/lift.csv", "3,4\n");
await initRunMat({ applicationSettings: "isolatedMemory", enableGpu: false, enableJit: false, telemetryConsent: false, fsProvider: filesystem, wasmModule });

const answer = async (path, name, body, ...values) => {
  const text = `function v = ${name}(x)\n${body}\nend\n`;
  await write(path, text);
  return computeDesignValue({ root: "/", sources: [[path, text]], function: name, arguments: values }, wasmModule);
};
const value = async (...call) => {
  const { values, error } = await answer(...call);
  return values ?? error;
};

// A path starts at the project's root, also for a function in a subfolder.
const total = "v = sum(readmatrix('data/lift.csv'));\nif v > 8\nerror('too wide');\nend";
assert.deepEqual(await value("/parts/total.m", "total", total), [7]);
await write("/data/lift.csv", "5,4\n");
assert.equal(await value("/parts/total.m", "total", total), "/parts/total.m:4: too wide");
await write("/data/lift.csv", "3,4\n");

// The answer names the files it came from, also one that isn't there yet.
const lift = await answer("/value.m", "value", "v = numel(fileread('data/lift.csv'));");
assert.deepEqual(lift.values, [4]);
assert.ok(lift.reads.includes("/data/lift.csv"), String(lift.reads));
const drag = await answer("/value.m", "value", "v = numel(fileread('data/drag.csv'));");
assert.ok(drag.error.includes("drag.csv"), drag.error);
assert.ok(drag.reads.includes("/data/drag.csv"), String(drag.reads));

assert.deepEqual(await value("/twice.m", "twice", "v = 2 * x;", 0.1 + 0.2), [2 * (0.1 + 0.2)]);
assert.deepEqual(await value("/value.m", "value", "h = freqz([1 1], 1, 8); v = abs(h(1));"), [2]);
assert.deepEqual(await value("/value.m", "value", "f = fopen('data/lift.csv'); l = fgetl(f); fclose(f); v = numel(l);"), [3]);

// Each file is a source of its own: `scale` differs in every file, and an error names its file.
const files = [
  ["/total.m", "function v = total()\nv = left() + right() + scale();\nend\nfunction s = scale()\ns = 1;\nend\n"],
  ["/left.m", "function v = left()\nv = scale();\nend\nfunction s = scale()\ns = 20;\nend\n"],
  ["/right.m", "function v = right()\nv = scale();\nend\nfunction s = scale()\ns = 300;\nend\n"],
];
const run = (sources) => computeDesignValue({ root: "/", sources, function: "total", arguments: [] }, wasmModule);
assert.deepEqual((await run(files)).values, [321]);
const wrong = ["/right.m", "function v = right()\nv = 1;\nerror('too wide');\nend\n"];
assert.equal((await run([files[0], files[1], wrong])).error, "/right.m:3: too wide");

for (const [body, says] of [
  ["v = 1;\nwritematrix(1, 'out.csv');", "/value.m:3: 'writematrix' can change files"],
  ["v = 1;\nfopen('out.txt', 'w');", "/value.m:3: 'fopen' can change files"],
  ["v = 1;\nwebread('http://127.0.0.1:9/');", "/value.m:3: 'webread' uses the network"],
  ["v = 1;\nfea.results('run');", "/value.m:3: 'fea.results' reads saved simulation results"],
]) {
  const error = await value("/value.m", "value", body);
  assert.ok(String(error).startsWith(says), `${body} -> ${error}`);
}
console.log("Design values in the browser package: passed");
process.exit(0);
