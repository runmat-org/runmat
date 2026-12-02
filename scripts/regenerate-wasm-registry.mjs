#!/usr/bin/env node
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const defaultRegistryPath = join(
  repoRoot,
  "crates",
  "runmat-runtime",
  "src",
  "builtins",
  "generated_wasm_registry.rs",
);
const { registryPath, features } = parseArgs(process.argv.slice(2));
const tmpDir = mkdtempSync(join(dirname(registryPath), ".runmat-wasm-registry-"));
const tmpRegistry = join(tmpDir, "generated_wasm_registry.rs");

class GenerationFailure extends Error {
  constructor(status) {
    super(`wasm registry generation failed with status ${status}`);
    this.status = status;
  }
}

function parseArgs(args) {
  const usage = "usage: regenerate-wasm-registry.mjs [--output PATH] [--feature NAME]...";
  let output;
  const features = new Set(["plot-web"]);
  for (let i = 0; i < args.length; i += 2) {
    const [flag, value] = [args[i], args[i + 1]];
    if (!value || value.startsWith("--")) throw new Error(usage);
    if (flag === "--output" && output === undefined) {
      output = resolve(value);
    } else if (flag === "--feature" && /^[a-zA-Z0-9_+][a-zA-Z0-9_+.-]*$/.test(value)) {
      features.add(value);
    } else {
      throw new Error(usage);
    }
  }
  return { registryPath: output ?? defaultRegistryPath, features: [...features].sort().join(",") };
}

try {
  console.log(`==> generating wasm builtin registry for runmat-runtime (${features})`);
  const result = spawnSync(
    "cargo",
    [
      "check",
      "--locked",
      "-p",
      "runmat-runtime",
      "--target",
      "wasm32-unknown-unknown",
      "--no-default-features",
      "--features",
      features,
    ],
    {
      cwd: repoRoot,
      env: {
        ...process.env,
        // The registry is written as a side effect of proc-macro expansion. A
        // compiler wrapper such as sccache replays cached rustc output without
        // expanding, or expands the same item twice, so both break the output.
        RUSTC_WRAPPER: "",
        CARGO_BUILD_RUSTC_WRAPPER: "",
        RUSTC_WORKSPACE_WRAPPER: "",
        CARGO_INCREMENTAL: "0",
        RUNMAT_GENERATE_WASM_REGISTRY: "1",
        RUNMAT_WASM_REGISTRY_OUT: tmpRegistry,
      },
      stdio: ["ignore", "ignore", "inherit"],
    },
  );
  if (result.status !== 0) {
    throw new GenerationFailure(result.status ?? 1);
  }

  let contents = readFileSync(tmpRegistry, "utf8");
  const entryCount = (contents.match(/__runmat_wasm_register_/g) ?? []).length;
  const builtinCount = (contents.match(/__runmat_wasm_register_builtin_/g) ?? []).length;
  const manifestRows = contents.split("\n").map((line) => line.trim())
    .filter((line) => line.startsWith("// @runmat-wasm-registration-v2\t"));
  const uniqueManifestRows = new Set(manifestRows);
  const requiredKinds = ["builtin", "constant", "gpu_spec", "fusion_spec"];
  const observedKinds = new Set(manifestRows.map((row) => row.split("\t")[1]));
  if (entryCount <= 0 || builtinCount <= 0 || manifestRows.length !== entryCount
    || uniqueManifestRows.size !== manifestRows.length
    || [...observedKinds].some((kind) => !requiredKinds.includes(kind))) {
    console.error(
      `generated wasm registry is empty, incomplete, or lacks exact typed manifest coverage (${entryCount} entries, ${builtinCount} builtins, ${manifestRows.length} manifest rows)`,
    );
    throw new GenerationFailure(1);
  }

  const canonicalRows = [...manifestRows].sort();
  const manifestEntries = canonicalRows.map((row) => {
    const fields = row.split("\t");
    if (fields.length !== 6) {
      throw new Error("generated WASM registration row has invalid field cardinality");
    }
    if (!((fields[3] === "none" && fields[4] === "") || fields[3] === "some")) {
      throw new Error("generated WASM registration row has invalid variant presence");
    }
    return {
      kind: fields[1],
      declaration: fields[2],
      variant: fields[3] === "none" ? null : fields[4],
      builtin_path: fields[5],
    };
  });
  const manifestDigest = createHash("sha256").update(JSON.stringify(manifestEntries)).digest("hex");
  const kindCounts = Object.fromEntries(requiredKinds.map((kind) => [
    kind,
    manifestRows.filter((row) => row.split("\t")[1] === kind).length,
  ]));

  contents = contents
    .replace(
      "pub const REGISTRY_COMPLETE: bool = false;",
      "pub const REGISTRY_COMPLETE: bool = true;",
    )
    .replace(
      "pub const REGISTRY_ENTRY_COUNT: usize = 0;",
      `pub const REGISTRY_ENTRY_COUNT: usize = ${entryCount};`,
    )
    .replace(
      'pub const REGISTRY_MANIFEST_DIGEST: &str = "0000000000000000000000000000000000000000000000000000000000000000";',
      `pub const REGISTRY_MANIFEST_DIGEST: &str = "${manifestDigest}";`,
    );
  for (const [kind, metadata] of [
    ["builtin", "REGISTRY_BUILTIN_COUNT"],
    ["constant", "REGISTRY_CONSTANT_COUNT"],
    ["gpu_spec", "REGISTRY_GPU_SPEC_COUNT"],
    ["fusion_spec", "REGISTRY_FUSION_SPEC_COUNT"],
  ]) {
    contents = contents.replace(
      `pub const ${metadata}: usize = 0;`,
      `pub const ${metadata}: usize = ${kindCounts[kind]};`,
    );
  }
  if (!contents.includes("pub const REGISTRY_COMPLETE: bool = true;")) {
    console.error("failed to mark generated wasm registry complete");
    throw new GenerationFailure(1);
  }
  if (!contents.includes(`pub const REGISTRY_ENTRY_COUNT: usize = ${entryCount};`)) {
    console.error("failed to stamp generated wasm registry entry count");
    throw new GenerationFailure(1);
  }
  if (!contents.includes(`pub const REGISTRY_MANIFEST_DIGEST: &str = "${manifestDigest}";`)) {
    console.error("failed to stamp generated wasm registry manifest digest");
    throw new GenerationFailure(1);
  }
  for (const [kind, metadata] of [
    ["builtin", "REGISTRY_BUILTIN_COUNT"],
    ["constant", "REGISTRY_CONSTANT_COUNT"],
    ["gpu_spec", "REGISTRY_GPU_SPEC_COUNT"],
    ["fusion_spec", "REGISTRY_FUSION_SPEC_COUNT"],
  ]) {
    if (!contents.includes(`pub const ${metadata}: usize = ${kindCounts[kind]};`)) {
      console.error(`failed to stamp generated wasm registry ${kind} count`);
      throw new GenerationFailure(1);
    }
  }

  const unchanged = existsSync(registryPath) && readFileSync(registryPath, "utf8") === contents;
  if (!unchanged) {
    writeFileSync(tmpRegistry, contents);
    renameSync(tmpRegistry, registryPath);
  }
  console.log(
    `==> ${unchanged ? "unchanged" : "wrote"} ${registryPath} (${entryCount} registry entries, ${builtinCount} builtins)`,
  );
} catch (error) {
  if (error instanceof GenerationFailure) {
    process.exitCode = error.status;
  } else {
    throw error;
  }
} finally {
  rmSync(tmpDir, { recursive: true, force: true });
}
