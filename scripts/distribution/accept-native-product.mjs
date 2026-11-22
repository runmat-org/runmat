#!/usr/bin/env node
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { resolveArtifactPath, validateArtifactManifest } from "../runtime/builtin-example-verifier/artifacts.mjs";
import { runNativeAotProbe } from "../runtime/builtin-example-verifier/product-probe.mjs";
import { nativeFirstLaunch } from "./native-first-launch.mjs";
import { configureLinuxHdf5LinkerEnvironment } from "./linux-hdf5-linker-env.mjs";

const arguments_ = process.argv.slice(2);
const bundledLinuxHdf5 = arguments_[0] === "--bundled-linux-hdf5";
if (bundledLinuxHdf5) arguments_.shift();
assert.equal(arguments_.length, 2, "Expected [--bundled-linux-hdf5] artifact manifest and receipt paths");
assert(!bundledLinuxHdf5 || process.platform === "linux", "Bundled HDF5 acceptance runs on Linux");
const [manifestPath, output] = arguments_.map(value => resolve(value));
const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
validateArtifactManifest(manifest, { verifyFiles: true, manifestPath });
assert.equal(manifest.product, "native-cli");
const binary = resolveArtifactPath(manifest, manifestPath, "runmat-binary");
const directory = mkdtempSync(join(tmpdir(), "runmat-native-acceptance-"));
const results = [];
const processDiagnostics = [];
let status = "failed";
try {
  const configuration = join(directory, "runmat.toml");
  writeFileSync(configuration, '[runtime.telemetry]\nenabled = false\n[runtime.logging.otel]\nenabled = false\n[runtime.accelerate]\nenabled = false\nprovider = "inprocess"\n[runtime.plotting]\nmode = "headless"\n');
  const cliConfiguration = join(directory, "cli-config");
  mkdirSync(cliConfiguration);
  writeFileSync(join(cliConfiguration, "remote.json"), JSON.stringify({
    server_url: "http://127.0.0.1:0", credential_store: "file",
  }), { mode: 0o600 });
  const userSettings = join(directory, "user-settings.json");
  writeFileSync(userSettings, "{}\n");
  const clean = Object.fromEntries(Object.entries(process.env).filter(([key]) =>
    !key.startsWith("RUNMAT_") && !key.startsWith("OTEL_") && !key.startsWith("WGPU_")
      && key !== "RUST_LOG"));
  const environment = { ...clean, RUNMAT_CONFIG: configuration,
    RUNMAT_CLI_CONFIG_DIR: cliConfiguration, RUNMAT_USER_SETTINGS: userSettings,
    RUNMAT_SERVER_URL: "http://127.0.0.1:0", RUNMAT_TELEMETRY_ENABLED: "false",
    RUNMAT_OTEL_ENABLED: "false", RUNMAT_PACKAGE_CACHE_DIR: join(directory, "packages"),
    RUNMAT_EXECUTION_STATE_DIR: join(directory, "execution"), NO_GUI: "1", NO_COLOR: "1" };
  configureLinuxHdf5LinkerEnvironment(environment, bundledLinuxHdf5);
  const launch = nativeFirstLaunch(binary, { cwd: directory, environment });
  results.push(launch);
  assert(!launch.error && !launch.signal, JSON.stringify(launch));
  assert.equal(launch.exitCode, 0, JSON.stringify(launch));
  assert.match(launch.stdout, /^runmat \d+\.\d+\.\d+\S*\s*$/m);
  const cases = [
    ["scalar-division", 'x=[1 2 4]; assert(isequal(x/2,[0.5 1 2])); disp("accepted");', 0],
    ["callback", 'f=@(x) x.*x; assert(isequal(arrayfun(f,[1 2 3]),[1 4 9])); disp("accepted");', 0],
    ["original-error", "error('RunMat:Acceptance:Expected','original error');", 1],
  ];
  for (const [name, source, failure] of cases) {
    const file = join(directory, `${name}.m`);
    writeFileSync(file, source);
    const started = performance.now();
    const execution = spawnSync(binary, [file], { cwd: directory, env: environment,
      encoding: "utf8", timeout: 45000, maxBuffer: 1024 * 1024 });
    results.push({ name, elapsedMs: performance.now() - started, timeoutMs: 45000,
      exitCode: execution.status, signal: execution.signal,
      error: execution.error?.message, stdout: execution.stdout, stderr: execution.stderr });
    assert(!execution.error && !execution.signal, JSON.stringify(results.at(-1)));
    if (failure) {
      assert.notEqual(execution.status, 0, JSON.stringify(results.at(-1)));
      assert.match(execution.stdout + execution.stderr, /original error/);
    } else {
      assert.equal(execution.status, 0, JSON.stringify(results.at(-1)));
      assert.match(execution.stdout, /accepted/);
    }
  }
  const probe = runNativeAotProbe({ artifactManifest: manifest,
    artifactManifestPath: manifestPath, sourceRevision: manifest.sourceRevision,
    environment, onProcessFailure: diagnostic => processDiagnostics.push(diagnostic) });
  results.push(probe);
  assert.equal(probe.result.status, "passed", JSON.stringify(probe));
  validateArtifactManifest(manifest, { verifyFiles: true, manifestPath });
  status = "passed";
  console.log("Cold launch, three staged CLI cases and native-image compile/execute passed.");
} finally {
  writeFileSync(output, JSON.stringify({ status, artifactManifestDigest: manifest.artifactManifestDigest, results, processDiagnostics }, null, 2) + "\n");
  rmSync(directory, { recursive: true, force: true });
}
