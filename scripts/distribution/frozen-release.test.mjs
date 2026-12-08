import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { buildArtifactManifest } from "../runtime/builtin-example-verifier/artifacts.mjs";
import { PLATFORMS, latestJobs, sdkJobOutcome, validatePublishedBrowserProduct, validateFrozenProducts, validateRetirement, validateAcceptance, validateAotRuntimeAcceptance } from "./frozen-release.mjs";

const source = "a".repeat(40);
const options = { source, tag: "v0.7.1" };
const run = () => ({ head_sha: source, head_repository: { full_name: "runmat-org/runmat" },
  head_branch: options.tag, path: ".github/workflows/release.yml", event: "push", status: "completed", conclusion: "cancelled" });
const step = name => ({ name, status: "completed", conclusion: "success" });
const jobs = () => [
  ...["validate-release-state", "Verify qualified CI checkpoint and publication contracts",
    "Verify meshing catalogs and scientific release evidence", "Publish wasm bindings to npm / build-and-publish"]
    .map(name => ({ name, status: "completed", conclusion: "success" })),
  ...PLATFORMS.map((platform, id) => {
    const system = platform.startsWith("windows") ? "Windows" : "Unix";
    return { id, name: `Build ${platform}`, run_attempt: 1, status: "completed", conclusion: "cancelled", steps: [
      step(`Build release CLI with embedded AOT runtime (${system})`),
      ...(platform.startsWith("macos") ? [step("Sign and notarize release artifact (macOS)")] : []),
      step(`Stage and accept distributed product (${system})`), step(`Package as archive (${system})`),
      step("Publish release artifacts"), { name: "Upload rolling native checkpoint", status: "completed", conclusion: "cancelled" },
    ] };
  }),
];

test("merges partial reruns without losing earlier accepted product jobs", () => {
  const original = { name: "Build linux-x86_64", run_attempt: 1, id: 1 };
  const failedPublish = { name: "Publish crates to crates.io", run_attempt: 1, id: 2 };
  const resumedPublish = { ...failedPublish, run_attempt: 2, id: 3 };
  assert.deepEqual(latestJobs([original, failedPublish, resumedPublish]), [original, resumedPublish]);
  assert.throws(() => latestJobs([original, original]));
  assert.throws(() => latestJobs([{ name: "missing attempt" }]));
});

test("selects exact platform and attempt artifacts after accepted products", () => {
  assert.deepEqual(validateFrozenProducts(run(), jobs(), options).map(product => product.artifact),
    PLATFORMS.map(platform => `runmat-v0.7.1-${platform}-1`));
});

test("uses the actual execution attempt for GitHub's carried-forward completed jobs", () => {
  const originals = jobs().map(job => ({ ...job, run_attempt: 1,
    started_at: "2026-11-13T10:37:51Z", completed_at: "2026-11-13T11:44:36Z" }));
  const carried = originals.map(job => ({ ...structuredClone(job), id: (job.id ?? 100) + 200, run_attempt: 2 }));
  assert.deepEqual(latestJobs([...originals, ...carried]).slice(4), originals.slice(4));
  assert.deepEqual(validateFrozenProducts(run(), latestJobs([...originals, ...carried]), options)
    .map(product => product.artifact), PLATFORMS.map(platform => `runmat-v0.7.1-${platform}-1`));
});

test("keeps a genuinely rerun execution and refuses to infer origin from incomplete metadata", () => {
  const original = { ...jobs()[4], started_at: "2026-11-13T10:37:51Z", completed_at: "2026-11-13T11:44:36Z" };
  const rerun = { ...structuredClone(original), id: 200, run_attempt: 2, started_at: "2026-11-13T18:46:00Z" };
  assert.deepEqual(latestJobs([original, rerun]), [rerun]);
  const changedSteps = { ...structuredClone(original), id: 201, run_attempt: 2 };
  changedSteps.steps[0].completed_at = "2026-11-13T18:47:00Z";
  assert.deepEqual(latestJobs([original, changedSteps]), [changedSteps]);
  const missingTimes = { ...structuredClone(original), id: 202, run_attempt: 2 };
  delete missingTimes.started_at;
  assert.deepEqual(latestJobs([original, missingTimes]), [missingTimes]);
  const active = { ...structuredClone(original), id: 203, run_attempt: 2, status: "in_progress" };
  assert.deepEqual(latestJobs([original, active]), [active]);
});
test("permits retirement only after every product is safely uploaded", () => {
  const active = { ...run(), status: "in_progress" };
  assert.throws(() => validateFrozenProducts(active, jobs(), options));
  assert.equal(validateFrozenProducts(active, jobs(), { ...options, completed: false }).length, 4);
});
test("retirement never interrupts a live registry publisher or unrelated job", () => {
  const active = { ...run(), status: "in_progress" };
  assert.equal(validateRetirement(active, jobs(), options).length, 4);
  for (const name of ["Publish crates to crates.io", "Another test job"]) {
    assert.throws(() => validateRetirement(active, [...jobs(), { name, status: "in_progress" }], options));
  }
});
test("rejects source, workflow, repository, tag and event mismatches", () => {
  for (const delta of [{ head_sha: "b".repeat(40) }, { head_repository: { full_name: "other/repo" } },
    { head_branch: "main" }, { path: ".github/workflows/ci.yml" }, { event: "workflow_dispatch" }]) {
    assert.throws(() => validateFrozenProducts({ ...run(), ...delta }, jobs(), options));
  }
});
test("rejects missing, failed and duplicate source gates", () => {
  assert.throws(() => validateFrozenProducts(run(), jobs().slice(1), options));
  const failed = jobs(); failed[0].conclusion = "failure";
  assert.throws(() => validateFrozenProducts(run(), failed, options));
  assert.throws(() => validateFrozenProducts(run(), [...jobs(), jobs()[0]], options));
});
test("rejects missing native jobs, attempts, acceptance, packaging and uploads", () => {
  assert.throws(() => validateFrozenProducts(run(), jobs().slice(0, -1), options));
  for (const conclusion of ["failure", "skipped", "cancelled", null]) {
    for (const name of ["Stage and accept distributed product (Unix)", "Package as archive (Unix)", "Publish release artifacts"]) {
      const input = jobs(); input[4].steps.find(step => step.name === name).conclusion = conclusion;
      assert.throws(() => validateFrozenProducts(run(), input, options));
    }
  }
  const missingAttempt = jobs(); delete missingAttempt[4].run_attempt;
  assert.throws(() => validateFrozenProducts(run(), missingAttempt, options));
});
test("never accepts a failed, cancelled or unfinished compiler", () => {
  for (const delta of [{ conclusion: "failure" }, { conclusion: "cancelled" }, { status: "in_progress", conclusion: null }]) {
    const input = jobs(); Object.assign(input[4].steps[0], delta);
    assert.throws(() => validateFrozenProducts(run(), input, options));
  }
});
test("requires macOS signing and refuses new post-product execution", () => {
  const unsigned = jobs(); unsigned[6].steps.find(step => step.name === "Sign and notarize release artifact (macOS)").conclusion = "skipped";
  assert.throws(() => validateFrozenProducts(run(), unsigned, options));
  const unexpected = jobs(); unexpected[4].steps.push(step("Run another compiler"));
  assert.throws(() => validateFrozenProducts(run(), unexpected, options));
});

function evidence(profile = "embedded-aot") {
  const separate = profile === "distributed-aot";
  const manifest = buildArtifactManifest({ product: "native-cli", artifactProfile: profile, sourceRevision: source,
    layout: { kind: "recursive-tree", root: "product" }, entrypoints: [{ role: "runmat-binary", path: "runmat" },
      ...(separate ? [{ role: "compile-runtime-pack", path: "runmat-aot-runtime.zip" }] : [])],
    files: [{ path: "runmat", size: 0, sha256: `sha256:${"0".repeat(64)}` },
      ...(separate ? [{ path: "runmat-aot-runtime.zip", size: 0, sha256: `sha256:${"1".repeat(64)}` }] : [])] });
  const receipt = { status: "passed", artifactManifestDigest: manifest.artifactManifestDigest, processDiagnostics: [], results: [
    ...[["first-launch", 0], ["scalar-division", 0], ["callback", 0], ["original-error", 1]]
      .map(([name, exitCode]) => ({ name, exitCode, signal: null })),
    { sourceRevision: source, artifactManifestDigest: manifest.artifactManifestDigest,
      probeKind: separate ? "native-distributed-aot-install-compile-and-execute-v1" : "native-embedded-aot-compile-and-execute-v1", result: { kind: "compile-and-execute", status: "passed", failureKind: "none", prepareExitCode: 0, executeExitCode: 0 } },
  ] };
  return { manifest, receipt };
}
test("requires all five manifest-bound native acceptance checks", () => {
  const { manifest, receipt } = evidence();
  validateAcceptance(manifest, receipt, source);
  for (const change of [r => r.results.pop(), r => { r.results[3].exitCode = 0; },
    r => { r.results[4].result.status = "failed"; }, r => { r.artifactManifestDigest = `sha256:${"f".repeat(64)}`; },
    r => { r.results[4].sourceRevision = "b".repeat(40); }, r => { r.processDiagnostics.push("timeout"); }]) {
    const altered = structuredClone(receipt); change(altered);
    assert.throws(() => validateAcceptance(manifest, altered, source));
  }
});

test("separate-runtime release gates require asset staging and the matching product probe", () => {
  const separate = jobs();
  for (const job of separate.filter(job => job.name.startsWith("Build "))) {
    job.steps[0].name = job.steps[0].name.replace("with embedded AOT runtime", "and separate AOT runtime");
    job.steps.splice(1, 0, step("Stage versioned AOT runtime assets"));
  }
  validateFrozenProducts(run(), separate, options);
  separate[4].steps[1].conclusion = "failure";
  assert.throws(() => validateFrozenProducts(run(), separate, options));
  const { manifest, receipt } = evidence("distributed-aot");
  validateAcceptance(manifest, receipt, source);
  receipt.results[4].probeKind = "native-embedded-aot-compile-and-execute-v1";
  assert.throws(() => validateAcceptance(manifest, receipt, source));
});

test("separate-runtime acceptance requires the exact pair and every cache/compile outcome", () => {
  // Receipt-validator fixture; it does not claim native product execution.
  const { manifest } = evidence("distributed-aot");
  const input = role => {
    const path = manifest.entrypoints.find(entry => entry.role === role).path;
    const file = manifest.files.find(file => file.path === path);
    return { sha256: file.sha256, bytes: file.size };
  };
  const results = ["ordinary-script-without-pack", "offline-cache-miss", "unattended-missing-pack",
    "concurrent-install-1", "concurrent-install-2", "cached-offline-compile", "standalone-execution",
    "corrupt-pack-refused-with-valid-cache"].map(name => ({ name, signal: null, stdout: "5\n",
      exitCode: ["offline-cache-miss", "unattended-missing-pack", "corrupt-pack-refused-with-valid-cache"].includes(name) ? 1 : 0 }));
  const receipt = { schema: "runmat.aot-pack.acceptance.v1", status: "passed", failure: null,
    inputs: { binary: input("runmat-binary"), pack: input("compile-runtime-pack") }, results };
  validateAotRuntimeAcceptance(manifest, receipt);
  for (const mutate of [r => r.results.pop(), r => { r.inputs.pack.sha256 = "wrong"; },
    r => { r.results[0].exitCode = 1; }, r => { r.results[7].exitCode = 0; },
    r => { r.results[6].stdout = "wrong"; }]) {
    const changed = structuredClone(receipt); mutate(changed);
    assert.throws(() => validateAotRuntimeAcceptance(manifest, changed));
  }
  const elf = name => ({ name, signal: null, exitCode: 0, stdout: "\nDynamic section at offset 0x10 contains 30 entries:\n libc.so.6\n" });
  const linux = structuredClone(receipt);
  linux.results.push(elf("cli-elf-imports"), elf("standalone-elf-imports"));
  validateAotRuntimeAcceptance(manifest, linux, "linux-x86_64");
  assert.throws(() => validateAotRuntimeAcceptance(manifest, receipt, "linux-x86_64"));
  assert.throws(() => validateAotRuntimeAcceptance(manifest, linux, "macos-aarch64"));
  const hdf5 = structuredClone(linux);
  hdf5.results.at(-1).stdout += " libhdf5_serial.so.103\n";
  assert.throws(() => validateAotRuntimeAcceptance(manifest, hdf5, "linux-x86_64"), /standalone-elf-imports/);
});

const SDK = "Publish wasm bindings to npm / build-and-publish";
const sdkJob = (publish = "failure", after = [["Promote production release to latest", "skipped"]]) => ({
  name: SDK, run_attempt: 2, status: "completed", conclusion: publish === "success" ? "success" : "failure", steps: [
    step("Build publishable bindings once"), step("Accept exact browser product in Chrome workers"),
    step("Retain browser product identity"), step("Pack the already-built package without lifecycle rebuilds"),
    { name: "Publish bindings package to npm", status: "completed", conclusion: publish },
    ...after.map(([name, conclusion]) => ({ name, status: "completed", conclusion })),
    step("Record warm lane source times"), step("Post Checkout"), step("Complete job"),
  ] });
const withSdk = job => [...jobs().filter(entry => entry.name !== SDK), job];

test("accepts an SDK job that qualified the package and stopped only because npm already holds the version", () => {
  assert.deepEqual(sdkJobOutcome(withSdk(sdkJob())), { status: "already-published", attempt: 2 });
  assert.equal(validateFrozenProducts(run(), withSdk(sdkJob()), options).length, PLATFORMS.length);
  assert.deepEqual(sdkJobOutcome(jobs()), { status: "published" });
});

test("rejects SDK jobs that failed before qualifying the package or moved the latest tag", () => {
  const early = sdkJob();
  early.steps[1] = { ...early.steps[1], conclusion: "failure" };
  assert.throws(() => sdkJobOutcome(withSdk(early)), /Accept exact browser product/);
  assert.throws(() => sdkJobOutcome(withSdk(sdkJob("failure", [["Promote production release to latest", "success"]]))), /Promote/);
  assert.throws(() => sdkJobOutcome(withSdk(sdkJob("failure", [["Upload anything else", "success"]]))), /unexpected step/);
  assert.throws(() => sdkJobOutcome(withSdk({ ...sdkJob(), conclusion: "cancelled" })));
  const noPublish = sdkJob();
  noPublish.steps = noPublish.steps.filter(entry => entry.name !== "Publish bindings package to npm");
  assert.throws(() => sdkJobOutcome(withSdk(noPublish)), /missing Publish bindings package/);
});

test("proves the registry package holds the exact accepted browser product", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "frozen-sdk-"));
  fs.mkdirSync(path.join(root, "dist"));
  fs.writeFileSync(path.join(root, "dist/runtime.wasm"), "wasm-bytes");
  fs.writeFileSync(path.join(root, "dist/runtime.js"), "js-bytes");
  const file = name => { const bytes = fs.readFileSync(path.join(root, name));
    return { path: name, size: bytes.length, sha256: `sha256:${createHash("sha256").update(bytes).digest("hex")}` }; };
  const manifest = buildArtifactManifest({ product: "browser-wasm", artifactProfile: "web", sourceRevision: source,
    layout: { kind: "exact-files" }, files: [file("dist/runtime.wasm"), file("dist/runtime.js")],
    entrypoints: [{ role: "wasm-binary", path: "dist/runtime.wasm" }, { role: "wasm-js", path: "dist/runtime.js" }] });
  assert.equal(validatePublishedBrowserProduct(manifest, source, root).length, 2);
  fs.writeFileSync(path.join(root, "dist/runtime.wasm"), "other-bytes");
  assert.throws(() => validatePublishedBrowserProduct(manifest, source, root), /differ/);
  assert.throws(() => validatePublishedBrowserProduct(manifest, "b".repeat(40), root));
});

test("accepts per-runner build step names and GCP runner closing steps", () => {
  const renamed = jobs().map(job => !job.steps ? job : { ...job, steps: job.steps.flatMap(entry => {
    if (!entry.name.startsWith("Build release CLI ")) return [entry];
    const runner = job.name.endsWith("linux-x86_64") ? "Linux, Enterprise Linux 9 container"
      : job.name.includes("macos") ? "macOS" : "Windows";
    return [{ ...entry, name: `Build release CLI and separate AOT runtime (${runner})` }, step("Stage versioned AOT runtime assets"),
      { name: "Build release CLI and separate AOT runtime (Unix)", status: "completed", conclusion: "skipped" }];
  }).concat([step("Record warm lane source times"), step("Complete runner")]) });
  assert.equal(validateFrozenProducts(run(), renamed, options).length, PLATFORMS.length);
  const twoBuilds = renamed.map(job => !job.steps ? job : { ...job, steps: job.steps.map(entry =>
    entry.conclusion === "skipped" ? { ...entry, conclusion: "success" } : entry) });
  assert.throws(() => validateFrozenProducts(run(), twoBuilds, options), /exactly one executed release CLI build/);
});
