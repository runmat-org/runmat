import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { BASELINE, CI_RUN, PUSH_ONLY_JOBS, validateDelta, validateRun, requiredJobs, revertWindowsBuildRunner, revertEl9SlotMount } from "./release-ci-checkpoint.mjs";

const ci = readFileSync(new URL("../../.github/workflows/ci.yml", import.meta.url), "utf8");
const matrix = readFileSync(new URL("../../.github/ci-test-matrix.json", import.meta.url), "utf8");
const names = requiredJobs(ci, 21, matrix);
const run = () => ({ id: CI_RUN, head_sha: BASELINE, head_repository: { full_name: "runmat-org/runmat" },
  head_branch: "main", event: "workflow_dispatch", path: ".github/workflows/ci.yml", status: "completed", conclusion: "success" });
const jobs = () => names.map(name => ({ name, status: "completed", conclusion: "success" }));
const changed = path => ({ path, beforeMode: "100644", afterMode: "100644" });

test("requires the complete successful cross-platform checkpoint", () => {
  assert.equal(names.length, 25);
  validateRun(run(), jobs(), names);
  for (const change of [{ status: "in_progress" }, { conclusion: "failure" }, { head_sha: "a".repeat(40) },
    { head_branch: "dev" }, { event: "pull_request" }, { event: "schedule" }, { head_repository: { full_name: "other/runmat" } },
    { path: ".github/workflows/other.yml" }, { id: CI_RUN + 1 }]) {
    assert.throws(() => validateRun({ ...run(), ...change }, jobs(), names));
  }
});
test("admits only the two push-only jobs as skipped", () => {
  const skipped = name => ({ name, status: "completed", conclusion: "skipped" });
  validateRun(run(), [...jobs(), skipped("Cross build ${{ matrix.platform.release_for }}"), skipped("runtime-artifacts-ready")], names);
  assert.throws(() => validateRun(run(), [...jobs(), skipped("other-job")], names));
  assert.throws(() => validateRun(run(), [...jobs(), { ...skipped("runtime-artifacts-ready"), conclusion: "failure" }], names));
});
test("accepts the push run on main with its cross builds and readiness marker", () => {
  const push = () => ({ ...run(), event: "push" });
  const pushJobs = () => [...jobs(), ...PUSH_ONLY_JOBS.map(name => ({ name, status: "completed", conclusion: "success" }))];
  assert.equal(PUSH_ONLY_JOBS.length, 5);
  validateRun(push(), pushJobs(), names);
  // Same commit, repository, workflow and branch rules as a dispatched run.
  for (const change of [{ head_branch: "dev" }, { head_branch: "release/0.7.8" }, { head_sha: "a".repeat(40) },
    { head_repository: { full_name: "other/runmat" } }, { path: ".github/workflows/other.yml" }, { id: CI_RUN + 1 },
    { status: "in_progress" }, { conclusion: "cancelled" }]) {
    assert.throws(() => validateRun({ ...push(), ...change }, pushJobs(), names));
  }
  // A pull request from a branch named main (for example a fork's) is not a main push.
  assert.throws(() => validateRun({ ...push(), event: "pull_request" }, pushJobs(), names));
  assert.throws(() => validateRun({ ...push(), event: "pull_request", head_repository: { full_name: "fork/runmat" } }, pushJobs(), names));
  // A push run must pass every push-only job; it may not skip them as a dispatched run does.
  assert.throws(() => validateRun(push(), jobs(), names));
  for (const name of PUSH_ONLY_JOBS) {
    for (const conclusion of ["skipped", "failure", "cancelled"]) {
      assert.throws(() => validateRun(push(), pushJobs().map(job => job.name === name ? { ...job, conclusion } : job), names));
    }
    assert.throws(() => validateRun(push(), pushJobs().filter(job => job.name !== name), names));
  }
  const skipped = { name: "Cross build ${{ matrix.platform.release_for }}", status: "completed", conclusion: "skipped" };
  assert.throws(() => validateRun(push(), [...pushJobs(), skipped], names));
  // A push run without the macOS suites (a push before ci.yml selected them on main) is incomplete.
  assert.throws(() => validateRun(push(), pushJobs().filter(job => !job.name.startsWith("macos-")), names));
  // A dispatched run that ran the push-only jobs has an unexpected inventory.
  assert.throws(() => validateRun(run(), pushJobs(), names));
});
test("admits the named failures in a push run as in a dispatched run", () => {
  const push = { ...run(), event: "push", conclusion: "failure" };
  const pushJobs = [...jobs(), ...PUSH_ONLY_JOBS.map(name => ({ name, status: "completed", conclusion: "success" }))];
  const failed = name => pushJobs.map(job => job.name === name ? { ...job, conclusion: "failure" } : job);
  validateRun(push, failed("windows-tests-tooling-distributed"), names);
  assert.throws(() => validateRun(push, failed("linux-tests-language"), names));
  assert.throws(() => validateRun(push, failed("Cross build linux-x86_64"), names));
});
test("rejects missing, duplicate, skipped and failed jobs", () => {
  assert.throws(() => validateRun(run(), jobs().slice(1), names));
  assert.throws(() => validateRun(run(), [...jobs().slice(1), jobs()[1]], names));
  for (const conclusion of ["failure", "skipped", "cancelled", null]) {
    const input = jobs(); input[0].conclusion = conclusion;
    assert.throws(() => validateRun(run(), input, names));
  }
});
test("accepts only the exact publish=false removal from required manifests", () => {
  const file = "crates/runmat-design-tools/Cargo.toml";
  const original = '[package]\nname = "runmat-design-tools"\npublish = false\n';
  validateDelta([changed(file)], () => original, () => original.replace("publish = false\n", ""));
  for (const after of [original + 'version = "0.7.2"\n', original.replace("false", "true")]) {
    assert.throws(() => validateDelta([changed(file)], () => original, () => after));
  }
});
test("accepts only a wasm registry fingerprint refresh", () => {
  const file = "crates/runmat-runtime/src/builtins/generated_wasm_registry.rs";
  const line = hex => `pub const REGISTRY_SOURCE_FINGERPRINT: &str = "sha256:${hex.repeat(64)}";\n`;
  const original = "// generated\n" + line("a") + "pub const ENTRIES: &[&str] = &[\"sin\"];\n";
  validateDelta([changed(file)], () => original, () => original.replace(line("a"), line("b")));
  for (const after of [original.replace("sin", "cos"), original.replace(line("a"), "")]) {
    assert.throws(() => validateDelta([changed(file)], () => original, () => after));
  }
});
test("rejects runtime, lockfile, compiler, fixture and unknown changes", () => {
  for (const path of ["Cargo.lock", "Cargo.toml", "rust-toolchain.toml", "crates/runmat-runtime/src/lib.rs",
    "scripts/build-runmat-with-aot-runtime.sh", "verification/meshing/input.json", "docs/CHANGELOG.md"]) {
    assert.throws(() => validateDelta([changed(path)], () => "", () => ""));
  }
  assert.throws(() => validateDelta([{ ...changed("scripts/publish-crates.mjs"), afterMode: "120000" }], () => "", () => ""));
  assert.throws(() => validateDelta([{ ...changed("scripts/publish-crates.mjs"), afterMode: null }], () => "", () => ""));
  validateDelta([{ ...changed("scripts/verify-release-version.mjs"), beforeMode: "100755", afterMode: "100755" }], () => "", () => "");
  assert.throws(() => validateDelta([{ ...changed("scripts/verify-release-version.mjs"), beforeMode: "100755" }], () => "", () => ""));
});
test("ordinary CI can only add the two publication test files", () => {
  const file = ".github/workflows/ci.yml", base = "node --test\n          old.test.mjs\n";
  const after = base + "          scripts/publish-crates.test.mjs\n          scripts/distribution/release-ci-checkpoint.test.mjs\n";
  validateDelta([changed(file)], () => base, () => after);
  assert.throws(() => validateDelta([changed(file)], () => base, () => after.replace("old.test.mjs", "different.test.mjs")));
});
test("release publication changes preserve the complete native build job", () => {
  const file = ".github/workflows/release.yml";
  const base = "  build-release:\n    command: original\n  create-release:\n    name: Release\n";
  validateDelta([changed(file)], () => base, () => base + "  publish-crates:\n    runs-on: ubuntu-latest\n");
  assert.throws(() => validateDelta([changed(file)], () => base, () => base.replace("command: original", "command: changed")));
});
test("admits only the named macOS job as failed", () => {
  const failed = name => jobs().map(job => job.name === name ? { ...job, conclusion: "failure" } : job);
  validateRun({ ...run(), conclusion: "failure" }, failed("macos-tests-tooling-distributed"), names);
  assert.throws(() => validateRun({ ...run(), conclusion: "failure" }, failed("linux-tests-language"), names));
  const both = failed("macos-tests-tooling-distributed").map(job => job.name === "linux-tests-language" ? { ...job, conclusion: "failure" } : job);
  assert.throws(() => validateRun({ ...run(), conclusion: "failure" }, both, names));
  assert.throws(() => validateRun({ ...run(), conclusion: "cancelled" }, failed("macos-tests-tooling-distributed"), names));
});
test("admits only the exact Windows build-runner change in the native build", () => {
  const file = ".github/workflows/release.yml";
  const build = readFileSync(new URL("../../.github/workflows/release.yml", import.meta.url), "utf8");
  const original = revertWindowsBuildRunner(build);
  assert.notEqual(original, build);
  validateDelta([changed(file)], () => original, () => build);
  assert.throws(() => validateDelta([changed(file)], () => original, () => build.replace("NUMBER_OF_PROCESSORS", "4")));
  assert.throws(() => validateDelta([changed(file)], () => original,
    () => build.replace("os: runmat-gcp-windows-build", "os: runmat-gcp-windows-other")));
});
test("admits only the exact empty-array guard and GCP Rust PATH step", () => {
  const file = ".github/workflows/release.yml";
  const build = readFileSync(new URL("../../.github/workflows/release.yml", import.meta.url), "utf8");
  const original = revertWindowsBuildRunner(build);
  assert(!original.includes("Put the runner's Rust toolchain on PATH"));
  assert(!original.includes('${hdf5_args[@]+'));
  assert.throws(() => validateDelta([changed(file)], () => original, () => build.replace('"${CARGO_HOME}/bin"', '"/tmp/bin"')));
  assert.throws(() => validateDelta([changed(file)], () => original,
    () => build.replace('${hdf5_args[@]+"${hdf5_args[@]}"}', '--extra ${hdf5_args[@]+"${hdf5_args[@]}"}')));
});
test("admits only the exact GCP slot mount in the Linux release build script", () => {
  const file = "scripts/distribution/build-linux-release-el9.sh";
  const script = readFileSync(new URL("../../scripts/distribution/build-linux-release-el9.sh", import.meta.url), "utf8");
  const original = revertEl9SlotMount(script);
  assert.notEqual(original, script);
  const mode = { path: file, beforeMode: "100755", afterMode: "100755" };
  validateDelta([mode], () => original, () => script);
  assert.throws(() => validateDelta([mode], () => original, () => script.replace("--init", "--init --privileged")));
});
