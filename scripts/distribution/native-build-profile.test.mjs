import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { appendFileSync, chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../../", import.meta.url));
const host = "x86_64-unknown-linux-gnu";
const hasPowerShell = spawnSync("pwsh", ["-NoProfile", "-Command", "exit 0"]).status === 0;

for (const shell of ["bash", "pwsh"]) {
  const cases = [["release", []], ["dev", ["--profile", "dev"]], ["qualified", ["--profile=qualified"]]];
  if (shell === "bash") {
    cases.push(["release", [], "bundled"], ["release", [], "bundled", "-lhdf5_serial"]);
  }
  for (const [profile, args, hdf5Mode = "system", extraNativeLink = ""] of cases) {
    const suffix = extraNativeLink ? "rejects a shared HDF5 link token" : `keeps ${profile} and ${hdf5Mode} HDF5 selection`;
    test(`${shell} native build ${suffix}`, {
      skip: shell === "bash" ? process.platform === "win32" : !hasPowerShell,
    }, () => {
      const dir = mkdtempSync(path.join(tmpdir(), "runmat-native-profile-"));
      try {
        const bin = path.join(dir, "bin"), log = path.join(dir, "commands.jsonl");
        mkdirSync(bin);
        mkdirSync(path.join(dir, "tmp"));
        const cargo = `#!/usr/bin/env node
const fs = require('node:fs'), path = require('node:path');
const args = process.argv.slice(2);
fs.appendFileSync(process.env.PROFILE_TEST_LOG, JSON.stringify(args) + '\\n');
if (args[0] !== 'build' && (process.env.RUNMAT_AOT_RUNTIME_ARCHIVE || process.env.RUNMAT_AOT_RUNTIME_MANIFEST)) {
  throw new Error('archive and host-packer phases must not inherit a previous embedded runtime');
}
if (process.env.PROFILE_TEST_HDF5_MODE === 'bundled') {
  const deployment = args[0] !== 'run';
  if (args.includes('release-hdf5/static,release-hdf5/zlib') !== deployment) {
    throw new Error('the deployment phases alone must enable bundled HDF5');
  }
  if (Boolean(process.env.HDF5_DIR) === deployment) {
    throw new Error('the deployment phases alone must ignore HDF5_DIR');
  }
}
const option = name => args[args.indexOf(name) + 1];
if (args[0] === 'rustc') {
  const profile = option('--profile'), target = args.includes('--target') ? option('--target') : '${host}';
  const out = path.join(process.env.CARGO_TARGET_DIR, target, profile === 'dev' ? 'debug' : profile);
  fs.mkdirSync(out, {recursive:true});
  fs.writeFileSync(path.join(out, 'librunmat_aot_runtime.a'), 'archive');
  console.log('note: native-static-libs: -lc ' + process.env.PROFILE_TEST_NATIVE_LINK);
} else if (args[0] === 'run') {
  for (const name of ['--payload-out', '--manifest-out', '--notices-out', '--pack-out', '--pack-manifest-out']) fs.writeFileSync(option(name), 'fixture');
} else if (args[0] === 'build') {
  if (process.env.RUNMAT_AOT_RUNTIME_ARCHIVE) throw new Error('the CLI must not embed an archive');
  if (fs.readFileSync(process.env.RUNMAT_AOT_RUNTIME_MANIFEST, 'utf8') !== 'fixture') throw new Error('the CLI must pin the pack manifest');
}
`;
        for (const [name, source] of [["cargo", cargo], ["rustc", `#!/usr/bin/env node
console.log(process.argv.includes('-vV') ? 'rustc test\\nhost: ${host}' : 'librunmat_aot_runtime.a');
`]]) {
          const file = path.join(bin, name);
          writeFileSync(file, source);
          chmodSync(file, 0o755);
          if (process.platform === "win32") {
            appendFileSync(`${file}.cmd`, `@"${process.execPath}" "${file}" %*\r\n`);
          }
        }
        const env = { ...process.env, PATH: `${bin}${path.delimiter}${process.env.PATH}`,
          RUSTC: path.join(bin, process.platform === "win32" ? "rustc.cmd" : "rustc"),
          CARGO_TARGET_DIR: path.join(dir, "target"), RUNMAT_BUILD_TARGET: host,
          RUNMAT_BUILD_PROFILE: "release", PROFILE_TEST_LOG: log, TMPDIR: path.join(dir, "tmp"),
          RUNMAT_LINUX_HDF5_MODE: hdf5Mode, PROFILE_TEST_HDF5_MODE: hdf5Mode,
          HDF5_DIR: path.join(dir, "system-hdf5"), PROFILE_TEST_NATIVE_LINK: extraNativeLink,
          RUNMAT_AOT_RUNTIME_ARCHIVE: path.join(dir, "previous.payload"),
          RUNMAT_AOT_RUNTIME_MANIFEST: path.join(dir, "previous.json") };
        // Node passes only one case-insensitive PATH entry to Windows children.
        if (process.platform === "win32") {
          for (const key of Object.keys(env)) if (key !== "PATH" && key.toUpperCase() === "PATH") delete env[key];
        }
        const script = path.join(root, `scripts/build-runmat-with-aot-runtime.${shell === "bash" ? "sh" : "ps1"}`);
        const command = shell === "bash" ? [script, ...args, "--locked", "--offline"]
          : ["-NoProfile", "-File", script, ...args, "--locked", "--offline"];
        const result = spawnSync(shell, command, { cwd: dir, env, encoding: "utf8" });
        if (extraNativeLink) {
          assert.equal(result.status, 1, `${result.stdout}\n${result.stderr}`);
          assert.match(result.stderr, /unexpectedly requires an external HDF5 linker input/);
          assert.deepEqual(readFileSync(log, "utf8").trim().split("\n").map(JSON.parse).map(call => call[0]), ["rustc"]);
          return;
        }
        assert.equal(result.status, 0, `${result.stdout}\n${result.stderr}`);
        const calls = readFileSync(log, "utf8").trim().split("\n").map(JSON.parse);
        assert.deepEqual(calls.map(call => call[0]), ["rustc", "run", "build"]);
        for (const call of calls) {
          assert.equal(call[call.indexOf("--profile") + 1], profile);
          assert(call.includes("--locked"));
          assert(call.includes("--offline"));
          assert.equal(call[call.indexOf("--target") + 1], host);
        }
        assert.equal(calls[1][calls[1].indexOf("--bin") + 1], "runmat-aot-pack");
        for (const [index, call] of calls.entries()) {
          assert.equal(call.includes("release-hdf5/static,release-hdf5/zlib"), hdf5Mode === "bundled" && index !== 1);
        }
        const output = path.join(env.CARGO_TARGET_DIR, host, profile === "dev" ? "debug" : profile);
        for (const name of ["runmat-aot-runtime.zip", "runmat-aot-runtime.json"]) {
          assert.equal(readFileSync(path.join(output, name), "utf8"), "fixture");
        }
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });
  }
}
