#!/usr/bin/env node
import { execFileSync, spawn } from "node:child_process";
import { setTimeout as sleep } from "node:timers/promises";
import { pathToFileURL } from "node:url";

// cargo-workspaces preserves dependency order and skips versions already in the
// registry. It logs a refused upload as "info published" and still exits 0, so
// the output decides: a registry quota refusal with an explicit retry time
// resumes the publisher after that time, and any other refused upload stops it.
// Success is reported only after every workspace crate's version is in the index.
const QUOTA = /You have published too many (?:new crates|updates to existing crates) in a short period of time/i;
const REFUSED = /error(?:\u001b\[[0-9;]*m)*:(?:\u001b\[[0-9;]*m)*\s*failed to publish/i;

export function retryDelay(output, now = Date.now()) {
  if (!QUOTA.test(output)) return null;
  // Retry after the latest time the registry named; a run can be refused more than once.
  const times = [...output.matchAll(/Please try again after ([^\r\n]+? GMT)/gi)].map(match => Date.parse(match[1]));
  if (!times.length || !times.every(Number.isFinite)) return null;
  const delay = Math.max(2_000, Math.max(...times) - now + 2_000);
  return delay <= 24 * 60 * 60 * 1_000 ? delay : null;
}

export async function publishWithBackoff({ run, verify = async () => {}, wait = sleep, now = Date.now, log = console.log,
  maxAttempts = 200 }) {
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const result = await run();
    const delay = retryDelay(result.output, now());
    if (result.code === 0 && delay === null && !REFUSED.test(result.output)) {
      await verify();
      return;
    }
    if (delay === null || attempt === maxAttempts) {
      throw new Error(`Crate publication stopped (exit ${result.code}); inspect the preceding Cargo error.`);
    }
    log(`Registry quota reached; resuming after ${Math.ceil(delay / 1_000)} seconds. Published versions will be skipped.`);
    await wait(delay);
  }
}

// Sparse index path for a crate name: https://doc.rust-lang.org/cargo/reference/registry-index.html
export function indexPath(name) {
  const lower = name.toLowerCase();
  if (lower.length <= 2) return `${lower.length}/${lower}`;
  if (lower.length === 3) return `3/${lower[0]}/${lower}`;
  return `${lower.slice(0, 2)}/${lower.slice(2, 4)}/${lower}`;
}

async function indexedVersions(name) {
  const response = await fetch(`https://index.crates.io/${indexPath(name)}`,
    { headers: { "User-Agent": "runmat-release-publisher" }, cache: "no-store" });
  if (response.status === 404) return new Set();
  if (!response.ok) throw new Error(`crates.io index returned HTTP ${response.status} for ${name}`);
  return new Set((await response.text()).split("\n").filter(Boolean).map(line => JSON.parse(line).vers));
}

// Confirm each crate's version is in the registry index. The index can lag an
// upload by a few seconds, so missing versions are checked again before failing.
export async function verifyPublished({ crates, versions = indexedVersions, wait = sleep, log = console.log,
  attempts = 10, interval = 30_000 }) {
  let missing = crates;
  for (let attempt = 1; ; attempt++) {
    const found = await Promise.all(missing.map(async crate => (await versions(crate.name)).has(crate.version)));
    missing = missing.filter((_crate, index) => !found[index]);
    if (!missing.length) {
      log(`Verified ${crates.length} crate versions on crates.io.`);
      return;
    }
    if (attempt === attempts) {
      throw new Error(`Not on crates.io after publication: ${missing.map(c => `${c.name} ${c.version}`).join(", ")}`);
    }
    await wait(interval);
  }
}

export function publishableCrates(metadata) {
  const members = new Set(metadata.workspace_members);
  return metadata.packages
    .filter(pkg => members.has(pkg.id) && (pkg.publish === null || pkg.publish.includes("crates-io")))
    .map(pkg => ({ name: pkg.name, version: pkg.version }));
}

function publishWorkspace() {
  return new Promise((resolve, reject) => {
    // Cargo reads CARGO_REGISTRY_TOKEN directly. Never put a token in argv.
    const child = spawn("cargo", ["workspaces", "publish", "--all", "--yes", "--allow-dirty",
      "--skip-published", "--publish-as-is", "--publish-interval", "30", "--no-verify"],
    { stdio: ["ignore", "pipe", "pipe"] });
    let output = "";
    for (const [stream, destination] of [[child.stdout, process.stdout], [child.stderr, process.stderr]]) {
      stream.on("data", chunk => {
        destination.write(chunk);
        output = (output + chunk.toString()).slice(-16 * 1024 * 1024);
      });
    }
    child.on("error", reject);
    child.on("close", (code, signal) => resolve({ code: code ?? signal ?? "unknown", output }));
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (!process.env.CARGO_REGISTRY_TOKEN) throw new Error("CARGO_REGISTRY_TOKEN is required for release publication.");
  const metadata = JSON.parse(execFileSync("cargo", ["metadata", "--no-deps", "--format-version", "1"],
    { encoding: "utf8", maxBuffer: 256 * 1024 * 1024 }));
  const crates = publishableCrates(metadata);
  await publishWithBackoff({ run: publishWorkspace, verify: () => verifyPublished({ crates }) });
}
