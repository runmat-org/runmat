import assert from "node:assert/strict";
import test from "node:test";
import { indexPath, publishableCrates, publishWithBackoff, retryDelay, verifyPublished } from "./publish-crates.mjs";

const now = Date.parse("2026-11-13T06:00:00Z");
const refusal = (kind = "new crates", date = "Fri, 13 Nov 2026 06:10:00 GMT") =>
  `error: You have published too many ${kind} in a short period of time. Please try again after ${date} or email help@crates.io to have your limit increased.`;

test("uses the registry retry time for each independent quota", () => {
  assert.equal(retryDelay(refusal(), now), 602_000);
  assert.equal(retryDelay(refusal("updates to existing crates"), now), 602_000);
});
test("a past retry time still backs off", () => {
  assert.equal(retryDelay(refusal(), now + 1_000_000), 2_000);
});
test("does not retry authentication, packaging, dependencies or generic HTTP errors", () => {
  for (const output of ["HTTP 401: invalid token", "package too large", "no matching package named runmat-design-tools",
    "HTTP 429", "network timeout", refusal("new crates", "invalid GMT"), refusal("new crates", "Fri, 13 Nov 2037 06:10:00 GMT")]) {
    assert.equal(retryDelay(output, now), null);
  }
});
test("resumes the publisher after an explicit quota refusal", async () => {
  const waits = [];
  let runs = 0;
  await publishWithBackoff({ run: async () => ++runs === 1 ? { code: 101, output: refusal() } : { code: 0, output: "" },
    wait: async delay => waits.push(delay), now: () => now, log: () => {} });
  assert.equal(runs, 2);
  assert.deepEqual(waits, [602_000]);
});
test("stops immediately on an unrelated failure", async () => {
  await assert.rejects(publishWithBackoff({ run: async () => ({ code: 101, output: "invalid token" }),
    wait: async () => assert.fail("must not wait") }), /publication stopped/);
});
test("bounds retries even if the registry keeps refusing", async () => {
  let runs = 0;
  await assert.rejects(publishWithBackoff({ run: async () => { runs++; return { code: 101, output: refusal() }; },
    wait: async () => {}, now: () => now, log: () => {}, maxAttempts: 2 }), /publication stopped/);
  assert.equal(runs, 2);
});
// 0.7.5 release log: cargo-workspaces logged the refused upload as published and exited 0.
const swallowed = (date = "Fri, 13 Nov 2026 06:10:00 GMT") => [
  "\u001b[1m\u001b[31merror\u001b[0m\u001b[1m:\u001b[0m failed to publish to registry at https://crates.io",
  "",
  "Caused by:",
  "  the remote server responded with an error (status 429 Too Many Requests): You have published too many new " +
    `crates in a short period of time. Please try again after ${date} and see https://crates.io/docs/rate-limits for more details.`,
  "info published runmat-fea-admission-native v0.7.5",
  "info success ok",
].join("\n");
test("a quota refusal inside a zero-exit run waits for the latest retry time and resumes", async () => {
  const waits = [];
  let runs = 0, verified = 0;
  const output = swallowed() + "\n" + swallowed("Fri, 13 Nov 2026 06:20:00 GMT");
  await publishWithBackoff({ run: async () => ++runs === 1 ? { code: 0, output } : { code: 0, output: "info success ok" },
    verify: async () => { verified++; }, wait: async delay => waits.push(delay), now: () => now, log: () => {} });
  assert.equal(runs, 2);
  assert.deepEqual(waits, [1_202_000]);
  assert.equal(verified, 1);
});
test("a refused upload without a retry time fails a zero-exit run", async () => {
  await assert.rejects(publishWithBackoff({
    run: async () => ({ code: 0, output: "error: failed to publish to registry at https://crates.io\n\nCaused by:\n  HTTP 500" }),
    verify: async () => assert.fail("must not verify"), wait: async () => assert.fail("must not wait") }), /publication stopped/);
});
test("success requires every crate version in the registry index", async () => {
  const crates = [{ name: "runmat-time", version: "0.7.5" }, { name: "runmat-fea-admission-native", version: "0.7.5" }];
  let checks = 0;
  await verifyPublished({ crates, wait: async () => {}, log: () => {},
    versions: async name => new Set(name === "runmat-time" || ++checks > 1 ? ["0.7.5"] : ["0.7.4"]) });
  assert.equal(checks, 2);
  await assert.rejects(verifyPublished({ crates, attempts: 2, wait: async () => {}, log: () => {},
    versions: async name => new Set(name === "runmat-time" ? ["0.7.5"] : []) }), /runmat-fea-admission-native 0\.7\.5/);
});
test("verification is part of a successful publication", async () => {
  await assert.rejects(publishWithBackoff({ run: async () => ({ code: 0, output: "info success ok" }),
    verify: async () => { throw new Error("Not on crates.io after publication: x 1"); } }), /Not on crates.io/);
});
test("lists publishable workspace members and their index paths", () => {
  const metadata = { workspace_members: ["a", "b", "c"], packages: [
    { id: "a", name: "runmat-time", version: "0.7.5", publish: null },
    { id: "b", name: "runmat-private-tool", version: "0.7.5", publish: [] },
    { id: "c", name: "Abc", version: "1.0.0", publish: ["crates-io"] },
    { id: "d", name: "serde", version: "1.0.0", publish: null }] };
  assert.deepEqual(publishableCrates(metadata), [{ name: "runmat-time", version: "0.7.5" }, { name: "Abc", version: "1.0.0" }]);
  assert.deepEqual(["a", "ab", "Abc", "runmat-time"].map(indexPath), ["1/a", "2/ab", "3/a/abc", "ru/nm/runmat-time"]);
});
