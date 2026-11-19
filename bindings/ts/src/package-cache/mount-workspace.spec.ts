import { expect, it } from "vitest";
import { createInMemoryFsProvider } from "../fs/memory.js";
import type { WorkspaceCaptureRequest, WorkspacePublicationRequest } from "../generated/fea-workspace-contracts.js";
import { BrowserPackageMountFilesystem } from "./mount.js";

const capture: WorkspaceCaptureRequest = { root: "/", excluded_subtrees: [], max_files: 100, max_bytes: 10000 };
const encoder = new TextEncoder();

it("delegates coherent workspace publication and exact receipts through package composition", async () => {
  const workspace = createInMemoryFsProvider();
  await workspace.writeFile("/study.fea", encoder.encode("original"));
  const mounted = new BrowserPackageMountFilesystem(workspace);
  const before = await mounted.captureWorkspace(capture);
  const request: WorkspacePublicationRequest = {
    id: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    root: "/", excluded_subtrees: [], expected_revision: before.revision,
    edits: [{ type: "write", path: "study.fea", bytes: encoder.encode("revised") }, { type: "write", path: "verify.m", bytes: encoder.encode("pure function") }],
  };
  const result = await mounted.publishWorkspace(request);
  expect(result.type).toBe("published");
  expect(await mounted.lookupWorkspacePublication(request)).toEqual(result);
  expect(await mounted.publishWorkspace(request)).toEqual(result);
  expect(new TextDecoder().decode(await workspace.readFile("/study.fea"))).toBe("revised");
  expect(new TextDecoder().decode(await workspace.readFile("/verify.m"))).toBe("pure function");
});

it("rejects the whole batch before mutation when any edit targets an immutable package", async () => {
  const workspace = createInMemoryFsProvider();
  await workspace.writeFile("/study.fea", encoder.encode("original"));
  const mounted = new BrowserPackageMountFilesystem(workspace);
  const digest = `sha256:${"a".repeat(64)}`;
  const root = mounted.registerVolatile({ source: { tree_digest: digest }, tree: { digest, entries: [] } });
  const request: WorkspacePublicationRequest = {
    id: [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    root: "/", excluded_subtrees: [], expected_revision: (await mounted.captureWorkspace(capture)).revision,
    edits: [{ type: "write", path: "study.fea", bytes: encoder.encode("must not save") }, { type: "rename", from: "study.fea", to: `${root.slice(1)}/study.fea` }],
  };
  await expect(mounted.publishWorkspace(request)).rejects.toThrow(/read-only/);
  await expect(mounted.lookupWorkspacePublication(request)).rejects.toThrow(/read-only/);
  await expect(mounted.captureWorkspace({ ...capture, root })).rejects.toThrow(/read-only/);
  expect(new TextDecoder().decode(await workspace.readFile("/study.fea"))).toBe("original");
  mounted.clear();
});

it("does not emulate atomic workspace operations when the host lacks them", async () => {
  const workspace = createInMemoryFsProvider();
  workspace.captureWorkspace = undefined;
  const mounted = new BrowserPackageMountFilesystem(workspace);
  expect(mounted.lookupPinnedInput).toBeUndefined();
  await expect(mounted.captureWorkspace(capture)).rejects.toThrow(/capture is unavailable/);
});

it("keeps pinned inventory and bytes on the original package filesystem", async () => {
  const workspace = createInMemoryFsProvider();
  const snapshotId = "snap_0123456789abcdef0123456789abcdef";
  const entry = { path: "/main.m", content: { kind: "file" as const, versionId: "old", size: 3 } };
  workspace.lookupPinnedInput = id => ({ snapshotId: id, entry });
  workspace.readPinnedInputDirectoryPage = id => ({ snapshotId: id, next: null, entries: [entry] });
  workspace.readVersion = (path, version, size, snapshot) => {
    expect([path, version, size, snapshot]).toEqual([entry.path, "old", 3, snapshotId]);
    return Uint8Array.of(1, 2, 3);
  };
  const mounted = new BrowserPackageMountFilesystem(workspace);
  const changed = () => { throw new Error("replacement provider was used"); };
  workspace.lookupPinnedInput = changed;
  workspace.readPinnedInputDirectoryPage = changed;
  workspace.readVersion = changed;
  if (!mounted.lookupPinnedInput || !mounted.readPinnedInputDirectoryPage) throw new Error("missing pinned input authority");
  expect(await mounted.lookupPinnedInput(snapshotId, entry.path)).toEqual({ snapshotId, entry });
  expect(await mounted.readPinnedInputDirectoryPage(snapshotId, "/", null)).toEqual({ snapshotId, next: null, entries: [entry] });
  expect(await mounted.readVersion(entry.path, "old", 3, snapshotId)).toEqual(Uint8Array.of(1, 2, 3));
});
