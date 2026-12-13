import { expect, it, vi } from "vitest";
import { createInMemoryFsProvider } from "../fs/memory.js";
import type { RunMatWorkspaceTransfer } from "../fs/provider-types.js";
import type { WorkspaceBudget, WorkspaceCaptureRequest, WorkspacePublicationRequest, WorkspaceManifestOutcome } from "../generated/fea-workspace-contracts.js";
import { BrowserPackageMountFilesystem, mapBrowserPackageWorkspaceScope } from "./mount.js";

const capture: WorkspaceCaptureRequest = { root: "/", excluded_subtrees: [], max_files: 100, max_bytes: 10000 };
const encoder = new TextEncoder();
const budget: WorkspaceBudget = { max_bytes: 1 << 20, max_entries: 1000 };

it("delegates coherent workspace publication and exact receipts through package composition", async () => {
  const workspace = createInMemoryFsProvider();
  await workspace.writeFile("/study.fea", encoder.encode("original"));
  const mounted = new BrowserPackageMountFilesystem(workspace);
  expect(mounted.localWorkspaceTransactions).toBe(true);
  workspace.captureWorkspace = vi.fn(() => { throw new Error("replacement must not acquire local transaction authority"); });
  const before = await mounted.captureWorkspace(capture);
  const request: WorkspacePublicationRequest = {
    id: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    root: "/", excluded_subtrees: [], expected_revision: before.revision,
    edits: [{ type: "write", path: "study.fea", bytes: encoder.encode("revised") }, { type: "write", path: "verify.m", bytes: encoder.encode("pure function") }],
  };
  const result = await mounted.publishWorkspace(request, budget);
  expect(result.type).toBe("published");
  expect(await mounted.lookupWorkspacePublication(request)).toEqual(result);
  expect(await mounted.publishWorkspace(request, budget)).toEqual(result);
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
  await expect(mounted.publishWorkspace(request, budget)).rejects.toThrow(/read-only/);
  await expect(mounted.lookupWorkspacePublication(request)).rejects.toThrow(/read-only/);
  await expect(mounted.captureWorkspace({ ...capture, root })).rejects.toThrow(/read-only/);
  expect(new TextDecoder().decode(await workspace.readFile("/study.fea"))).toBe("original");
  mounted.clear();
});

it("does not emulate atomic workspace operations when the host lacks them", async () => {
  const workspace = createInMemoryFsProvider();
  workspace.captureWorkspace = undefined;
  const mounted = new BrowserPackageMountFilesystem(workspace);
  expect(mounted.workspaceTransfer).toBeUndefined();
  expect(mounted.localWorkspaceTransactions).toBeUndefined();
  expect(mounted.lookupPinnedInput).toBeUndefined();
  await expect(mounted.captureWorkspace(capture)).rejects.toThrow(/capture is unavailable/);

  const wrongMethod = () => { throw new Error("unexpected workspace operation"); };
  const manifest = vi.fn(function (this: RunMatWorkspaceTransfer, ..._args: Parameters<RunMatWorkspaceTransfer["manifest"]>): WorkspaceManifestOutcome {
    expect(this).toBe(transfer);
    return { type: "missing_root", revision: [
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ] };
  });
  const transfer: RunMatWorkspaceTransfer = {
    reservedWorkspaceRoots: ["/internal"],
    draftAuthority: { retired: new AbortController().signal, resolve: wrongMethod },
    manifest,
    openDownload: wrongMethod, openUpload: wrongMethod,
    startPublication: wrongMethod, appendPublication: wrongMethod,
    finishPublication: wrongMethod, lookupPublication: wrongMethod,
  };
  workspace.workspaceTransfer = transfer;
  const selected = new BrowserPackageMountFilesystem(workspace);
  const adapted = selected.workspaceTransfer;
  if (!adapted) throw new Error("missing workspace transfer");
  expect(adapted.reservedWorkspaceRoots).toEqual(["/internal", "/__runmat/packages"]);
  expect(adapted.workspaceSeals).toBeUndefined();
  const signal = new AbortController().signal;
  const request = { selection: { root: "/", excluded_subtrees: ["internal", "__runmat/packages"] }, cursor: null };
  expect(() => adapted.manifest({ ...request, selection: { ...request.selection, excluded_subtrees: [] } }, signal))
    .toThrow(/must exclude the package mount/);
  expect(() => adapted.manifest({ ...request, selection: { root: "/__runmat/packages/a", excluded_subtrees: [] } }, signal))
    .toThrow(/read-only/);
  expect(manifest).not.toHaveBeenCalled();
  const nextManifest = vi.fn(wrongMethod);
  workspace.workspaceTransfer = { ...transfer, manifest: nextManifest,
    draftAuthority: { retired: new AbortController().signal, resolve: wrongMethod } };
  await adapted.manifest(request, signal);
  expect(manifest).toHaveBeenCalledWith(request, signal);
  expect(nextManifest).not.toHaveBeenCalled();
  expect(adapted.draftAuthority).toBe(transfer.draftAuthority);
  const retired = new AbortController().signal;
  const retain = vi.fn();
  const confirm = vi.fn().mockReturnValue(true);
  workspace.workspaceTransfer = { ...transfer, workspaceSeals: {
    retired, resolveAuthority: wrongMethod, retain, confirm,
  } };
  const seals = new BrowserPackageMountFilesystem(workspace).workspaceTransfer?.workspaceSeals;
  if (!seals) throw new Error("missing selected seal authority");
  expect(seals.retired).toBe(retired);
  const bytes = Array(32).fill(1);
  const id = Array(16).fill(2);
  const logical = { root: "/", excluded_subtrees: [] };
  expect(mapBrowserPackageWorkspaceScope(logical))
    .toEqual({ root: "/", excluded_subtrees: ["__runmat/packages"] });
  const parent = { root: "/__runmat", excluded_subtrees: ["metadata"] };
  expect(mapBrowserPackageWorkspaceScope(parent))
    .toEqual({ root: "/__runmat", excluded_subtrees: ["metadata", "packages"] });
  for (const unchanged of [
    { root: "/", excluded_subtrees: ["__runmat"] },
    { root: "/__runmat/packages-backup", excluded_subtrees: [] },
  ]) expect(mapBrowserPackageWorkspaceScope(unchanged)).toEqual(unchanged);
  expect(() => mapBrowserPackageWorkspaceScope({ root: "/__runmat/packages/lib", excluded_subtrees: [] }))
    .toThrow(/read-only/);
  const key = {
    authority: bytes, logical,
    start: { id, selection: request.selection, expected_revision: bytes },
    finish: { id, edit_count: 1, fingerprint: bytes },
  };
  expect(() => seals.retain({ ...key, start: { ...key.start, selection: logical } }, signal))
    .toThrow(/must exclude the package mount/);
  expect(retain).not.toHaveBeenCalled();
  await seals.retain(key, signal);
  expect(await seals.confirm(key, signal)).toBe(true);
  expect(retain.mock.calls).toEqual([[key, signal]]);
  expect(confirm.mock.calls).toEqual([[key, signal]]);
  expect(mounted.workspaceTransfer).toBeUndefined();
});

it("keeps pinned inventory and bytes on the original package filesystem", async () => {
  const workspace = createInMemoryFsProvider();
  expect(new BrowserPackageMountFilesystem(workspace).readVersionRange).toBeUndefined();
  const snapshotId = "snap_0123456789abcdef0123456789abcdef";
  const entry = { path: "/main.m", content: { kind: "file" as const, versionId: "old", size: 3 } };
  workspace.lookupPinnedInput = id => ({ snapshotId: id, entry });
  workspace.readPinnedInputDirectoryPage = id => ({ snapshotId: id, next: null, entries: [entry] });
  workspace.readVersion = (path, version, size, snapshot) => {
    expect([path, version, size, snapshot]).toEqual([entry.path, "old", 3, snapshotId]);
    return Uint8Array.of(1, 2, 3);
  };
  workspace.readVersionRange = function (path, version, size, snapshot, offset, length) {
    expect(this).toBe(workspace);
    expect([path, version, size, snapshot, offset, length])
      .toEqual([entry.path, "old", 3, snapshotId, 1, 2]);
    return Uint8Array.of(2, 3);
  };
  const mounted = new BrowserPackageMountFilesystem(workspace);
  const changed = () => { throw new Error("replacement provider was used"); };
  workspace.lookupPinnedInput = changed;
  workspace.readPinnedInputDirectoryPage = changed;
  workspace.readVersion = changed;
  workspace.readVersionRange = changed;
  const readMountedRange = mounted.readVersionRange;
  if (!mounted.lookupPinnedInput || !mounted.readPinnedInputDirectoryPage || !readMountedRange) {
    throw new Error("missing pinned input authority");
  }
  expect(await mounted.lookupPinnedInput(snapshotId, entry.path)).toEqual({ snapshotId, entry });
  expect(await mounted.readPinnedInputDirectoryPage(snapshotId, "/", null)).toEqual({ snapshotId, next: null, entries: [entry] });
  expect(await mounted.readVersion(entry.path, "old", 3, snapshotId)).toEqual(Uint8Array.of(1, 2, 3));
  expect(await readMountedRange(entry.path, "old", 3, snapshotId, 1, 2)).toEqual(Uint8Array.of(2, 3));
  expect(() => readMountedRange("/other/../__runmat/packages/a/main.m", "old", 3, snapshotId, 1, 2))
    .toThrow(/read-only/);
});

it("names the host workspace, so checked sources survive a project resolved again", () => {
  const workspace = createInMemoryFsProvider();
  const first = new BrowserPackageMountFilesystem(workspace);
  const second = new BrowserPackageMountFilesystem(workspace);
  expect(first.workspaceIdentity).toBe(workspace);
  expect(second.workspaceIdentity).toBe(first.workspaceIdentity);
  const named = Object.assign(createInMemoryFsProvider(), { workspaceIdentity: {} });
  expect(new BrowserPackageMountFilesystem(named).workspaceIdentity).toBe(named.workspaceIdentity);
  expect(new BrowserPackageMountFilesystem(createInMemoryFsProvider()).workspaceIdentity).not.toBe(workspace);
});
