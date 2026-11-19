import { expect, it, vi } from "vitest";
import { createInMemoryFsProvider } from "../fs/memory.js";
import type { RunMatWorkspaceTransfer } from "../fs/provider-types.js";
import type { WorkspaceCaptureRequest, WorkspacePublicationRequest, WorkspaceManifestOutcome } from "../generated/fea-workspace-contracts.js";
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
  expect(mounted.workspaceTransfer).toBeUndefined();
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
  const signal = new AbortController().signal;
  const request = { selection: { root: "/", excluded_subtrees: ["internal", "__runmat/packages"] }, cursor: null };
  expect(() => adapted.manifest({ ...request, selection: { ...request.selection, excluded_subtrees: [] } }, signal))
    .toThrow(/must exclude the package mount/);
  expect(() => adapted.manifest({ ...request, selection: { root: "/__runmat/packages/a", excluded_subtrees: [] } }, signal))
    .toThrow(/read-only/);
  expect(manifest).not.toHaveBeenCalled();
  const nextManifest = vi.fn(wrongMethod);
  workspace.workspaceTransfer = { ...transfer, manifest: nextManifest };
  await adapted.manifest(request, signal);
  expect(manifest).toHaveBeenCalledWith(request, signal);
  expect(nextManifest).not.toHaveBeenCalled();
  expect(mounted.workspaceTransfer).toBeUndefined();
});
