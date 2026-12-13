import type { RunMatPackageCacheProvider } from "./provider-types.js";
import { normalizePath } from "../fs/path.js";
import type { WorkspaceBudget, WorkspaceCaptureRequest, WorkspacePublicationRequest, WorkspaceTransferScope } from "../generated/fea-workspace-contracts.js";
import { excludes, streamedWorkspaceSchemas } from "../fs/workspace-streamed-contracts.js";
import type {
  RunMatFilesystemDirEntry,
  RunMatFilesystemMetadata,
  RunMatFilesystemProvider,
  RunMatWorkspaceTransfer
} from "../fs/provider-types.js";

export const PACKAGE_MOUNT_ROOT = "/__runmat/packages";

export interface BrowserTreeEntry {
  path: string;
  kind: "file" | "directory" | "symlink";
  digest?: string;
  byte_len: number | bigint;
  executable: boolean;
  link_target?: string;
}

export interface BrowserTreeManifest {
  digest: string;
  entries: BrowserTreeEntry[];
}

export interface BrowserMountEntry {
  path: string;
  kind: BrowserTreeEntry["kind"];
  byteLength: number;
  executable: boolean;
  linkTarget?: string;
}

/**
 * Read-only projection over a Rust-validated tree manifest and cache provider.
 * This class never mutates cache state and treats evicted payloads as recoverable misses.
 */
export class ImmutableBrowserPackageMount {
  private readonly entries: Map<string, BrowserTreeEntry>;

  constructor(
    public readonly manifest: BrowserTreeManifest,
    private readonly cache: RunMatPackageCacheProvider
  ) {
    this.entries = new Map(manifest.entries.map((entry) => [entry.path, entry]));
  }

  stat(path: string): BrowserMountEntry | null {
    const entry = this.entries.get(normalizeLookup(path));
    if (!entry) {
      return null;
    }
    return {
      path: entry.path,
      kind: entry.kind,
      byteLength: Number(entry.byte_len),
      executable: entry.executable,
      linkTarget: entry.link_target
    };
  }

  statFollowing(path: string): BrowserMountEntry | null {
    const normalized = normalizeLookup(path);
    if (!this.entries.has(normalized)) {
      return null;
    }
    const entry = this.resolveEntry(normalized, new Set());
    return {
      path: entry.path,
      kind: entry.kind,
      byteLength: Number(entry.byte_len),
      executable: entry.executable,
      linkTarget: entry.link_target
    };
  }

  readDir(path = ""): BrowserMountEntry[] {
    const normalized = normalizeLookup(path);
    const prefix = normalized ? `${normalized}/` : "";
    const children = new Map<string, BrowserMountEntry>();
    for (const entry of this.entries.values()) {
      if (!entry.path.startsWith(prefix)) {
        continue;
      }
      const remainder = entry.path.slice(prefix.length);
      if (!remainder || remainder.includes("/")) {
        continue;
      }
      children.set(remainder, {
        path: entry.path,
        kind: entry.kind,
        byteLength: Number(entry.byte_len),
        executable: entry.executable,
        linkTarget: entry.link_target
      });
    }
    return Array.from(children.values()).sort((left, right) =>
      left.path.localeCompare(right.path)
    );
  }

  async readFile(path: string): Promise<Uint8Array> {
    const entry = this.resolveFile(normalizeLookup(path), new Set());
    if (!entry.digest) {
      throw new Error(`Package mount entry '${entry.path}' has no content digest`);
    }
    const bytes = await this.cache.readObjectBytes(entry.digest);
    if (!bytes) {
      const error = new Error(`Package cache payload ${entry.digest} was evicted`) as Error & {
        code?: string;
        digest?: string;
      };
      error.code = "PackageCacheMiss";
      error.digest = entry.digest;
      throw error;
    }
    if (BigInt(bytes.byteLength) !== BigInt(entry.byte_len)) {
      throw new Error(`Package cache payload ${entry.digest} has the wrong byte length`);
    }
    await verifyDigest(entry.digest, bytes);
    return bytes;
  }

  private resolveFile(path: string, visited: Set<string>): BrowserTreeEntry {
    const entry = this.resolveEntry(path, visited);
    if (entry.kind !== "file") {
      throw new Error(`Package mount entry '${path}' is not a file`);
    }
    return entry;
  }

  private resolveEntry(path: string, visited: Set<string>): BrowserTreeEntry {
    if (visited.has(path)) {
      throw new Error(`Package mount contains a symlink cycle at '${path}'`);
    }
    visited.add(path);
    const entry = this.entries.get(path);
    if (!entry) {
      throw new Error(`Package mount entry '${path}' does not exist`);
    }
    if (entry.kind === "symlink") {
      if (!entry.link_target) {
        throw new Error(`Package mount symlink '${path}' has no target`);
      }
      return this.resolveEntry(entry.link_target, visited);
    }
    return entry;
  }
}

/**
 * Filesystem composition adapter that projects immutable package trees beneath a
 * reserved virtual namespace and delegates every workspace path to the host provider.
 */
export class BrowserPackageMountFilesystem implements RunMatFilesystemProvider {
  private readonly mounts = new Map<
    string,
    { mount: ImmutableBrowserPackageMount; dispose?: () => void }
  >();

  /** Packages are resolved separately from captured project files. Reserve the
   * whole namespace, and retain the original provider generation. */
  readonly workspaceTransfer?: RunMatWorkspaceTransfer;
  readonly localWorkspaceTransactions?: true;
  /** Package mounts add read-only trees to the host's workspace; it stays the same workspace. */
  readonly workspaceIdentity: object;
  readonly lookupPinnedInput?: NonNullable<RunMatFilesystemProvider["lookupPinnedInput"]>;
  readonly readPinnedInputDirectoryPage?: NonNullable<RunMatFilesystemProvider["readPinnedInputDirectoryPage"]>;
  readonly readVersionRange?: NonNullable<RunMatFilesystemProvider["readVersionRange"]>;
  private readonly readWorkspaceVersion: RunMatFilesystemProvider["readVersion"];
  private readonly captureWorkspaceLocal: RunMatFilesystemProvider["captureWorkspace"];
  private readonly lookupWorkspaceLocal: RunMatFilesystemProvider["lookupWorkspacePublication"];
  private readonly publishWorkspaceLocal: RunMatFilesystemProvider["publishWorkspace"];

  constructor(private readonly workspace: RunMatFilesystemProvider) {
    this.workspaceIdentity = workspace.workspaceIdentity ?? workspace;
    this.captureWorkspaceLocal = workspace.captureWorkspace?.bind(workspace);
    this.lookupWorkspaceLocal = workspace.lookupWorkspacePublication?.bind(workspace);
    this.publishWorkspaceLocal = workspace.publishWorkspace?.bind(workspace);
    if (workspace.localWorkspaceTransactions && this.captureWorkspaceLocal
      && this.lookupWorkspaceLocal && this.publishWorkspaceLocal) this.localWorkspaceTransactions = true;
    this.readWorkspaceVersion = workspace.readVersion?.bind(workspace);
    const readRange = workspace.readVersionRange?.bind(workspace);
    if (readRange) {
      this.readVersionRange = (path, ...range) => {
        requirePackageFreeRoot(normalizeAbsolute(normalizePath(path)));
        return readRange(path, ...range);
      };
    }
    if (this.readWorkspaceVersion && workspace.lookupPinnedInput && workspace.readPinnedInputDirectoryPage) {
      this.lookupPinnedInput = workspace.lookupPinnedInput.bind(workspace);
      this.readPinnedInputDirectoryPage = workspace.readPinnedInputDirectoryPage.bind(workspace);
    }
    const transfer = workspace.workspaceTransfer;
    if (!transfer) return;
    const seals = transfer.workspaceSeals;
    const workspaceSeals: RunMatWorkspaceTransfer["workspaceSeals"] = seals ? {
      retired: seals.retired,
      resolveAuthority: seals.resolveAuthority.bind(seals),
      retain(key, signal) {
        key = streamedWorkspaceSchemas.sealedCommitKey.parse(key);
        requirePackageFreeScope(key.start.selection);
        // Rust reopens both original scopes. Forward the proof unchanged.
        return seals.retain(key, signal);
      },
      confirm(key, signal) {
        key = streamedWorkspaceSchemas.sealedCommitKey.parse(key);
        requirePackageFreeScope(key.start.selection);
        return seals.confirm(key, signal);
      },
    } : undefined;
    this.workspaceTransfer = {
      reservedWorkspaceRoots: [...new Set([...(transfer.reservedWorkspaceRoots ?? []), PACKAGE_MOUNT_ROOT])],
      ...(transfer.transactionScratch ? { transactionScratch: transfer.transactionScratch } : {}),
      ...(transfer.draftAuthority ? { draftAuthority: transfer.draftAuthority } : {}),
      ...(workspaceSeals ? { workspaceSeals } : {}),
      manifest(request, signal) {
        requirePackageFreeScope(request.selection);
        return transfer.manifest(request, signal);
      },
      openDownload(request, identity, signal) {
        requirePackageFreeScope(request.selection);
        const { selection, path } = streamedWorkspaceSchemas.read.parse(request);
        if (excludes(selection, path)) throw new Error("Workspace read targets an excluded subtree");
        return transfer.openDownload(request, identity, signal);
      },
      openUpload: transfer.openUpload.bind(transfer),
      startPublication(request, signal) {
        requirePackageFreeScope(request.selection);
        return transfer.startPublication(request, signal);
      },
      // The original authority binds these calls to the approved start by ID.
      appendPublication: transfer.appendPublication.bind(transfer),
      finishPublication: transfer.finishPublication.bind(transfer),
      lookupPublication: transfer.lookupPublication.bind(transfer)
    };
  }

  async captureWorkspace(request: WorkspaceCaptureRequest) {
    this.assertMutable(request.root);
    if (!this.captureWorkspaceLocal) throw new Error("Workspace capture is unavailable");
    return this.captureWorkspaceLocal(request);
  }

  async lookupWorkspacePublication(request: WorkspacePublicationRequest) {
    this.assertMutablePublication(request);
    if (!this.lookupWorkspaceLocal) throw new Error("Workspace receipt lookup is unavailable");
    return this.lookupWorkspaceLocal(request);
  }

  async publishWorkspace(request: WorkspacePublicationRequest, budget: WorkspaceBudget) {
    this.assertMutablePublication(request);
    if (!this.publishWorkspaceLocal) throw new Error("Conditional workspace publication is unavailable");
    return this.publishWorkspaceLocal(request, budget);
  }

  private assertMutablePublication(request: WorkspacePublicationRequest): void {
    this.assertMutable(request.root);
    for (const edit of request.edits) {
      const paths = edit.type === "rename" ? [edit.from, edit.to] : [edit.path];
      for (const path of paths) this.assertMutable(normalizePath(`${request.root}/${path}`));
    }
  }

  clear(): void {
    for (const value of this.mounts.values()) {
      value.dispose?.();
    }
    this.mounts.clear();
  }

  register(snapshot: PackageSnapshotMountInput, cache: RunMatPackageCacheProvider): string {
    const digest = snapshot.source.tree_digest;
    const key = digest.replace(":", "_");
    const root = `${PACKAGE_MOUNT_ROOT}/${key}`;
    this.mounts.set(root, {
      mount: new ImmutableBrowserPackageMount(snapshot.tree, cache)
    });
    return root;
  }

  registerVolatile(snapshot: PackageSnapshotMountInput): string {
    const cache = new VolatilePackageObjectStore(snapshot.blobs ?? []);
    const digest = snapshot.source.tree_digest;
    const key = digest.replace(":", "_");
    const root = `${PACKAGE_MOUNT_ROOT}/${key}`;
    this.mounts.set(root, {
      mount: new ImmutableBrowserPackageMount(snapshot.tree, cache),
      dispose: () => cache.clear()
    });
    return root;
  }

  async publishOutput(path: string, data: Uint8Array, expectedVersionId: string | null): Promise<string> {
    this.assertMutable(path);
    if (!this.workspace.publishOutput) throw new Error("Conditional workspace publication is unavailable");
    return this.workspace.publishOutput(path, data, expectedVersionId);
  }

  async removeOutput(path: string, expectedVersionId: string): Promise<void> {
    this.assertMutable(path);
    if (!this.workspace.removeOutput) throw new Error("Conditional workspace deletion is unavailable");
    return this.workspace.removeOutput(path, expectedVersionId);
  }

  async atomicCreateNew(path: string, data: Uint8Array) {
    this.assertMutable(path);
    if (!this.workspace.atomicCreateNew) throw new Error("Atomic workspace publication is unavailable");
    return this.workspace.atomicCreateNew(path, data);
  }

  async readVersion(path: string, versionId: string, size: number, snapshotId: string): Promise<Uint8Array | ArrayBuffer> {
    this.assertMutable(path);
    if (!this.readWorkspaceVersion) throw new Error("Immutable workspace reads are unavailable");
    return this.readWorkspaceVersion(path, versionId, size, snapshotId);
  }

  async readFile(path: string): Promise<Uint8Array | ArrayBuffer> {
    const resolved = this.resolve(path);
    return resolved
      ? resolved.mount.readFile(resolved.relative)
      : this.workspace.readFile(path);
  }

  async readMany(paths: string[]): Promise<Array<Uint8Array | ArrayBuffer | null>> {
    return Promise.all(
      paths.map(async (path) => {
        try {
          return await this.readFile(path);
        } catch {
          return null;
        }
      })
    );
  }

  writeFile(
    path: string,
    data: Uint8Array | ArrayBuffer | ArrayBufferView
  ): void | Promise<void> {
    this.assertMutable(path);
    return this.workspace.writeFile(path, data);
  }

  removeFile(path: string): void | Promise<void> {
    this.assertMutable(path);
    return this.workspace.removeFile(path);
  }

  async metadata(path: string): Promise<RunMatFilesystemMetadata> {
    const normalized = normalizeAbsolute(path);
    const direct = this.mounts.get(normalized)?.mount;
    if (direct) {
      return { fileType: "directory", len: 0, readonly: true };
    }
    const resolved = this.resolve(normalized);
    if (!resolved) {
      return this.workspace.metadata(path);
    }
    const entry = resolved.mount.statFollowing(resolved.relative);
    if (!entry) {
      throw missing(path);
    }
    return {
      fileType: entry.kind === "directory" ? "directory" : entry.kind,
      len: entry.byteLength,
      readonly: true
    };
  }

  async symlinkMetadata(path: string): Promise<RunMatFilesystemMetadata> {
    const normalized = normalizeAbsolute(path);
    const direct = this.mounts.get(normalized)?.mount;
    if (direct) {
      return { fileType: "directory", len: 0, readonly: true };
    }
    const resolved = this.resolve(normalized);
    if (!resolved) {
      return this.workspace.symlinkMetadata?.(path) ?? this.workspace.metadata(path);
    }
    const entry = resolved.mount.stat(resolved.relative);
    if (!entry) {
      throw missing(path);
    }
    return {
      fileType: entry.kind === "directory" ? "directory" : entry.kind,
      len: entry.byteLength,
      readonly: true
    };
  }

  async readDir(path: string): Promise<RunMatFilesystemDirEntry[]> {
    const normalized = normalizeAbsolute(path);
    const direct = this.mounts.get(normalized)?.mount;
    const resolved = direct
      ? { root: normalized, mount: direct, relative: "" }
      : this.resolve(normalized);
    if (!resolved) {
      return this.workspace.readDir(path);
    }
    return resolved.mount.readDir(resolved.relative).map((entry) => ({
      path: `${resolved.root}/${entry.path}`,
      fileName: entry.path.split("/").at(-1) ?? entry.path,
      fileType: entry.kind === "directory" ? "directory" : entry.kind
    }));
  }

  canonicalize(path: string): string | Promise<string> {
    const normalized = normalizeAbsolute(path);
    if (this.mounts.has(normalized) || this.resolve(normalized)) {
      return normalized;
    }
    return this.workspace.canonicalize?.(path) ?? normalized;
  }

  createDir(path: string): void | Promise<void> {
    this.assertMutable(path);
    return required(this.workspace.createDir, "createDir").call(this.workspace, path);
  }

  createDirAll(path: string): void | Promise<void> {
    this.assertMutable(path);
    return required(this.workspace.createDirAll, "createDirAll").call(this.workspace, path);
  }

  removeDir(path: string): void | Promise<void> {
    this.assertMutable(path);
    return required(this.workspace.removeDir, "removeDir").call(this.workspace, path);
  }

  removeDirAll(path: string): void | Promise<void> {
    this.assertMutable(path);
    return required(this.workspace.removeDirAll, "removeDirAll").call(this.workspace, path);
  }

  rename(from: string, to: string): void | Promise<void> {
    this.assertMutable(from);
    this.assertMutable(to);
    return required(this.workspace.rename, "rename").call(this.workspace, from, to);
  }

  renameReplace(from: string, to: string): void | Promise<void> {
    this.assertMutable(from);
    this.assertMutable(to);
    return required(this.workspace.renameReplace, "renameReplace").call(this.workspace, from, to);
  }

  setReadonly(path: string, readonly: boolean): void | Promise<void> {
    this.assertMutable(path);
    return required(this.workspace.setReadonly, "setReadonly").call(
      this.workspace,
      path,
      readonly
    );
  }

  private resolve(path: string):
    | { root: string; mount: ImmutableBrowserPackageMount; relative: string }
    | undefined {
    const normalized = normalizeAbsolute(path);
    for (const [root, value] of this.mounts) {
      if (normalized.startsWith(`${root}/`)) {
        return {
          root,
          mount: value.mount,
          relative: normalized.slice(root.length + 1)
        };
      }
    }
    return undefined;
  }

  private assertMutable(path: string): void {
    const normalized = normalizeAbsolute(path);
    if (this.mounts.has(normalized) || this.resolve(normalized)) {
      throw new Error(`Package mount '${normalized}' is read-only`);
    }
  }
}

function requirePackageFreeRoot(root: string): void {
  if (root === PACKAGE_MOUNT_ROOT || root.startsWith(`${PACKAGE_MOUNT_ROOT}/`)) {
    throw new Error(`Package mount '${root}' is read-only`);
  }
}

function requirePackageFreeScope(selection: WorkspaceTransferScope): void {
  if (missingPackageExclusion(streamedWorkspaceSchemas.scope.parse(selection)) !== undefined) {
    throw new Error("Workspace selection must exclude the package mount");
  }
}

function missingPackageExclusion(selection: WorkspaceTransferScope): string | undefined {
  const { root } = selection;
  requirePackageFreeRoot(root);
  const prefix = root === "/" ? root : `${root}/`;
  if (!PACKAGE_MOUNT_ROOT.startsWith(prefix)) return undefined;
  const relative = PACKAGE_MOUNT_ROOT.slice(prefix.length);
  return excludes(selection, relative) ? undefined : relative;
}

/** Derive the wire scope of the selected package-aware workspace. Keep the
 * logical root and exclusion order; add only the reserved package subtree. */
export function mapBrowserPackageWorkspaceScope(logical: WorkspaceTransferScope): WorkspaceTransferScope {
  const scope = streamedWorkspaceSchemas.scope.parse(logical);
  const relative = missingPackageExclusion(scope);
  return relative === undefined ? scope : streamedWorkspaceSchemas.scope.parse({
    ...scope, excluded_subtrees: [...scope.excluded_subtrees, relative],
  });
}

export interface PackageSnapshotMountInput {
  source: {
    tree_digest: string;
  };
  tree: BrowserTreeManifest;
  blobs?: Array<{ digest: string; bytes: number[] | Uint8Array }>;
}

export type GitSnapshotMountInput = PackageSnapshotMountInput;

class VolatilePackageObjectStore implements RunMatPackageCacheProvider {
  private readonly bytes = new Map<string, Uint8Array>();

  constructor(blobs: Array<{ digest: string; bytes: number[] | Uint8Array }>) {
    for (const blob of blobs) {
      this.bytes.set(blob.digest, Uint8Array.from(blob.bytes));
      blob.bytes.fill(0);
    }
  }

  clear(): void {
    for (const bytes of this.bytes.values()) {
      bytes.fill(0);
    }
    this.bytes.clear();
  }

  async readObjectBytes(digest: string): Promise<Uint8Array | null> {
    return this.bytes.get(digest)?.slice() ?? null;
  }

  async snapshot(): Promise<null> {
    return null;
  }

  async initialize(): Promise<never> {
    throw new Error("volatile private package storage is read-only");
  }

  async commit(): Promise<never> {
    throw new Error("volatile private package storage is read-only");
  }
}

async function verifyDigest(digest: string, bytes: Uint8Array): Promise<void> {
  const [algorithm, expected] = digest.split(":", 2);
  if (algorithm !== "sha256" || !expected || !/^[0-9a-f]{64}$/.test(expected)) {
    throw new Error(`Package cache payload digest '${digest}' is invalid`);
  }
  if (!globalThis.crypto?.subtle) {
    throw new Error("Web Crypto is required to verify package cache payloads");
  }
  const actualBytes = await globalThis.crypto.subtle.digest("SHA-256", bytes.slice().buffer);
  const actual = Array.from(new Uint8Array(actualBytes), (byte) =>
    byte.toString(16).padStart(2, "0")
  ).join("");
  if (actual !== expected) {
    throw new Error(`Package cache payload ${digest} failed digest verification`);
  }
}

function normalizeLookup(path: string): string {
  return path.replaceAll("\\", "/").replace(/^\/+|\/+$/g, "");
}

function normalizeAbsolute(path: string): string {
  const normalized = `/${normalizeLookup(path)}`;
  return normalized === "/" ? "/" : normalized.replace(/\/+$/g, "");
}

function required<T extends (...args: never[]) => unknown>(
  value: T | undefined,
  name: string
): T {
  if (!value) {
    throw new Error(`Workspace filesystem provider does not implement ${name}`);
  }
  return value;
}

function missing(path: string): Error {
  const error = new Error(`Package mount path '${path}' does not exist`) as Error & {
    code?: string;
  };
  error.code = "ENOENT";
  return error;
}
