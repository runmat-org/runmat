import type { AtomicCreateResult, PinnedInputLookup, PinnedInputPage } from "../generated/collaboration-contracts";
import type { WorkspaceSealedCommitKey } from "./workspace-streamed.js";
import type {
  WorkspaceBudget, WorkspaceCaptureRequest, WorkspaceSnapshot, WorkspacePublicationRequest,
  WorkspacePublicationOutcome, WorkspaceManifestRequest, WorkspaceManifestOutcome,
  WorkspaceContentReadRequest, WorkspaceContentIdentity, StagedWorkspaceContent,
  WorkspacePublicationStart, WorkspacePublicationAppend, WorkspacePublicationAppendAck,
  WorkspacePublicationFinish,
  WorkspaceDraftAuthority,
  WorkspacePublicationAttempt, WorkspacePublicationAttemptAction, WorkspacePublicationAttemptStatus,
} from "../generated/fea-workspace-contracts.js";
export type RunMatFsFileType = "file" | "dir" | "directory" | "symlink" | "other" | "unknown";

export interface RunMatFilesystemMetadata {
  fileType: RunMatFsFileType;
  len: number;
  modified?: number;
  readonly?: boolean;
}

export interface RunMatFilesystemDirEntry {
  path: string;
  fileName: string;
  fileType?: RunMatFsFileType;
}

export type RunMatMaybePromise<T> = T | Promise<T>;

export interface RunMatOpenFileDialogFilter {
  patterns: string[];
  description?: string;
}

export interface RunMatOpenFileDialogRequest {
  title?: string;
  defaultPath?: string;
  filters: RunMatOpenFileDialogFilter[];
  multiselect: boolean;
}

export interface RunMatOpenFileDialogSelection {
  paths: string[];
  filterIndex?: number;
}

export interface RunMatWorkspaceDownload {
  /** Return one part up to maxBytes, or null once the verified stream is complete. */
  next(maxBytes: number): RunMatMaybePromise<Uint8Array | null>;
}

export interface RunMatWorkspaceUpload {
  /** Request exactly one bounded part at the next offset. */
  demand(): RunMatMaybePromise<{ offset: number; length: number }>;
  write(offset: number, part: Uint8Array): RunMatMaybePromise<void>;
  finish(): RunMatMaybePromise<StagedWorkspaceContent>;
}

/** Disposable local storage issued in the selected execution worker. These
 * calls are synchronous after open and never address the live project. */
export interface RunMatWorkspaceScratchBacking {
  readonly maximumBytes: number;
  size(): number;
  readAt(offset: number, destination: Uint8Array): number;
  writeAt(offset: number, source: Uint8Array): number;
  flush(): void;
  close(): void;
}

export interface RunMatWorkspaceScratch {
  readonly retired: AbortSignal;
  open(signal: AbortSignal): Promise<RunMatWorkspaceScratchBacking>;
}

/** Optional trusted writable host port. Retirement cancels its pending calls.
 * The complete original logical and wire scopes must survive forwarding. */
export interface RunMatWorkspaceSealPort {
  readonly retired: AbortSignal;
  resolveAuthority(signal: AbortSignal): RunMatMaybePromise<WorkspaceDraftAuthority>;
  retain(key: WorkspaceSealedCommitKey, signal: AbortSignal): RunMatMaybePromise<void>;
  /** Check that this exact seal was retained; does not establish commit. */
  confirm(key: WorkspaceSealedCommitKey, signal: AbortSignal): RunMatMaybePromise<boolean>;
}

/** One optional, fully bound host capability. The operation's AbortSignal
 * retires every byte callback and pending effect for that original selection. */
export interface RunMatWorkspaceTransfer {
  readonly transactionScratch?: RunMatWorkspaceScratch;
  readonly workspaceSeals?: RunMatWorkspaceSealPort;
  /** Absolute virtual trees that belong to the host rather than the workspace. */
  readonly reservedWorkspaceRoots?: readonly string[];
  /** This trusted provider port reauthorizes the selected writable project;
   * it supplies no credential or reusable grant to Runtime callers. */
  readonly draftAuthority?: {
    readonly retired: AbortSignal;
    resolve(signal: AbortSignal): RunMatMaybePromise<WorkspaceDraftAuthority>;
  };
  publicationAttempt?(action: WorkspacePublicationAttemptAction, request: WorkspacePublicationAttempt,
    signal: AbortSignal): RunMatMaybePromise<WorkspacePublicationAttemptStatus>;
  manifest(request: WorkspaceManifestRequest, signal: AbortSignal): RunMatMaybePromise<WorkspaceManifestOutcome>;
  openDownload(request: WorkspaceContentReadRequest, identity: WorkspaceContentIdentity,
    signal: AbortSignal): RunMatMaybePromise<RunMatWorkspaceDownload>;
  openUpload(identity: WorkspaceContentIdentity, signal: AbortSignal): RunMatMaybePromise<RunMatWorkspaceUpload>;
  startPublication(request: WorkspacePublicationStart, signal: AbortSignal): RunMatMaybePromise<WorkspacePublicationAppendAck>;
  appendPublication(request: WorkspacePublicationAppend, signal: AbortSignal): RunMatMaybePromise<WorkspacePublicationAppendAck>;
  finishPublication(request: WorkspacePublicationFinish, signal: AbortSignal): RunMatMaybePromise<WorkspacePublicationOutcome>;
  lookupPublication(request: WorkspacePublicationFinish, signal: AbortSignal): RunMatMaybePromise<WorkspacePublicationOutcome | null>;
}

export interface RunMatFilesystemProvider {
  /** Names the workspace this provider serves. Every provider object over one workspace
   * carries the same object: a provider installed again over the same workspace, or a view
   * that adds read-only mounts to it. Checked simulation sources stay available while the
   * installed provider names the same workspace. Without it, the provider object is its own
   * workspace. */
  readonly workspaceIdentity?: object;
  workspaceTransfer?: RunMatWorkspaceTransfer;
  /** Only for a trusted, in-process capture/publish/lookup implementation. */
  readonly localWorkspaceTransactions?: true;
  /** Both inventory methods and immutable reads must bind to the same selected store. */
  lookupPinnedInput?(snapshotId: string, path: string): RunMatMaybePromise<PinnedInputLookup>;
  readPinnedInputDirectoryPage?(snapshotId: string, directory: string, after: string | null): RunMatMaybePromise<PinnedInputPage>;
  /** Inline transaction for local providers. Remote projects use workspaceTransfer. */
  captureWorkspace?(request: WorkspaceCaptureRequest): RunMatMaybePromise<WorkspaceSnapshot>;
  /** Local inline receipt lookup, scoped to the original conditional publication. */
  lookupWorkspacePublication?(request: WorkspacePublicationRequest): RunMatMaybePromise<WorkspacePublicationOutcome | null>;
  /** `budget` is the run's workspace budget, derived by the runtime from the memory the run was
   * admitted; the provider refuses a publication that exceeds it. */
  publishWorkspace?(request: WorkspacePublicationRequest, budget: WorkspaceBudget): RunMatMaybePromise<WorkspacePublicationOutcome>;
  publishOutput?(path: string, data: Uint8Array, expectedVersionId: string | null): RunMatMaybePromise<string>;
  removeOutput?(path: string, expectedVersionId: string): RunMatMaybePromise<void>;
  atomicCreateNew?(path: string, data: Uint8Array): RunMatMaybePromise<AtomicCreateResult>;
  /** Immutable version read; unavailable versions must never fall back to live bytes. */
  readVersion?(path: string, versionId: string, size: number, snapshotId: string): RunMatMaybePromise<Uint8Array | ArrayBuffer>;
  /** Read exactly one immutable range (max 256 KiB). Numeric arguments must be
   * nonnegative safe integers with offset + length <= size. Verify path, version, size and
   * snapshot even for an empty range. Reject unavailable ranges; never read live bytes. */
  readVersionRange?(path: string, versionId: string, size: number, snapshotId: string,
    offset: number, length: number): RunMatMaybePromise<Uint8Array | ArrayBuffer>;
  readFile(path: string): RunMatMaybePromise<Uint8Array | ArrayBuffer>;
  readMany?(paths: string[]): RunMatMaybePromise<Array<Uint8Array | ArrayBuffer | null>>;
  writeFile(path: string, data: Uint8Array | ArrayBuffer | ArrayBufferView): RunMatMaybePromise<void>;
  removeFile(path: string): RunMatMaybePromise<void>;
  metadata(path: string): RunMatMaybePromise<RunMatFilesystemMetadata>;
  symlinkMetadata?(path: string): RunMatMaybePromise<RunMatFilesystemMetadata>;
  readDir(path: string): RunMatMaybePromise<RunMatFilesystemDirEntry[]>;
  canonicalize?(path: string): RunMatMaybePromise<string>;
  createDir?(path: string): RunMatMaybePromise<void>;
  createDirAll?(path: string): RunMatMaybePromise<void>;
  removeDir?(path: string): RunMatMaybePromise<void>;
  removeDirAll?(path: string): RunMatMaybePromise<void>;
  rename?(from: string, to: string): RunMatMaybePromise<void>;
  /** Replace a compatible destination in one provider-owned rename.
   * Reject unsupported/type/nonempty-directory cases before mutation.
   * Never emulate this by deleting the destination and then calling rename.
   */
  renameReplace?(from: string, to: string): RunMatMaybePromise<void>;
  setReadonly?(path: string, readonly: boolean): RunMatMaybePromise<void>;
  selectFileOpen?(
    request: RunMatOpenFileDialogRequest,
  ): RunMatMaybePromise<RunMatOpenFileDialogSelection | string | string[] | null | undefined | false>;
}
