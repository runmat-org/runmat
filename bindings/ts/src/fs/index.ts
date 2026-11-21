export {
  createInMemoryFsProvider,
  MemoryVolume,
  type InMemoryFsProviderOptions,
  type VolumeSnapshotEntry
} from "./memory.js";

export {
  createIndexedDbFsHandle,
  createIndexedDbFsProvider,
  type IndexedDbFsHandle,
  type IndexedDbProviderOptions
} from "./indexeddb.js";

export { createDefaultFsProvider } from "./default.js";
export { createRemoteFsProvider, createRemoteWorkspaceTransport, type RemoteProviderOptions } from "./remote.js";
export {
  WorkspaceUploadCompletionError,
  type RemoteWorkspaceTransport, type WorkspaceDownloadSink, type WorkspaceUploadSource, type WorkspaceUploadOptions,
} from "./workspace-streamed.js";
export { WorkspacePublicationTranscript } from "./workspace-streamed-contracts.js";
export { createWorkspaceTransferBindings } from "./workspace-wasm.js";

export type {
  RunMatFsFileType,
  RunMatFilesystemDirEntry,
  RunMatFilesystemMetadata,
  RunMatFilesystemProvider,
  RunMatWorkspaceTransfer,
  RunMatWorkspaceScratch,
  RunMatWorkspaceScratchBacking,
  RunMatWorkspaceDownload,
  RunMatWorkspaceUpload,
  RunMatOpenFileDialogFilter,
  RunMatOpenFileDialogRequest,
  RunMatOpenFileDialogSelection
} from "./provider-types.js";
