import {
  MAX_WORKSPACE_CONTENT_CHUNK_BYTES, MAX_WORKSPACE_HOST_PART_BYTES,
  type WorkspaceContentIdentity, type WorkspaceContentReadRequest,
} from "../generated/fea-workspace-contracts.js";
import type { RunMatWorkspaceDownload, RunMatWorkspaceTransfer, RunMatWorkspaceUpload } from "./provider-types.js";
import { streamedWorkspaceSchemas } from "./workspace-streamed-contracts.js";
import type { RemoteWorkspaceTransport } from "./workspace-streamed.js";

/** Adapt the original selected transport to the Wasm filesystem callback table.
 * Install it only on the provider for that selection. Its byte handles are local
 * to the owner; a worker bridge forwards the individual demands and acknowledgements. */
export function createWorkspaceTransferBindings(transport: RemoteWorkspaceTransport): RunMatWorkspaceTransfer {
  const publicationAttempt = transport.publicationAttempt;
  return {
    ...(publicationAttempt ? { publicationAttempt: publicationAttempt.bind(transport) } : {}),
    manifest: (request, signal) => transport.readManifestPage(request, signal),
    openDownload: (request, identity, signal) => download(transport, request, identity, signal),
    openUpload: (identity, signal) => upload(transport, identity, signal),
    startPublication: (request, signal) => transport.startPublication(request, signal),
    appendPublication: (request, signal) => transport.appendPublication(request, signal),
    finishPublication: (request, signal) => transport.finishPublication(request, signal),
    lookupPublication: (request, signal) => transport.lookupPublication(request, signal),
  };
}

function download(transport: RemoteWorkspaceTransport, request: WorkspaceContentReadRequest,
  identity: WorkspaceContentIdentity, signal: AbortSignal): RunMatWorkspaceDownload {
  signal.throwIfAborted();
  const stream = new TransformStream<Uint8Array, Uint8Array>();
  const reader = stream.readable.getReader();
  const writer = stream.writable.getWriter();
  let remainder: Uint8Array | undefined;
  let reading = false;
  let finished = false;
  const job = Promise.resolve().then(() => transport.downloadFile(request, identity, {
    async write(bytes, active) {
      for (let offset = 0; offset < bytes.length; offset += MAX_WORKSPACE_HOST_PART_BYTES) {
        active.throwIfAborted();
        signal.throwIfAborted();
        const part = bytes.slice(offset, offset + MAX_WORKSPACE_HOST_PART_BYTES);
        await waitWithSignal(writer.write(part), active);
      }
    },
    // The handle is private. Only a successful verified job may produce EOF.
    commit() {},
    abort() {},
  }, signal));
  void job.then(() => writer.close(), error => writer.abort(error)).catch(() => {});
  return {
    async next(maxBytes) {
      signal.throwIfAborted();
      if (reading || !Number.isSafeInteger(maxBytes) || maxBytes < 1 || maxBytes > MAX_WORKSPACE_HOST_PART_BYTES) {
        throw new Error("Invalid workspace download demand");
      }
      if (finished) return null;
      reading = true;
      try {
        let part = remainder;
        if (!part) {
          const read = await waitWithSignal(reader.read(), signal);
          if (read.done) {
            await waitWithSignal(job, signal);
            finished = true;
            reader.releaseLock();
            return null;
          }
          part = read.value;
        }
        signal.throwIfAborted();
        // Each returned part can be transferred without detaching unread data.
        remainder = part.length > maxBytes ? part.slice(maxBytes) : undefined;
        return remainder ? part.slice(0, maxBytes) : part;
      } finally {
        reading = false;
      }
    },
  };
}

interface MultipartRange {
  offset: number;
  bytes: Uint8Array;
  filled: number;
  signal: AbortSignal;
  deliver: (bytes: Uint8Array) => void;
}

function upload(transport: RemoteWorkspaceTransport, identity: WorkspaceContentIdentity, signal: AbortSignal): RunMatWorkspaceUpload {
  signal.throwIfAborted();
  identity = streamedWorkspaceSchemas.content.parse(identity);
  let changed = deferred<void>();
  const wake = () => {
    const prior = changed;
    changed = deferred<void>();
    prior.resolve();
  };
  let range: MultipartRange | undefined;
  let demanded: { offset: number; length: number } | undefined;
  let delivered = 0;
  let waiting = false;
  let settled = false;
  const job = Promise.resolve().then(() => transport.stageFile({
    async read(offset, length, active) {
      active.throwIfAborted();
      signal.throwIfAborted();
      if (range || offset !== delivered || !Number.isSafeInteger(length) || length < 1
        || length > MAX_WORKSPACE_CONTENT_CHUNK_BYTES || length > identity.size - offset) {
        throw new Error("Invalid workspace storage upload range");
      }
      const ready = deferred<Uint8Array>();
      const selected = { offset, bytes: new Uint8Array(length), filled: 0, signal: active, deliver: ready.resolve };
      range = selected;
      wake();
      try {
        return await waitWithSignal(ready.promise, active);
      } finally {
        if (range === selected) {
          range = undefined;
          demanded = undefined;
          wake();
        }
      }
    },
  }, identity, { signal }));
  const settle = () => { settled = true; wake(); };
  void job.then(settle, settle);

  return {
    async demand() {
      signal.throwIfAborted();
      if (waiting || demanded || delivered === identity.size) throw new Error("Invalid workspace upload demand");
      waiting = true;
      try {
        while (!settled) {
          const selected = range;
          if (selected && selected.filled < selected.bytes.length) {
            signal.throwIfAborted();
            selected.signal.throwIfAborted();
            demanded = { offset: selected.offset + selected.filled,
              length: Math.min(selected.bytes.length - selected.filled, MAX_WORKSPACE_HOST_PART_BYTES) };
            return { ...demanded };
          }
          await waitWithSignal(changed.promise, signal);
        }
        await waitWithSignal(job, signal);
        throw new Error("Workspace upload completed before requesting all bytes");
      } finally {
        waiting = false;
      }
    },
    write(offset, part) {
      signal.throwIfAborted();
      const selected = range;
      if (!selected || !demanded || offset !== demanded.offset || !(part instanceof Uint8Array)
        || part.length !== demanded.length) throw new Error("Invalid workspace upload part");
      selected.signal.throwIfAborted();
      selected.bytes.set(part, selected.filled);
      selected.filled += part.length;
      delivered += part.length;
      demanded = undefined;
      if (selected.filled === selected.bytes.length) selected.deliver(selected.bytes);
    },
    async finish() {
      signal.throwIfAborted();
      if (waiting || demanded || delivered !== identity.size) throw new Error("Workspace upload still requires bytes");
      const receipt = await waitWithSignal(job, signal);
      signal.throwIfAborted();
      return receipt;
    },
  };
}

function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void } {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(accept => { resolve = accept; });
  return { promise, resolve };
}

function waitWithSignal<T>(value: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise((resolve, reject) => {
    const abort = () => { cleanup(); reject(signal.reason); };
    const cleanup = () => signal.removeEventListener("abort", abort);
    signal.addEventListener("abort", abort, { once: true });
    void value.then(result => { cleanup(); resolve(result); }, error => { cleanup(); reject(error); });
    if (signal.aborted) abort();
  });
}
