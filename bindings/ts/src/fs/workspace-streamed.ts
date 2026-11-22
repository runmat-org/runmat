import type {
  StagedWorkspaceContent, WorkspaceContentIdentity, WorkspaceContentReadRequest, WorkspaceContentUploadComplete,
  WorkspaceDraftAuthority, WorkspaceManifestOutcome, WorkspaceManifestRequest, WorkspacePublicationAppend, WorkspacePublicationAppendAck,
  WorkspacePublicationAttempt, WorkspacePublicationAttemptAction, WorkspacePublicationAttemptStatus,
  WorkspacePublicationFinish, WorkspacePublicationOutcome, WorkspacePublicationStart,
} from "../generated/fea-workspace-contracts.js";
import { MAX_WORKSPACE_CONTENT_CHUNK_BYTES } from "../generated/fea-workspace-contracts.js";
import { consumeImmutableFilesystemResponse } from "./immutable-input.js";
import { workspacePublicationOutcomeSchema } from "./workspace-contracts.js";
import {
  excludes, equalBytes, streamedWorkspaceSchemas as schema, utf8Order, WorkspaceContentVerifier, workspaceDigest,
} from "./workspace-streamed-contracts.js";

export interface WorkspaceDownloadSink {
  /** Write private staging bytes. Consumers must not expose them before commit. */
  write(bytes: Uint8Array, signal: AbortSignal): void | Promise<void>;
  /** Make the verified file visible. This is called only after size and hash checks. */
  commit(): void | Promise<void>;
  /** Discard the staged file. Must also be safe when no bytes were delivered. */
  abort(reason: unknown): void | Promise<void>;
}

export interface WorkspaceUploadSource {
  /** Read exactly this bounded slice of the selected file. */
  read(offset: number, length: number, signal: AbortSignal): Uint8Array | Promise<Uint8Array>;
}

export interface WorkspaceUploadOptions {
  signal?: AbortSignal;
  maxChunkBytes?: number;
}

/** Exact non-secret key retained by the owner of the original sealed transaction. */
export interface WorkspaceSealedCommitKey {
  readonly authority: WorkspaceDraftAuthority["identity"];
  readonly logical: WorkspacePublicationStart["selection"];
  readonly start: WorkspacePublicationStart;
  readonly finish: WorkspacePublicationFinish;
}

/** Issued by the trusted host for one selected writable mount, never by a run request. */
export interface WorkspaceSealSelection {
  readonly projectId: string;
  readonly retired: AbortSignal;
  /** Check the live generation and map the logical scope through that same mount. */
  checkpoint(logical: WorkspacePublicationStart["selection"]): WorkspacePublicationStart["selection"];
}

export interface SelectedWorkspaceSeals {
  /** Retain exactly this key before Finish. A lost reply does not prove it was not saved. */
  retain(key: WorkspaceSealedCommitKey, signal?: AbortSignal): Promise<void>;
  /** Confirm only the known key. False does not imply rollback or authorize a retry. */
  confirm(key: WorkspaceSealedCommitKey, signal?: AbortSignal): Promise<boolean>;
}

export interface RemoteWorkspaceTransport {
  /** Available only when the host explicitly selects seal recovery on this mount. */
  readonly workspaceSeals?: SelectedWorkspaceSeals;
  /** Not available from local or unauthenticated transfer implementations. */
  resolveDraftAuthority?(signal?: AbortSignal): Promise<WorkspaceDraftAuthority>;
  publicationAttempt?(action: WorkspacePublicationAttemptAction, request: WorkspacePublicationAttempt,
    signal?: AbortSignal): Promise<WorkspacePublicationAttemptStatus>;
  readManifestPage(request: WorkspaceManifestRequest, signal?: AbortSignal): Promise<WorkspaceManifestOutcome>;
  downloadFile(request: WorkspaceContentReadRequest, expected: WorkspaceContentIdentity,
    sink: WorkspaceDownloadSink, signal?: AbortSignal): Promise<void>;
  stageFile(source: WorkspaceUploadSource, expected: WorkspaceContentIdentity,
    options?: WorkspaceUploadOptions): Promise<StagedWorkspaceContent>;
  completeUpload(request: WorkspaceContentUploadComplete, expected: WorkspaceContentIdentity,
    signal?: AbortSignal): Promise<StagedWorkspaceContent>;
  startPublication(request: WorkspacePublicationStart, signal?: AbortSignal): Promise<WorkspacePublicationAppendAck>;
  appendPublication(request: WorkspacePublicationAppend, signal?: AbortSignal): Promise<WorkspacePublicationAppendAck>;
  finishPublication(request: WorkspacePublicationFinish, signal?: AbortSignal): Promise<WorkspacePublicationOutcome>;
  lookupPublication(request: WorkspacePublicationFinish, signal?: AbortSignal): Promise<WorkspacePublicationOutcome | null>;
}

/** The bytes may already have been verified. Retry the exact completion rather than re-uploading. */
export class WorkspaceUploadCompletionError extends Error {
  constructor(readonly request: WorkspaceContentUploadComplete, cause: unknown) {
    super("Workspace upload completion did not return a verified receipt; retry completion for this session", { cause });
  }
}

type WorkspaceControlRoute =
  | "authority" | "manifest" | "content/read" | "content/start" | "content/chunk" | "content/complete" | "content/abort"
  | "publication/start" | "publication/append" | "publication/finish" | "publication/lookup"
  | "publication/seal/retain" | "publication/seal/confirm"
  | `publication/attempt/${WorkspacePublicationAttemptAction}`;
export type WorkspaceControlRequest = (route: WorkspaceControlRoute, request: unknown, signal: AbortSignal) => Promise<unknown>;

export function makeRemoteWorkspaceTransport(
  control: WorkspaceControlRequest, timeoutMs: number, allowInsecureLoopback: boolean,
  authenticatedDraftAuthority = false,
  sealSelection?: WorkspaceSealSelection,
): RemoteWorkspaceTransport {
  const request = (route: WorkspaceControlRoute, body: unknown, signal?: AbortSignal) =>
    withDeadline(timeoutMs, signal, active => control(route, body, active));

  const completeUpload: RemoteWorkspaceTransport["completeUpload"] = async (input, expected, signal) => {
    input = schema.uploadComplete.parse(input);
    expected = schema.content.parse(expected);
    const receipt = schema.staged.parse(await request("content/complete", input, signal));
    if (receipt.stage_id !== input.session_id || receipt.content.size !== expected.size
      || !equalBytes(receipt.content.sha256, expected.sha256)) {
      throw new Error("Workspace upload receipt does not match the selected file");
    }
    return receipt;
  };

  return {
    ...(sealSelection ? { workspaceSeals: selectedWorkspaceSeals(control, timeoutMs, sealSelection) } : {}),
    ...(authenticatedDraftAuthority ? {
      resolveDraftAuthority: async (signal?: AbortSignal) =>
        schema.draftAuthority.parse(await request("authority", null, signal)),
      publicationAttempt: async (action: WorkspacePublicationAttemptAction, input: WorkspacePublicationAttempt, signal?: AbortSignal) =>
        schema.publicationAttemptStatus.parse(await request(`publication/attempt/${schema.publicationAttemptAction.parse(action)}`,
          schema.publicationAttempt.parse(input), signal)),
    } : {}),

    async readManifestPage(input, signal) {
      input = schema.manifestRequest.parse(input);
      const outcome = schema.manifestOutcome.parse(await request("manifest", input, signal));
      if (outcome.type !== "page") {
        if (outcome.type === "missing_root" && input.cursor) throw new Error("Workspace root changed during a pinned capture");
        return outcome;
      }
      const { page } = outcome;
      if ((input.cursor && !equalBytes(page.revision, input.cursor.revision))
        || (page.next && (!equalBytes(page.revision, page.next.revision) || page.next.token === input.cursor?.token))) {
        throw new Error("Workspace manifest page changed its pinned revision or cursor");
      }
      if (!page.entries.length && (input.cursor || page.next)) throw new Error("Workspace manifest page did not advance");
      let last: string | undefined;
      for (const file of page.entries) {
        if (excludes(input.selection, file.path) || (last !== undefined && utf8Order(last, file.path) >= 0)) {
          throw new Error("Workspace manifest returned an excluded or out-of-order path");
        }
        last = file.path;
      }
      return outcome;
    },

    async downloadFile(input, expected, sink, signal) {
      try {
        input = schema.read.parse(input);
        expected = schema.content.parse(expected);
        if (excludes(input.selection, input.path)) throw new Error("Workspace read targets an excluded path");
        const verifier = new WorkspaceContentVerifier(expected);
        const grant = schema.grant.parse(await request("content/read", input, signal));
        if ((grant.download_url === null) !== (expected.size === 0)) throw new Error("Workspace read grant differs from its manifest");
        if (grant.download_url !== null) {
          const url = signedUrl(grant.download_url, allowInsecureLoopback);
          await withDeadline(timeoutMs, signal, async (active, progress) => {
            const response = await signedFetch(url, "GET", active);
            await consumeImmutableFilesystemResponse(response, expected.size, async bytes => {
              active.throwIfAborted();
              progress();
              verifier.update(bytes);
              await sink.write(bytes, active);
              active.throwIfAborted();
            });
          });
        }
        verifier.finish();
        signal?.throwIfAborted();
        await sink.commit();
      } catch (error) {
        try { await sink.abort(error); } catch { /* preserve the transport failure */ }
        throw error;
      }
    },

    async stageFile(source, expected, options = {}) {
      expected = schema.content.parse(expected);
      const max = schema.maxChunk.parse(options.maxChunkBytes ?? MAX_WORKSPACE_CONTENT_CHUNK_BYTES);
      const session = schema.uploadSession.parse(await request("content/start",
        schema.uploadStart.parse({ content: expected, max_chunk_bytes: max }), options.signal));
      const verifier = new WorkspaceContentVerifier(expected);
      let offset = 0;
      let index = 0;
      try {
        if (session.chunk_size_bytes > max) throw new Error("Workspace upload exceeds the selected chunk buffer");
        while (offset < expected.size) {
          const length = Math.min(session.chunk_size_bytes, expected.size - offset);
          await withDeadline(timeoutMs, options.signal, async active => {
            const provided = await source.read(offset, length, active);
            active.throwIfAborted();
            if (!(provided instanceof Uint8Array) || provided.byteLength !== length) {
              throw new Error("Workspace upload source returned a different range length");
            }
            // Own the bounded part before hashing it or awaiting the signed target.
            const body = new Uint8Array(provided);
            verifier.update(body);
            const target = schema.target.parse(await request("content/chunk", {
              session_id: session.session_id, index, offset, content: { size: length, sha256: workspaceDigest(body) },
            }, active));
            if (target.index !== index) throw new Error("Workspace server returned a different upload part");
            const url = signedUrl(target.upload_url, allowInsecureLoopback);
            const headers = new Headers();
            for (const { name, value } of target.headers) {
              const canonical = name.toLowerCase();
              if (canonical === "content-length" && value === String(length)) continue;
              if (!["content-type", "x-amz-checksum-sha256", "x-goog-hash"].includes(canonical) || headers.has(canonical)) {
                throw new Error("Workspace signed upload requested an unsupported header");
              }
              headers.set(canonical, value);
            }
            const response = await signedFetch(url, "PUT", active, headers, body.buffer);
            await response.body?.cancel().catch(() => {});
          });
          offset += length;
          index++;
        }
        verifier.finish();
        options.signal?.throwIfAborted();
      } catch (error) {
        try { await request("content/abort", schema.abort.parse({ session_id: session.session_id })); }
        catch { /* preserve the original failure; uncommitted staging expires */ }
        throw error;
      }
      const finish = { session_id: session.session_id, chunk_count: index };
      try { return await completeUpload(finish, expected, options.signal); }
      catch (error) { throw new WorkspaceUploadCompletionError(finish, error); }
    },

    completeUpload,

    async startPublication(input, signal) {
      return schema.ack.parse(await request("publication/start", schema.publicationStart.parse(input), signal));
    },
    async appendPublication(input, signal) {
      input = schema.append.parse(input);
      const next = input.start + input.edits.length;
      if (!Number.isSafeInteger(next)) throw new Error("Workspace publication offset overflow");
      const ack = schema.ack.parse(await request("publication/append", input, signal));
      if (ack.next !== next) throw new Error("Workspace publication returned a different page acknowledgement");
      return ack;
    },
    async finishPublication(input, signal) {
      input = schema.finish.parse(input);
      return boundReceipt(input, workspacePublicationOutcomeSchema.parse(await request("publication/finish", input, signal)));
    },
    async lookupPublication(input, signal) {
      input = schema.finish.parse(input);
      const result = workspacePublicationOutcomeSchema.nullable().parse(await request("publication/lookup", input, signal));
      return result === null ? null : boundReceipt(input, result);
    },
  };
}

function selectedWorkspaceSeals(
  control: WorkspaceControlRequest, timeoutMs: number, selection: WorkspaceSealSelection,
): SelectedWorkspaceSeals {
  const { projectId, retired } = selection;
  const checkpoint = selection.checkpoint.bind(selection);
  const run = (action: "retain" | "confirm", input: WorkspaceSealedCommitKey, signal?: AbortSignal) =>
    withDeadline(timeoutMs, signal, async active => {
      // Parse a private copy before suspension: callers cannot replace any
      // part of the originally recorded Start, Finish or logical selection.
      const key = schema.sealedCommitKey.parse(input);
      const check = () => {
        active.throwIfAborted();
        const mapped = schema.scope.parse(checkpoint(schema.scope.parse(key.logical)));
        const original = key.start.selection;
        if (mapped.root !== original.root || mapped.excluded_subtrees.length !== original.excluded_subtrees.length
          || mapped.excluded_subtrees.some((path, index) => path !== original.excluded_subtrees[index])) {
          throw new Error("Original workspace seal scope is no longer selected");
        }
        active.throwIfAborted();
      };
      check();
      // The same pinned project transport must re-attest the installation,
      // project and writer for each attempt, including confirmation.
      const authority = schema.draftAuthority.parse(await control("authority", null, active));
      check();
      if (authority.project_id !== projectId || !equalBytes(authority.identity, key.authority)) {
        throw new Error("Original workspace seal authority is no longer selected");
      }
      const response = await control(`publication/seal/${action}`, {
        authority: key.authority, start: key.start, finish: key.finish,
      }, active);
      check();
      return response;
    }, retired);
  return {
    async retain(key, signal) { schema.sealRetained.parse(await run("retain", key, signal)); },
    async confirm(key, signal) { return schema.sealConfirmed.parse(await run("confirm", key, signal)); },
  };
}

function boundReceipt(input: WorkspacePublicationFinish, outcome: WorkspacePublicationOutcome): WorkspacePublicationOutcome {
  if ("receipt" in outcome && !equalBytes(outcome.receipt.id, input.id)) {
    throw new Error("Workspace publication returned a different receipt identity");
  }
  return outcome;
}

export function isLoopbackUrl(url: URL): boolean {
  return ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
}

function signedUrl(input: string, allowInsecureLoopback: boolean): URL {
  const url = new URL(input);
  if (url.username || url.password || url.hash || (url.protocol !== "https:"
    && !(allowInsecureLoopback && url.protocol === "http:" && isLoopbackUrl(url)))) {
    throw new Error("Invalid workspace storage URL");
  }
  return url;
}

async function signedFetch(url: URL, method: "GET" | "PUT", signal: AbortSignal, headers?: Headers, body?: ArrayBuffer): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(url, {
      method, signal, headers, body, credentials: "omit", redirect: "error", referrerPolicy: "no-referrer", cache: "no-store",
    });
  } catch {
    signal.throwIfAborted();
    // Do not place a signed URL or provider response in an exception.
    throw new Error("Workspace signed storage request failed");
  }
  if (!response.ok || (method === "GET" && response.status !== 200)) {
    await response.body?.cancel().catch(() => {});
    throw new Error(`Workspace signed storage request failed (${response.status})`);
  }
  return response;
}

async function withDeadline<T>(
  timeoutMs: number, external: AbortSignal | undefined,
  operation: (signal: AbortSignal, progress: () => void) => Promise<T>,
  retired?: AbortSignal,
): Promise<T> {
  external?.throwIfAborted();
  retired?.throwIfAborted();
  const controller = new AbortController();
  const cancel = () => controller.abort(external?.reason);
  const retire = () => controller.abort(retired?.reason);
  external?.addEventListener("abort", cancel, { once: true });
  retired?.addEventListener("abort", retire, { once: true });
  let timer: ReturnType<typeof setTimeout> | undefined;
  const progress = () => {
    clearTimeout(timer);
    if (!controller.signal.aborted) timer = setTimeout(() => controller.abort(new Error("Workspace transfer timed out")), timeoutMs);
  };
  progress();
  try {
    const value = await operation(controller.signal, progress);
    controller.signal.throwIfAborted();
    return value;
  } finally {
    clearTimeout(timer);
    external?.removeEventListener("abort", cancel);
    retired?.removeEventListener("abort", retire);
  }
}
