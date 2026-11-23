import {
  readWorkspaceResponse, encodeStreamedWorkspace, decodeStreamedWorkspace,
} from "./workspace-codec.js";
import { MAX_WORKSPACE_CONTROL_BYTES } from "../generated/fea-workspace-contracts.js";
import { normalizePath } from "./path.js";
import { z } from "zod";
import { readImmutableFilesystemResponse } from "./immutable-input.js";
import {
  isLoopbackUrl, makeRemoteWorkspaceTransport, type RemoteWorkspaceTransport, type WorkspaceSealSelection,
} from "./workspace-streamed.js";
import { createWorkspaceTransferBindings } from "./workspace-wasm.js";
import type {
  RunMatFilesystemProvider,
  RunMatFilesystemDirEntry,
  RunMatFilesystemMetadata,
  RunMatFsFileType,
  RunMatWorkspaceScratch,
} from "./provider-types.js";

export interface RemoteProviderOptions {
  baseUrl: string;
  authToken?: string;
  headers?: Record<string, string>;
  chunkBytes?: number;
  timeoutMs?: number;
}

export interface RemoteWorkspaceProviderOptions extends RemoteProviderOptions {
  /** Opt in independently of the ordinary streamed transport and checked drafts. */
  workspaceSeals?: WorkspaceSealSelection;
}

export interface RemoteFsProviderOptions extends RemoteProviderOptions {
  /** Enable a Wasm workspace transaction for this authenticated project.
   * The host supplies disposable scratch for the original selection. */
  selectedWorkspace?: {
    readonly projectId: string;
    readonly scratch: RunMatWorkspaceScratch;
  };
}

interface MetadataPayload {
  fileType: RunMatFsFileType;
  len: number;
  modifiedAt?: string;
  readonly?: boolean;
  hash?: string;
  etag?: string;
}

interface DownloadUrlPayload {
  downloadUrl: string;
  expiresAt: string;
}

interface DirEntryPayload {
  path: string;
  fileName: string;
  fileType?: RunMatFsFileType;
}

const DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024;

function workspaceEndpoint(baseUrl: string, timeout: number) {
  const base = new URL(baseUrl);
  const insecureLoopback = base.protocol === "http:" && isLoopbackUrl(base);
  if ((!insecureLoopback && base.protocol !== "https:") || base.username || base.password || base.search || base.hash) {
    throw new Error("Invalid remote workspace project URL");
  }
  if (!Number.isInteger(timeout) || timeout < 1 || timeout > 0x7fff_ffff) throw new Error("Invalid workspace transfer timeout");
  return { base, insecureLoopback };
}

function matchesAuthenticatedProject(base: URL, projectId: string, authToken: string | undefined,
  headers: Record<string, string>): boolean {
  const urlProject = /\/projects\/(proj_[0-9a-f]{32})\/?$/.exec(base.pathname)?.[1];
  return !!authToken && !!urlProject && projectId === urlProject
    && !Object.keys(headers).some(name => /^(authorization|cookie)$/i.test(name.trim()));
}

/** Open the paged workspace protocol for callers who own their byte staging. */
export function createRemoteWorkspaceTransport(options: RemoteWorkspaceProviderOptions): RemoteWorkspaceTransport {
  const timeout = options.timeoutMs ?? 120_000;
  const { base, insecureLoopback } = workspaceEndpoint(options.baseUrl, timeout);
  const authToken = options.authToken;
  const headers = { ...options.headers };
  const seals = options.workspaceSeals;
  let sealSelection: WorkspaceSealSelection | undefined;
  if (seals) {
    // The URL only checks alignment with the pinned HTTP client. Actual
    // installation/project/writer authority is re-attested on each request.
    const { projectId } = seals;
    if (!matchesAuthenticatedProject(base, projectId, authToken, headers)) {
      throw new Error("Workspace seals require the explicitly selected authenticated project");
    }
    sealSelection = { projectId, retired: seals.retired, checkpoint: seals.checkpoint.bind(seals) };
  }
  const client = new RemoteHttpClient(base.href, timeout, authToken, headers);
  return makeRemoteWorkspaceTransport(
    (route, request, signal) => client.streamedWorkspace(route, request, signal), timeout, insecureLoopback,
    Boolean(authToken), sealSelection,
  );
}

export function createRemoteFsProvider(options: RemoteFsProviderOptions): RunMatFilesystemProvider {
  if (!options.baseUrl) {
    throw new Error("Remote provider requires options.baseUrl");
  }
  const chunkBytes = Math.max(64 * 1024, options.chunkBytes ?? DEFAULT_CHUNK_BYTES);
  const timeout = options.timeoutMs ?? 120_000;
  const authToken = options.authToken;
  const headers = { ...options.headers };
  const selectedWorkspace = options.selectedWorkspace;
  const endpoint = selectedWorkspace ? workspaceEndpoint(options.baseUrl, timeout) : undefined;
  if (selectedWorkspace && (!endpoint
    || !matchesAuthenticatedProject(endpoint.base, selectedWorkspace.projectId, authToken, headers))) {
    throw new Error("Workspace transfer requires the explicitly selected authenticated project");
  }
  if (selectedWorkspace && (!(selectedWorkspace.scratch?.retired instanceof AbortSignal)
    || typeof selectedWorkspace.scratch.open !== "function")) {
    throw new Error("Selected workspace transfer requires disposable scratch");
  }
  const client = new RemoteHttpClient(endpoint?.base.href ?? options.baseUrl, timeout, authToken, headers);
  const workspaceTransfer = selectedWorkspace && endpoint
    ? createWorkspaceTransferBindings(makeRemoteWorkspaceTransport(
      (route, request, signal) => client.streamedWorkspace(route, request, signal),
      timeout, endpoint.insecureLoopback,
    ), selectedWorkspace.scratch)
    : undefined;

  return {
    ...(workspaceTransfer ? { workspaceTransfer } : {}),
    async readFile(path) {
      const normalized = normalizePath(path);
      if (normalized === "/") {
        throw new Error("remote fs: cannot read '/'");
      }
      return client.readFileAll(normalized);
    },

    async readVersion(path, versionId, size, snapshotId) {
      if (!versionId || !Number.isSafeInteger(size) || size < 0) {
        throw new Error("Invalid immutable filesystem input");
      }
      return client.readVersion(normalizePath(path), versionId, size, snapshotId);
    },

    async readMany(paths) {
      return Promise.all(
        paths.map(async (path) => {
          try {
            const normalized = normalizePath(path);
            if (normalized === "/") {
              return null;
            }
            return await client.readFileAll(normalized);
          } catch (error) {
            if (!isNotFoundReadError(error)) {
              throw error;
            }
            return null;
          }
        })
      );
    },

    async writeFile(path, data) {
      const normalized = normalizePath(path);
      if (normalized === "/") {
        throw new Error("remote fs: cannot overwrite '/'");
      }
      const bytes = toUint8Array(data);
      let offset = 0;
      let chunkIndex = 0;
      while (offset < bytes.length) {
        const end = Math.min(offset + chunkBytes, bytes.length);
        const chunk = bytes.subarray(offset, end);
        const finalChunk = end === bytes.length;
        await client.writeChunk(normalized, offset, chunk, chunkIndex === 0, finalChunk);
        offset = end;
        chunkIndex += 1;
      }
      if (bytes.length === 0) {
        await client.writeChunk(normalized, 0, new Uint8Array(), true, true);
      }
    },

    async removeFile(path) {
      await client.delete("/fs/file", { path: normalizePath(path) });
    },

    async metadata(path) {
      return client.fetchMetadata(normalizePath(path));
    },

    async symlinkMetadata(path) {
      return client.fetchMetadata(normalizePath(path));
    },

    async readDir(path) {
      const payload = await client.getPagedJson<DirEntryPayload>("/fs/dir", { path: normalizePath(path) });
      return payload.map(mapDirEntry);
    },

    async canonicalize(path) {
      const result = await client.getJson<{ path: string }>("/fs/canonicalize", {
        path: normalizePath(path)
      });
      return result.path;
    },

    async createDir(path) {
      await client.postJson("/fs/mkdir", { path: normalizePath(path), recursive: false });
    },

    async createDirAll(path) {
      await client.postJson("/fs/mkdir", { path: normalizePath(path), recursive: true });
    },

    async removeDir(path) {
      await client.delete("/fs/dir", { path: normalizePath(path), recursive: "false" });
    },

    async removeDirAll(path) {
      await client.delete("/fs/dir", { path: normalizePath(path), recursive: "true" });
    },

    async rename(from, to) {
      await client.postJson("/fs/rename", {
        from: normalizePath(from),
        to: normalizePath(to)
      });
    },

    async setReadonly(path, readonly) {
      await client.postJson("/fs/set-readonly", {
        path: normalizePath(path),
        readonly: Boolean(readonly)
      });
    }
  };
}

class RemoteHttpClient {
  constructor(
    private readonly baseUrl: string,
    private readonly timeoutMs: number,
    private readonly authToken?: string,
    private readonly extraHeaders: Record<string, string> = {}
  ) {}

  async streamedWorkspace(operation: string, request: unknown, signal: AbortSignal): Promise<unknown> {
    const body = encodeStreamedWorkspace(request);
    if (body.byteLength > MAX_WORKSPACE_CONTROL_BYTES) throw new Error("Workspace control request exceeds byte budget");
    const response = await this.send("POST", `/collaboration/workspace/${operation}`, {}, body, "application/cbor",
      { Accept: "application/cbor" }, true, true, signal);
    if (response.headers.get("content-type")?.split(";", 1)[0]?.trim().toLowerCase() !== "application/cbor") {
      await response.body?.cancel().catch(() => {});
      throw new Error("Invalid workspace control response type");
    }
    const limit = operation === "authority" || operation.startsWith("publication/attempt/")
      || operation.startsWith("publication/seal/") ? 1024 : MAX_WORKSPACE_CONTROL_BYTES;
    return decodeStreamedWorkspace(await readWorkspaceResponse(response, limit));
  }

  async fetchMetadata(path: string): Promise<RunMatFilesystemMetadata> {
    const payload = await this.getJson<MetadataPayload>("/fs/metadata", { path });
    const modifiedAt = payload.modifiedAt ? Date.parse(payload.modifiedAt) : undefined;
    const modified =
      modifiedAt !== undefined && !Number.isNaN(modifiedAt)
        ? Math.floor(modifiedAt / 1000)
        : undefined;
    return {
      fileType: payload.fileType,
      len: payload.len,
      modified,
      readonly: payload.readonly
    };
  }

  async readChunk(path: string, offset: number, length: number): Promise<Uint8Array> {
    const response = await this.send("GET", "/fs/read", {
      path,
      offset: String(offset),
      length: String(length)
    });
    const contentType = response.headers.get("Content-Type") ?? "";
    if (contentType.includes("application/json")) {
      const payload = (await response.json()) as DownloadUrlPayload;
      return this.downloadRange(payload.downloadUrl, offset, length);
    }
    return toUint8Array(await response.arrayBuffer());
  }

  async readFileAll(path: string): Promise<Uint8Array> {
    const response = await this.send("GET", "/fs/read", {
      path,
      offset: "0"
    });
    const contentType = response.headers.get("Content-Type") ?? "";
    if (contentType.includes("application/json")) {
      const payload = (await response.json()) as DownloadUrlPayload;
      return this.downloadFile(payload.downloadUrl);
    }
    return toUint8Array(await response.arrayBuffer());
  }

  async readVersion(path: string, versionId: string, size: number, snapshotId: string): Promise<Uint8Array> {
    const response = await this.send("GET", "/fs/read", {
      path, versionId, snapshotId, offset: "0", length: String(size),
    });
    const binary = response.headers.get("content-type")?.split(";", 1)[0]?.trim() === "application/json"
      ? await this.send("GET", z.object({ downloadUrl: z.string().url() }).parse(await response.json()).downloadUrl,
          {}, undefined, undefined, {}, false, false)
      : response;
    return readImmutableFilesystemResponse(binary, size);
  }

  async writeChunk(
    path: string,
    offset: number,
    data: Uint8Array,
    truncate: boolean,
    finalChunk: boolean
  ): Promise<void> {
    const query: Record<string, string> = {
      path,
      offset: String(offset)
    };
    if (truncate) {
      query.truncate = "true";
    }
    if (finalChunk) {
      query.final = "true";
    }
    await this.send("PUT", "/fs/write", query, data);
  }

  async delete(route: string, query: Record<string, string>): Promise<void> {
    await this.send("DELETE", route, query);
  }

  async postJson(route: string, body: Record<string, unknown>): Promise<void> {
    await this.send("POST", route, {}, JSON.stringify(body), "application/json");
  }

  async getJson<T>(route: string, query: Record<string, string>): Promise<T> {
    const response = await this.send("GET", route, query);
    return (await response.json()) as T;
  }

  /** Reads every page of a Server listing. Each response holds one page and
   * names the next one in `x-next-cursor`; the last page has no cursor. */
  async getPagedJson<T>(route: string, query: Record<string, string>): Promise<T[]> {
    const items: T[] = [];
    let cursor: string | undefined;
    for (;;) {
      const response = await this.send("GET", route, cursor === undefined ? query : { ...query, cursor });
      const page = (await response.json()) as T[];
      const next = response.headers.get("x-next-cursor") || undefined;
      if (next !== undefined && (page.length === 0 || next === cursor)) {
        throw new Error("Directory listing did not advance");
      }
      items.push(...page);
      if (next === undefined) return items;
      cursor = next;
    }
  }

  private async downloadRange(url: string, offset: number, length: number): Promise<Uint8Array> {
    if (length === 0) {
      return new Uint8Array();
    }
    const end = offset + length - 1;
    const response = await this.send(
      "GET",
      url,
      {},
      undefined,
      undefined,
      { Range: `bytes=${offset}-${end}` },
      false,
      false
    );
    return toUint8Array(await response.arrayBuffer());
  }

  private async downloadFile(url: string): Promise<Uint8Array> {
    const response = await this.send("GET", url, {}, undefined, undefined, {}, false, false);
    return toUint8Array(await response.arrayBuffer());
  }

  private async send(
    method: string,
    route: string,
    query: Record<string, string>,
    body?: ArrayBufferView | ArrayBuffer | string,
    contentType?: string,
    extraHeaders: Record<string, string> = {},
    includeAuth = true,
    includeClientHeaders = true,
    streamedSignal?: AbortSignal
  ): Promise<Response> {
    const url = route.startsWith("http") ? route : buildUrl(this.baseUrl, route, query);
    const headers: Record<string, string> = {
      ...(includeClientHeaders ? { "X-RunMat-Client": "remote-fs", ...this.extraHeaders } : {}),
      ...extraHeaders
    };
    if (this.authToken && includeAuth) {
      headers.Authorization = `Bearer ${this.authToken}`;
    }
    if (contentType) {
      headers["Content-Type"] = contentType;
    }

    const controller = new AbortController();
    const timeout = streamedSignal ? undefined : setTimeout(() => controller.abort(), this.timeoutMs);
    let response: Response;
    try {
      response = await fetch(url, {
        method,
        headers,
        body: body === undefined ? undefined : toRequestBody(body),
        signal: streamedSignal ?? controller.signal,
        ...(streamedSignal ? { redirect: "error" as const } : {}),
        // An explicitly selected streamed principal must not be supplanted by
        // same-origin cookies if its bearer token stops authorizing the scope.
        ...(streamedSignal && this.authToken ? { credentials: "omit" as const } : {}),
      });
    } catch (error) {
      streamedSignal?.throwIfAborted();
      const reason = error instanceof Error ? error.message : String(error);
      throw new Error(`remote fs http error: ${reason}`);
    } finally {
      clearTimeout(timeout);
    }

    if (response.status < 200 || response.status >= 300) {
      let detail = response.statusText;
      try {
        detail = streamedSignal
          ? new TextDecoder().decode(await readWorkspaceResponse(response, 32 * 1024))
          : await response.text();
      } catch {
        // ignore body parse issues and keep status text
      }
      throw new RemoteFilesystemHttpError(response.status, detail);
    }
    return response;
  }
}

function buildUrl(base: string, route: string, query: Record<string, string>): string {
  const url = new URL(route.replace(/^\//, ""), base.endsWith("/") ? base : `${base}/`);
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null) {
      params.append(key, value);
    }
  }
  url.search = params.toString();
  return url.toString();
}

function mapDirEntry(entry: DirEntryPayload): RunMatFilesystemDirEntry {
  return {
    path: entry.path,
    fileName: entry.fileName,
    fileType: entry.fileType
  };
}

function toUint8Array(data: Uint8Array | ArrayBuffer | ArrayBufferView): Uint8Array {
  if (data instanceof Uint8Array) {
    return data;
  }
  if (data instanceof ArrayBuffer) {
    return new Uint8Array(data);
  }
  return new Uint8Array(
    data.buffer,
    data.byteOffset,
    data.byteLength
  );
}

function toRequestBody(
  data: Uint8Array | ArrayBuffer | ArrayBufferView | string
): BodyInit {
  if (typeof data === "string") {
    return data;
  }
  if (data instanceof ArrayBuffer) {
    return data;
  }
  return cloneViewToArrayBuffer(data);
}

function isNotFoundReadError(error: unknown): boolean {
  return error instanceof RemoteFilesystemHttpError && error.status === 404;
}

class RemoteFilesystemHttpError extends Error {
  constructor(readonly status: number, detail: string) {
    super(`remote fs request failed (${status}): ${detail}`);
  }
}


function cloneViewToArrayBuffer(data: Uint8Array | ArrayBufferView): ArrayBuffer {
  const view = data instanceof Uint8Array
    ? data
    : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const copy = new Uint8Array(view.byteLength);
  copy.set(view);
  return copy.buffer;
}
