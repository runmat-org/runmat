import { afterEach, describe, expect, it, vi } from "vitest";
import { createRemoteFsProvider, createRemoteWorkspaceTransport } from "./remote.js";
import { encodeWorkspace, decodeWorkspace, encodeStreamedWorkspace, decodeStreamedWorkspace } from "./workspace-codec.js";
import { streamedWorkspaceSchemas, WorkspacePublicationTranscript, workspaceDigest } from "./workspace-streamed-contracts.js";
import { createWorkspaceTransferBindings } from "./workspace-wasm.js";
import { MAX_WORKSPACE_HOST_PART_BYTES } from "../generated/fea-workspace-contracts.js";
import type { WorkspaceCaptureRequest } from "../generated/fea-workspace-contracts.js";
const capture: WorkspaceCaptureRequest = { root: "/", excluded_subtrees: [], max_files: 100, max_bytes: 10000 };
const revision = new Array(32).fill(1);
afterEach(() => vi.unstubAllGlobals());
describe("remote workspace transport", () => {
  it("reads pinned versions without forwarding project credentials to signed storage", async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ downloadUrl: "https://storage.example/immutable" }), { headers: { "content-type": "application/json" } }))
      .mockResolvedValueOnce(new Response(new Uint8Array([1, 2, 3])));
    vi.stubGlobal("fetch", fetch);
    const provider = createRemoteFsProvider({ baseUrl: "https://api.example/v1/projects/project", authToken: "token" });
    await expect(provider.readVersion!("/main.m", "version", 3, "snapshot")).resolves.toEqual(new Uint8Array([1, 2, 3]));
    const request = new URL(fetch.mock.calls[0]![0]);
    expect(request.pathname).toBe("/v1/projects/project/fs/read");
    expect(Object.fromEntries(request.searchParams)).toEqual({ path: "/main.m", versionId: "version", snapshotId: "snapshot", offset: "0", length: "3" });
    expect(fetch.mock.calls[0]![1].headers.Authorization).toBe("Bearer token");
    expect(fetch.mock.calls[1]![1].headers).toEqual({});
  });
  it("rejects missing and oversized pinned inputs without a live-read fallback", async () => {
    const cancel = vi.fn();
    const stream = new ReadableStream<Uint8Array>({
      start(controller) { controller.enqueue(new Uint8Array([1, 2, 3, 4])); }, cancel,
    });
    const fetch = vi.fn()
      .mockResolvedValueOnce(new Response("missing", { status: 404 }))
      .mockResolvedValueOnce(new Response(stream));
    vi.stubGlobal("fetch", fetch);
    const provider = createRemoteFsProvider({ baseUrl: "https://api.example/v1/projects/project" });
    await expect(provider.readVersion!("/main.m", "missing", 3, "snapshot")).rejects.toThrow(/404/);
    await expect(provider.readVersion!("/main.m", "oversized", 3, "snapshot")).rejects.toThrow(/length/);
    expect(cancel).toHaveBeenCalledOnce();
    expect(fetch).toHaveBeenCalledTimes(2);
  });
  it("does not mistake an authorization failure containing 'not found' for a missing file", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("authorization not found", { status: 403 })));
    const provider = createRemoteFsProvider({ baseUrl: "https://api.example/v1/projects/project" });
    await expect(provider.readMany!(["/main.m"])).rejects.toThrow(/403/);
  });
  it("uses the existing protected project transport and closed binary contract", async () => {
    const fetch = vi.fn(async (_url: string | URL | Request, init?: RequestInit) => {
      expect(init?.method).toBe("POST");
      expect(init?.headers).toEqual(expect.objectContaining({ Authorization: "Bearer token", "X-RunMat-Client": "remote-fs", "X-Project-Policy": "policy", "Content-Type": "application/cbor" }));
      expect(decodeWorkspace(new Uint8Array(init?.body as ArrayBuffer))).toEqual(capture);
      return new Response(new Uint8Array(encodeWorkspace({ root: "/", excluded_subtrees: [], revision,
        files: [{ path: "main.fea", version: "v", bytes: new Uint8Array([128,255]), readonly: true }] })).buffer);
    });
    vi.stubGlobal("fetch", fetch);
    const provider = createRemoteFsProvider({ baseUrl: "https://api.example/v1/projects/project", authToken: "token", headers: { "X-Project-Policy": "policy" } });
    const snapshot = await provider.captureWorkspace!(capture);
    expect(fetch.mock.calls[0]?.[0]).toBe("https://api.example/v1/projects/project/collaboration/workspace/capture");
    expect(snapshot.files[0]?.bytes).toEqual(new Uint8Array([128,255]));
    expect(snapshot.files[0]?.readonly).toBe(true);
  });
  it("propagates authorization failures and rejects unknown response variants", async () => {
    const fetch = vi.fn().mockResolvedValueOnce(new Response("denied", { status: 403 }))
      .mockResolvedValueOnce(new Response(new Uint8Array(encodeWorkspace({ type: "overwrite_without_check" })).buffer));
    vi.stubGlobal("fetch", fetch);
    const provider = createRemoteFsProvider({ baseUrl: "https://api.example/v1/projects/project" });
    await expect(provider.captureWorkspace!(capture)).rejects.toThrow(/403/);
    const id = [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0] as const;
    const digest = [...revision] as [number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number,number];
    await expect(provider.publishWorkspace!({ id: [...id], root: "/", excluded_subtrees: [], expected_revision: digest, edits: [] })).rejects.toThrow();
    expect(fetch).toHaveBeenCalledTimes(2);
  });
});

describe("streamed remote workspace transport", () => {
  const selection = { root: "/", excluded_subtrees: [".git"] };
  const digest = (hex: string) => Array.from(Buffer.from(hex, "hex"));
  const sha256 = digest("039058c6f2c0cb492c533b0a4d14ef77cc0f78abccced5287d84a1a2011cfb81");
  const content = { size: 3, sha256 } as import("../generated/fea-workspace-contracts.js").WorkspaceContentIdentity;
  const response = (body: unknown) => new Response(new Uint8Array(encodeStreamedWorkspace(body)).buffer,
    { headers: { "Content-Type": "application/cbor" } });
  const transport = () => createRemoteWorkspaceTransport({
    baseUrl: "https://api.example/v1/projects/project", authToken: "project-secret",
    headers: { "X-Project-Policy": "policy", "X-RunMat-Client": "test" },
  });

  it("resolves draft authority through the originally selected authenticated transport only", async () => {
    const project_id = `proj_${"a".repeat(32)}`;
    const identity = Array(32).fill(9);
    const fetch = vi.fn()
      .mockResolvedValueOnce(response({ project_id, identity }))
      .mockResolvedValueOnce(response({ project_id, identity: Array(32).fill(0) }));
    vi.stubGlobal("fetch", fetch);
    const unauthenticated = createRemoteWorkspaceTransport({ baseUrl: "https://api.example/v1/projects/project" });
    expect(unauthenticated.resolveDraftAuthority).toBeUndefined();
    const remote = transport();
    await expect(remote.resolveDraftAuthority!()).resolves.toEqual({ project_id, identity });
    expect(fetch.mock.calls[0][0]).toBe("https://api.example/v1/projects/project/collaboration/workspace/authority");
    expect(fetch.mock.calls[0][1]).toMatchObject({ credentials: "omit", redirect: "error", headers: { Authorization: "Bearer project-secret" } });
    expect(decodeStreamedWorkspace(new Uint8Array(fetch.mock.calls[0][1].body))).toBeNull();
    await expect(remote.resolveDraftAuthority!()).rejects.toThrow(/Invalid workspace draft authority/);
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it("checks the original attempt disposition without retrying a legacy route", async () => {
    const attempt = streamedWorkspaceSchemas.publicationAttempt.parse({
      start: { id: Array(16).fill(2), selection, expected_revision: revision },
      authority: Array(32).fill(3), draft_digest: Array(32).fill(4),
    });
    const fetch = vi.fn()
      .mockResolvedValueOnce(response({ type: "open" }))
      .mockResolvedValueOnce(response({ type: "indeterminate" }))
      .mockResolvedValueOnce(new Response(null, { status: 409 }))
      .mockResolvedValueOnce(response({ type: "aborted" }));
    vi.stubGlobal("fetch", fetch);
    const unauthenticated = createRemoteWorkspaceTransport({ baseUrl: "https://api.example/v1/projects/project" });
    expect(unauthenticated.publicationAttempt).toBeUndefined();
    const selected = transport();
    await expect(selected.publicationAttempt!("bind", attempt)).resolves.toEqual({ type: "open" });
    await expect(selected.publicationAttempt!("status", attempt)).resolves.toEqual({ type: "indeterminate" });
    await expect(selected.publicationAttempt!("abort", attempt)).rejects.toThrow(/409/);
    await expect(selected.publicationAttempt!("abort", attempt)).resolves.toEqual({ type: "aborted" });
    expect(fetch.mock.calls.map(([url]) => url.split("/workspace/").at(-1))).toEqual([
      "publication/attempt/bind", "publication/attempt/status", "publication/attempt/abort", "publication/attempt/abort",
    ]);
    for (const [, init] of fetch.mock.calls) {
      expect(init).toMatchObject({ credentials: "omit", headers: { Authorization: "Bearer project-secret" } });
      expect(decodeStreamedWorkspace(new Uint8Array(init.body))).toEqual(attempt);
    }
  });

  const sealProject = `proj_${"a".repeat(32)}`;
  const otherSealProject = `proj_${"b".repeat(32)}`;
  const sealOptions = { baseUrl: `https://api.example/v1/projects/${sealProject}`, authToken: "project-secret" };
  const sealKey = () => streamedWorkspaceSchemas.sealedCommitKey.parse({
    authority: Array(32).fill(7),
    logical: { root: "/artifacts", excluded_subtrees: ["private", "logs"] },
    start: {
      id: Array(16).fill(3), expected_revision: revision,
      selection: { root: "/design/artifacts", excluded_subtrees: ["private", "logs"] },
    },
    finish: { id: Array(16).fill(3), edit_count: 10_002, fingerprint: Array(32).fill(5) },
  });

  it("retains and confirms only the exact selected sealed key using the existing HTTP client", async () => {
    const key = sealKey();
    const supplied = structuredClone(key);
    const { authority, start, finish } = key;
    const retired = new AbortController();
    const workspaceSeals = {
      projectId: sealProject, retired: retired.signal,
      checkpoint: vi.fn((logical: typeof key.logical) => {
        expect(logical).toEqual(key.logical);
        return start.selection;
      }),
    };
    expect(createRemoteWorkspaceTransport(sealOptions).workspaceSeals).toBeUndefined();
    expect(() => createRemoteWorkspaceTransport({ baseUrl: sealOptions.baseUrl, workspaceSeals }))
      .toThrow(/selected authenticated project/);
    expect(() => createRemoteWorkspaceTransport({ ...sealOptions, workspaceSeals: { ...workspaceSeals, projectId: otherSealProject } }))
      .toThrow(/selected authenticated project/);
    expect(() => createRemoteWorkspaceTransport({ ...sealOptions, headers: { authorization: "duplicate" }, workspaceSeals }))
      .toThrow(/selected authenticated project/);

    const verified = () => response({ project_id: sealProject, identity: authority });
    const fetch = vi.fn().mockImplementationOnce(async () => {
      // Alter the caller's copy after admission. The owned Start and Finish
      // sent to the Server must be the original, including large edit counts.
      supplied.start.selection.excluded_subtrees.reverse();
      supplied.finish.edit_count = 1;
      return verified();
    }).mockResolvedValueOnce(response(null))
      .mockImplementationOnce(verified).mockResolvedValueOnce(response(true))
      .mockImplementationOnce(verified).mockResolvedValueOnce(response(false))
      .mockImplementationOnce(verified).mockResolvedValueOnce(response({ confirmed: true }));
    vi.stubGlobal("fetch", fetch);
    const selected = createRemoteWorkspaceTransport({ ...sealOptions, workspaceSeals }).workspaceSeals!;
    await expect(selected.retain(supplied)).resolves.toBeUndefined();
    await expect(selected.confirm(key)).resolves.toBe(true);
    await expect(selected.confirm(key)).resolves.toBe(false);
    await expect(selected.confirm(key)).rejects.toThrow();
    expect(fetch.mock.calls.map(([url]) => url.split("/workspace/").at(-1))).toEqual([
      "authority", "publication/seal/retain", "authority", "publication/seal/confirm",
      "authority", "publication/seal/confirm",
      "authority", "publication/seal/confirm",
    ]);
    for (const [index, [, init]] of fetch.mock.calls.entries()) {
      expect(init).toMatchObject({
        method: "POST", credentials: "omit", redirect: "error",
        headers: { Authorization: "Bearer project-secret", "Content-Type": "application/cbor" },
      });
      expect(decodeStreamedWorkspace(new Uint8Array(init.body))).toEqual(index % 2 ? { authority, start, finish } : null);
    }
  });

  it("refuses stale or mismapped seal claims without sending a retain or confirmation", async () => {
    const key = sealKey();
    const retired = new AbortController();
    let nextScope = { ...key.start.selection, excluded_subtrees: [...key.start.selection.excluded_subtrees].reverse() };
    const workspaceSeals = { projectId: sealProject, retired: retired.signal, checkpoint: () => nextScope };
    const selected = createRemoteWorkspaceTransport({ ...sealOptions, workspaceSeals }).workspaceSeals!;
    const fetch = vi.fn();
    vi.stubGlobal("fetch", fetch);
    await expect(selected.retain(key)).rejects.toThrow(/scope is no longer selected/);
    nextScope = key.start.selection;
    await expect(selected.confirm({ ...key, finish: { ...key.finish, id: Array(16).fill(4) } }))
      .rejects.toThrow(/differs from the original publication/);
    expect(fetch).not.toHaveBeenCalled();

    fetch.mockResolvedValueOnce(response({ project_id: sealProject, identity: Array(32).fill(8) }));
    await expect(selected.confirm(key)).rejects.toThrow(/authority is no longer selected/);
    fetch.mockImplementationOnce(async () => {
      nextScope = { ...key.start.selection, root: "/different/artifacts" };
      return response({ project_id: sealProject, identity: key.authority });
    });
    await expect(selected.retain(key)).rejects.toThrow(/scope is no longer selected/);
    nextScope = key.start.selection;
    retired.abort(new Error("workspace selection retired"));
    await expect(selected.confirm(key)).rejects.toThrow(/workspace selection retired/);
    expect(fetch.mock.calls.map(([url]) => url.split("/workspace/").at(-1))).toEqual(["authority", "authority"]);
  });

  it("does not accept a seal acknowledgement after the owning mount retires", async () => {
    const key = sealKey();
    const retired = new AbortController();
    const workspaceSeals = { projectId: sealProject, retired: retired.signal, checkpoint: () => key.start.selection };
    const selected = createRemoteWorkspaceTransport({ ...sealOptions, workspaceSeals }).workspaceSeals!;
    let reply!: (value: Response) => void;
    let dispatched!: (signal: AbortSignal) => void;
    const held = new Promise<Response>(resolve => { reply = resolve; });
    const sent = new Promise<AbortSignal>(resolve => { dispatched = resolve; });
    const fetch = vi.fn().mockResolvedValueOnce(response({ project_id: sealProject, identity: key.authority }))
      .mockImplementationOnce(async (_url, init) => { dispatched(init.signal); return held; });
    vi.stubGlobal("fetch", fetch);
    const rejected = expect(selected.retain(key)).rejects.toThrow(/workspace selection retired/);
    const signal = await sent;
    retired.abort(new Error("workspace selection retired"));
    expect(signal.aborted).toBe(true);
    reply(response(null));
    await rejected;
    expect(fetch.mock.calls.map(([url]) => url.split("/workspace/").at(-1))).toEqual(["authority", "publication/seal/retain"]);
  });

  it("uses exact 64-bit CBOR integers and reads bounded typed manifest frames", async () => {
    const bytes = encodeStreamedWorkspace({ size: 4_294_967_297 });
    expect(decodeWorkspace(bytes)).toEqual({ size: 4_294_967_297n });
    expect(decodeStreamedWorkspace(bytes)).toEqual({ size: 4_294_967_297 });
    expect(() => decodeStreamedWorkspace(encodeStreamedWorkspace({ size: 9_007_199_254_740_993n })))
      .toThrow(/supported range/);
    const fetch = vi.fn().mockResolvedValueOnce(response({
      type: "page", page: { revision, entries: [{ path: "main.m", version: "pinned-v", content, readonly: false }], next: null },
    })).mockResolvedValueOnce(response({ type: "missing_root", revision }));
    vi.stubGlobal("fetch", fetch);
    const remote = transport();
    await expect(remote.readManifestPage({ selection, cursor: null })).resolves.toMatchObject({ type: "page" });
    await expect(remote.readManifestPage({ selection, cursor: null })).resolves.toEqual({ type: "missing_root", revision });
    expect(fetch.mock.calls[0][0]).toBe("https://api.example/v1/projects/project/collaboration/workspace/manifest");
  });

  it("checks downloaded bytes before committing and omits credentials on signed requests", async () => {
    const stream = (second: number) => new Response(new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(Uint8Array.of(1, second));
        controller.enqueue(Uint8Array.of(3));
        controller.close();
      },
    }));
    const fetch = vi.fn()
      .mockResolvedValueOnce(response({ download_url: "https://storage.example/object?signature=signed-secret" }))
      .mockResolvedValueOnce(stream(2))
      .mockResolvedValueOnce(response({ download_url: "https://storage.example/object?signature=signed-secret" }))
      .mockResolvedValueOnce(stream(9));
    vi.stubGlobal("fetch", fetch);
    const read = { selection, revision, path: "main.m", version: "pinned-v" } as import("../generated/fea-workspace-contracts.js").WorkspaceContentReadRequest;
    const sink = { write: vi.fn(), commit: vi.fn(), abort: vi.fn() };
    const remote = transport();
    await remote.downloadFile(read, content, sink);
    expect(sink.write.mock.calls.map(([part]) => part)).toEqual([Uint8Array.of(1, 2), Uint8Array.of(3)]);
    expect(sink.commit).toHaveBeenCalledOnce();
    expect(fetch.mock.calls[0][1]).toMatchObject({ headers: { Authorization: "Bearer project-secret", "X-Project-Policy": "policy" } });
    expect(fetch.mock.calls[1][1]).toMatchObject({ credentials: "omit", redirect: "error", referrerPolicy: "no-referrer" });
    expect(fetch.mock.calls[1][1].headers).toBeUndefined();
    await expect(remote.downloadFile(read, content, sink)).rejects.toThrow(/SHA-256/);
    expect(sink.commit).toHaveBeenCalledTimes(1);
    expect(sink.abort).toHaveBeenCalledOnce();
  });

  it("stages bounded source ranges and trusts only the matching verified receipt", async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce(response({ session_id: "session", chunk_size_bytes: 2 }))
      .mockResolvedValueOnce(response({ index: 0, upload_url: "https://storage.example/first", headers: [] }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }))
      .mockResolvedValueOnce(response({ index: 1, upload_url: "https://storage.example/second", headers: [] }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }))
      .mockResolvedValueOnce(response({ stage_id: "session", content }));
    vi.stubGlobal("fetch", fetch);
    const source = { read: vi.fn((offset: number, length: number) => Uint8Array.of(1, 2, 3).slice(offset, offset + length)) };
    await expect(transport().stageFile(source, content, { maxChunkBytes: 2 }))
      .resolves.toEqual({ stage_id: "session", content });
    expect(source.read.mock.calls).toEqual([[0, 2, expect.any(AbortSignal)], [2, 1, expect.any(AbortSignal)]]);
    for (const index of [2, 4]) {
      expect(fetch.mock.calls[index][1]).toMatchObject({ method: "PUT", credentials: "omit", redirect: "error" });
      expect([...fetch.mock.calls[index][1].headers.entries()]).toEqual([]);
    }
    expect(decodeStreamedWorkspace(new Uint8Array(fetch.mock.calls[5][1].body))).toEqual({ session_id: "session", chunk_count: 2 });
  });

  it("moves one acknowledged Wasm part at a time without changing storage multipart geometry", async () => {
    const maximum = MAX_WORKSPACE_HOST_PART_BYTES;
    const bytes = new Uint8Array(maximum + 1).fill(7);
    const content = { size: bytes.length, sha256: workspaceDigest(bytes) };
    const fetch = vi.fn()
      .mockResolvedValueOnce(response({ download_url: "https://storage.example/download" }))
      .mockResolvedValueOnce(new Response(bytes.buffer))
      .mockResolvedValueOnce(response({ session_id: "session", chunk_size_bytes: bytes.length }))
      .mockResolvedValueOnce(response({ index: 0, upload_url: "https://storage.example/upload", headers: [] }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }))
      .mockResolvedValueOnce(response({ stage_id: "session", content }));
    vi.stubGlobal("fetch", fetch);
    const bridge = createWorkspaceTransferBindings(transport());
    const download = await bridge.openDownload({ selection, revision: revision as typeof content.sha256,
      path: "main.m", version: "pinned" }, content, new AbortController().signal);
    const first = await download.next(maximum);
    expect(first).toEqual(bytes.slice(0, maximum));
    expect(await download.next(maximum)).toEqual(Uint8Array.of(7));
    expect(await download.next(maximum)).toBeNull();

    const controller = new AbortController();
    const upload = await bridge.openUpload(content, controller.signal);
    const demand = await upload.demand();
    expect(demand).toEqual({ offset: 0, length: maximum });
    await upload.write(demand.offset, bytes.slice(0, maximum));
    expect(fetch).toHaveBeenCalledTimes(3);
    const last = await upload.demand();
    expect(last).toEqual({ offset: maximum, length: 1 });
    await upload.write(last.offset, bytes.slice(maximum));
    await expect(upload.finish()).resolves.toEqual({ stage_id: "session", content });
    expect(fetch.mock.calls[4][1]).toMatchObject({ method: "PUT", credentials: "omit" });
    expect(new Uint8Array(fetch.mock.calls[4][1].body)).toEqual(bytes);
    expect(decodeStreamedWorkspace(new Uint8Array(fetch.mock.calls[5][1].body))).toEqual({ session_id: "session", chunk_count: 1 });
  });

  it("seals the same ordered transcript as the Rust workspace contract", () => {
    const start = {
      id: new Array(16).fill(3), selection: { root: "/design", excluded_subtrees: [".git", "scratch"] },
      expected_revision: new Array(32).fill(19),
    } as import("../generated/fea-workspace-contracts.js").WorkspacePublicationStart;
    const transcript = new WorkspacePublicationTranscript(start);
    transcript.append({ id: start.id, start: 0, edits: [
      { type: "write", path: "les modèles/a.m", upload: { stage_id: "stg/one",
        content: { size: 1029, sha256: new Array(32).fill(7) as typeof content.sha256 } } },
      { type: "remove", path: "old.m" },
    ] });
    transcript.append({ id: start.id, start: 2, edits: [{ type: "rename", from: "in.m", to: "out.m" }] });
    expect(Buffer.from(transcript.finish().fingerprint).toString("hex"))
      .toBe("a85189605a63ed4d845d0f715e0a216ff68c9296d7948684f2f5c67ec0e49fef");
    const nested = new WorkspacePublicationTranscript({
      ...start, selection: { ...start.selection, excluded_subtrees: ["scratch/cache"] },
    });
    expect(() => nested.append({ id: start.id, start: 0, edits: [
      { type: "rename", from: "in.m", to: "scratch" },
    ] })).toThrow(/shadows an excluded path/);
    nested.append({ id: start.id, start: 0, edits: [
      { type: "rename", from: "in.m", to: "scratch2" },
    ] });
    expect(nested.finish().edit_count).toBe(1);
  });
});
