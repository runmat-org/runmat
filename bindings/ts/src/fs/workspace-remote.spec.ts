import { afterEach, describe, expect, it, vi } from "vitest";
import { createRemoteFsProvider, createRemoteWorkspaceTransport } from "./remote.js";
import { decodeWorkspace, encodeStreamedWorkspace, decodeStreamedWorkspace } from "./workspace-codec.js";
import { streamedWorkspaceSchemas, WorkspacePublicationTranscript, workspaceDigest } from "./workspace-streamed-contracts.js";
import { MAX_WORKSPACE_HOST_PART_BYTES } from "../generated/fea-workspace-contracts.js";
import type { RunMatWorkspaceScratchBacking } from "./provider-types.js";
const revision = new Array(32).fill(1);
afterEach(() => vi.unstubAllGlobals());
describe("remote directory listing", () => {
  it("follows every page of a directory listing", async () => {
    const json = (body: unknown, cursor?: string) => new Response(JSON.stringify(body), {
      headers: { "content-type": "application/json", ...(cursor ? { "x-next-cursor": cursor } : {}) },
    });
    const entry = (name: string) => ({ path: `/src/${name}`, fileName: name, fileType: "file" });
    const fetch = vi.fn()
      .mockResolvedValueOnce(json([entry("a.m"), entry("b.m")], "c1"))
      .mockResolvedValueOnce(json([entry("c.m")]));
    vi.stubGlobal("fetch", fetch);
    const provider = createRemoteFsProvider({ baseUrl: "https://api.example/v1/projects/project", authToken: "token" });
    expect((await provider.readDir("/src")).map(item => item.fileName)).toEqual(["a.m", "b.m", "c.m"]);
    expect(new URL(fetch.mock.calls[1]![0]).searchParams.get("cursor")).toBe("c1");
  });
  it("rejects a listing that repeats its cursor", async () => {
    const page = () => new Response("[]", { headers: { "content-type": "application/json", "x-next-cursor": "same" } });
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async () => page()));
    const provider = createRemoteFsProvider({ baseUrl: "https://api.example/v1/projects/project", authToken: "token" });
    await expect(provider.readDir("/src")).rejects.toThrow("did not advance");
  });
});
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
  it("does not expose retired inline capabilities or infer a selected project", () => {
    const fetch = vi.fn();
    vi.stubGlobal("fetch", fetch);
    const projectId = `proj_${"a".repeat(32)}`;
    const baseUrl = `https://api.example/v1/projects/${projectId}`;
    const provider = createRemoteFsProvider({ baseUrl, authToken: "token" });
    expect(provider.captureWorkspace).toBeUndefined();
    expect(provider.publishWorkspace).toBeUndefined();
    expect(provider.lookupWorkspacePublication).toBeUndefined();
    expect(provider.workspaceTransfer).toBeUndefined();
    const scratch = { retired: new AbortController().signal, open: vi.fn() };
    expect(() => createRemoteFsProvider({ baseUrl, selectedWorkspace: { projectId, scratch } }))
      .toThrow(/selected authenticated project/);
    expect(() => createRemoteFsProvider({ baseUrl, authToken: "token",
      selectedWorkspace: { projectId: `proj_${"b".repeat(32)}`, scratch } }))
      .toThrow(/selected authenticated project/);
    expect(() => createRemoteFsProvider({ baseUrl, authToken: "token", headers: { Cookie: "bypass" },
      selectedWorkspace: { projectId, scratch } })).toThrow(/selected authenticated project/);
    expect(() => createRemoteFsProvider({ baseUrl, authToken: "token",
      selectedWorkspace: { projectId, scratch: undefined! } })).toThrow(/disposable scratch/);
    expect(fetch).not.toHaveBeenCalled();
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
    const differentFinish = streamedWorkspaceSchemas.finish.parse({ ...key.finish, id: Array(16).fill(4) });
    await expect(selected.confirm({ ...key, finish: differentFinish }))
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

  it("revokes pending control and scratch through the original selected provider", async () => {
    const controller = new AbortController();
    let release!: (value: RunMatWorkspaceScratchBacking) => void;
    const open = vi.fn((_signal: AbortSignal) => new Promise<RunMatWorkspaceScratchBacking>(resolve => { release = resolve; }));
    const bridge = createRemoteFsProvider({ ...sealOptions, selectedWorkspace: {
      projectId: sealProject, scratch: { retired: controller.signal, open },
    } }).workspaceTransfer!;
    let reply!: (value: Response) => void;
    let requested!: (signal: AbortSignal) => void;
    const dispatched = new Promise<AbortSignal>(resolve => { requested = resolve; });
    const fetch = vi.fn(async (_url: unknown, init: RequestInit) => {
      requested(init.signal!);
      return new Promise<Response>(resolve => { reply = resolve; });
    });
    vi.stubGlobal("fetch", fetch);
    const signal = new AbortController().signal;
    const assertManifest = expect(bridge.manifest({ selection, cursor: null }, signal)).rejects.toThrow(/retired/);
    const assertScratch = expect(bridge.transactionScratch!.open(signal)).rejects.toThrow(/retired/);
    expect(open).toHaveBeenCalledWith(signal);
    const sentSignal = await dispatched;
    controller.abort(new Error("original workspace retired"));
    expect(sentSignal.aborted).toBe(true);
    reply(response({ type: "missing_root", revision }));
    const close = vi.fn();
    release({ maximumBytes: 1, size: () => 0, readAt: () => 0, writeAt: () => 0, flush() {}, close });
    await assertManifest;
    await assertScratch;
    expect(close).toHaveBeenCalledOnce();
    await expect(bridge.manifest({ selection, cursor: null }, signal)).rejects.toThrow(/retired/);
    expect(fetch).toHaveBeenCalledOnce();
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

  it("captures and publishes through the selected remote filesystem without an inline DTO", async () => {
    const maximum = MAX_WORKSPACE_HOST_PART_BYTES;
    const bytes = new Uint8Array(maximum + 1).fill(7);
    const content = { size: bytes.length, sha256: workspaceDigest(bytes) };
    const manifestRevision = revision as typeof content.sha256;
    const manifest = { revision: manifestRevision, entries: [{ path: "main.m", version: "pinned", content, readonly: false }], next: null };
    const start = streamedWorkspaceSchemas.publicationStart.parse({
      id: Array(16).fill(5), selection, expected_revision: manifestRevision,
    });
    const published = { type: "published", receipt: { id: start.id, revision: Array(32).fill(9) } };
    const fetch = vi.fn()
      .mockResolvedValueOnce(response({ type: "page", page: manifest }))
      .mockResolvedValueOnce(response({ download_url: "https://storage.example/download" }))
      .mockResolvedValueOnce(new Response(bytes.buffer))
      .mockResolvedValueOnce(response({ session_id: "session", chunk_size_bytes: bytes.length }))
      .mockResolvedValueOnce(response({ index: 0, upload_url: "https://storage.example/upload", headers: [] }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }))
      .mockResolvedValueOnce(response({ stage_id: "session", content }))
      .mockResolvedValueOnce(response({ next: 0 }))
      .mockResolvedValueOnce(response({ next: 1 }))
      .mockResolvedValueOnce(response(published))
      .mockResolvedValueOnce(response(published));
    vi.stubGlobal("fetch", fetch);
    const retired = new AbortController();
    const backing = { maximumBytes: bytes.length, size: () => 0, readAt: vi.fn(), writeAt: vi.fn(), flush: vi.fn(), close: vi.fn() };
    const open = vi.fn().mockResolvedValue(backing);
    const options = { ...sealOptions, headers: { "X-Project-Policy": "original" }, selectedWorkspace: {
      projectId: sealProject, scratch: { retired: retired.signal, open },
    } };
    const provider = createRemoteFsProvider(options);
    options.baseUrl = `https://api.example/v1/projects/${otherSealProject}`;
    options.authToken = "stale replacement";
    options.headers["X-Project-Policy"] = "replacement";
    const bridge = provider.workspaceTransfer!;
    expect(bridge.transactionScratch?.retired).toBe(retired.signal);
    const signal = new AbortController().signal;
    expect(await bridge.transactionScratch!.open(signal)).toBe(backing);
    expect(open).toHaveBeenCalledWith(signal);
    await expect(bridge.manifest({ selection, cursor: null }, signal)).resolves.toEqual({ type: "page", page: manifest });
    const read = { selection, revision: manifest.revision, path: "main.m", version: "pinned" };
    const suppliedRead = structuredClone(read);
    const pendingDownload = bridge.openDownload(suppliedRead, content, signal);
    suppliedRead.version = "retargeted";
    const download = await pendingDownload;
    const first = await download.next(maximum);
    expect(first).toEqual(bytes.slice(0, maximum));
    expect(await download.next(maximum)).toEqual(Uint8Array.of(7));
    expect(await download.next(maximum)).toBeNull();

    const upload = await bridge.openUpload(content, signal);
    const demand = await upload.demand();
    expect(demand).toEqual({ offset: 0, length: maximum });
    await upload.write(demand.offset, bytes.slice(0, maximum));
    expect(fetch).toHaveBeenCalledTimes(4);
    const last = await upload.demand();
    expect(last).toEqual({ offset: maximum, length: 1 });
    await upload.write(last.offset, bytes.slice(maximum));
    const staged = await upload.finish();
    expect(staged).toEqual({ stage_id: "session", content });
    const edits = streamedWorkspaceSchemas.append.parse({
      id: start.id, start: 0, edits: [{ type: "write", path: "main.m", upload: staged }],
    });
    const transcript = new WorkspacePublicationTranscript(start);
    transcript.append(edits);
    const finish = transcript.finish();
    await expect(bridge.startPublication(start, signal)).resolves.toEqual({ next: 0 });
    await expect(bridge.appendPublication(edits, signal)).resolves.toEqual({ next: 1 });
    await expect(bridge.finishPublication(finish, signal)).resolves.toEqual(published);
    await expect(bridge.lookupPublication(finish, signal)).resolves.toEqual(published);
    const controls = fetch.mock.calls.filter(([input]) => typeof input === "string");
    expect(controls.map(([url]) => url.split("/workspace/").at(-1))).toEqual([
      "manifest", "content/read", "content/start", "content/chunk", "content/complete",
      "publication/start", "publication/append", "publication/finish", "publication/lookup",
    ]);
    for (const [url, init] of controls) {
      expect(url).toContain(`/projects/${sealProject}/`);
      expect(init).toMatchObject({
        credentials: "omit", redirect: "error", headers: { Authorization: "Bearer project-secret", "X-Project-Policy": "original" },
      });
    }
    const frames = controls.map(([, init]) => decodeStreamedWorkspace(new Uint8Array(init.body)));
    expect(frames[1]).toEqual(read);
    expect(frames[4]).toEqual({ session_id: "session", chunk_count: 1 });
    expect(frames.slice(5)).toEqual([start, edits, finish, finish]);
    expect(fetch.mock.calls[2][1]).toMatchObject({ method: "GET", credentials: "omit" });
    expect(fetch.mock.calls[2][1].headers).toBeUndefined();
    expect(fetch.mock.calls[5][1]).toMatchObject({ method: "PUT", credentials: "omit" });
    expect([...fetch.mock.calls[5][1].headers.entries()]).toEqual([]);
    expect(new Uint8Array(fetch.mock.calls[5][1].body)).toEqual(bytes);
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
