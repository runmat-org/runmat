import { sha256 } from "@noble/hashes/sha2.js";
import { z } from "zod";
import {
  MAX_WORKSPACE_CONTENT_CHUNK_BYTES, MAX_WORKSPACE_PAGE_ENTRIES, MAX_WORKSPACE_SCOPE_EXCLUSIONS,
  MAX_WORKSPACE_TRANSFER_PATH_BYTES, MAX_WORKSPACE_TRANSFER_TOKEN_BYTES,
  type WorkspaceContentDigest, type WorkspaceContentIdentity, type WorkspaceContentReadGrant,
  type WorkspaceContentUploadSession, type WorkspaceContentUploadTarget, type WorkspaceDraftAuthority, type WorkspaceManifestOutcome,
  type WorkspacePublicationAttempt, type WorkspacePublicationAttemptAction, type WorkspacePublicationAttemptStatus,
  type WorkspacePublicationAppend, type WorkspacePublicationFinish, type WorkspacePublicationStart
} from "../generated/fea-workspace-contracts.js";
import { workspaceRevisionSchema } from "./workspace-contracts.js";

const text = new TextEncoder();
const bytesToText = new TextDecoder("utf-8", { ignoreBOM: true });
const canonicalString = (value: string, max: number): boolean => {
  const bytes = text.encode(value);
  return bytes.length <= max && bytesToText.decode(bytes) === value && !/\p{Cc}/u.test(value);
};
const relative = z.string().refine(value => canonicalString(value, MAX_WORKSPACE_TRANSFER_PATH_BYTES)
  && !/[\\:]/.test(value) && !/%(?:00|2[eEfF]|5[cC])/.test(value)
  && value.split("/").every(part => part !== "" && part !== "." && part !== ".."), "Invalid relative workspace path");
const root = z.string().refine(value => value === "/" || (value.startsWith("/")
  && canonicalString(value, MAX_WORKSPACE_TRANSFER_PATH_BYTES) && relative.safeParse(value.slice(1)).success),
"Invalid workspace root");
const token = z.string().min(1).refine(value => canonicalString(value, MAX_WORKSPACE_TRANSFER_TOKEN_BYTES), "Invalid workspace token");
const byte = z.number().int().min(0).max(255);
const id = z.tuple([byte, byte, byte, byte, byte, byte, byte, byte, byte, byte, byte, byte, byte, byte, byte, byte]);
const revision = workspaceRevisionSchema;
const nonzeroDigest = revision.refine(value => value.some(byte => byte !== 0), "Invalid workspace attempt digest");
const safeSize = z.number().int().nonnegative().safe();
const scope = z.object({ root, excluded_subtrees: z.array(relative).max(MAX_WORKSPACE_SCOPE_EXCLUSIONS) }).strict();
const publicationStart = z.object({ id, selection: scope, expected_revision: revision }).strict() satisfies z.ZodType<WorkspacePublicationStart>;
const publicationFinish = z.object({ id, edit_count: safeSize, fingerprint: revision }).strict() satisfies z.ZodType<WorkspacePublicationFinish>;
const workspaceContentSchema = z.object({ size: safeSize, sha256: revision }).strict() satisfies z.ZodType<WorkspaceContentIdentity>;
const staged = z.object({ stage_id: token, content: workspaceContentSchema }).strict();
const cursor = z.object({ revision, token }).strict();
const entry = z.object({ path: relative, version: token, content: workspaceContentSchema, readonly: z.boolean() }).strict();
const maxChunk = z.number().int().min(1).max(MAX_WORKSPACE_CONTENT_CHUNK_BYTES);
const edit = z.discriminatedUnion("type", [
  z.object({ type: z.literal("write"), path: relative, upload: staged }).strict(),
  z.object({ type: z.literal("remove"), path: relative }).strict(),
  z.object({ type: z.literal("rename"), from: relative, to: relative }).strict(),
]);
export const streamedWorkspaceSchemas = {
  draftAuthority: z.object({
    project_id: z.string().regex(/^proj_[0-9a-f]{32}$/),
    identity: revision.refine(value => value.some(byte => byte !== 0), "Invalid workspace draft authority"),
  }).strict() satisfies z.ZodType<WorkspaceDraftAuthority>,
  scope,
  content: workspaceContentSchema,
  staged,
  maxChunk,
  manifestRequest: z.object({ selection: scope, cursor: cursor.nullable() }).strict(),
  manifestOutcome: z.discriminatedUnion("type", [
    z.object({ type: z.literal("page"),
      page: z.object({ revision, entries: z.array(entry).max(MAX_WORKSPACE_PAGE_ENTRIES), next: cursor.nullable() }).strict() }).strict(),
    z.object({ type: z.literal("conflict"), current: revision }).strict(),
    z.object({ type: z.literal("missing_root"), revision }).strict(),
  ]) satisfies z.ZodType<WorkspaceManifestOutcome>,
  read: z.object({ selection: scope, revision, path: relative, version: token }).strict(),
  grant: z.object({ download_url: z.string().url().nullable() }).strict() satisfies z.ZodType<WorkspaceContentReadGrant>,
  uploadStart: z.object({ content: workspaceContentSchema, max_chunk_bytes: maxChunk }).strict(),
  uploadSession: z.object({ session_id: token, chunk_size_bytes: maxChunk }).strict() satisfies z.ZodType<WorkspaceContentUploadSession>,
  target: z.object({ index: safeSize, upload_url: z.string().url(),
    headers: z.array(z.object({ name: z.string().min(1).max(128), value: z.string().max(8192) }).strict()).max(32),
  }).strict() satisfies z.ZodType<WorkspaceContentUploadTarget>,
  uploadComplete: z.object({ session_id: token, chunk_count: safeSize }).strict(),
  abort: z.object({ session_id: token }).strict(),
  publicationStart,
  publicationAttempt: z.object({ start: publicationStart, authority: nonzeroDigest, draft_digest: nonzeroDigest }).strict() satisfies z.ZodType<WorkspacePublicationAttempt>,
  publicationAttemptAction: z.enum(["bind", "status", "abort"]) satisfies z.ZodType<WorkspacePublicationAttemptAction>,
  publicationAttemptStatus: z.discriminatedUnion("type", [
    z.object({ type: z.literal("open") }).strict(),
    z.object({ type: z.literal("aborted") }).strict(),
    z.object({ type: z.literal("indeterminate") }).strict(),
  ]) satisfies z.ZodType<WorkspacePublicationAttemptStatus>,
  append: z.object({ id, start: safeSize, edits: z.array(edit).min(1).max(MAX_WORKSPACE_PAGE_ENTRIES) }).strict() satisfies z.ZodType<WorkspacePublicationAppend>,
  ack: z.object({ next: safeSize }).strict(),
  finish: publicationFinish,
  sealedCommitKey: z.object({
    authority: revision.refine(value => value.some(byte => byte !== 0), "Invalid workspace seal authority"),
    logical: scope,
    start: publicationStart,
    finish: publicationFinish,
  }).strict().refine(({ start, finish }) =>
    equalBytes(start.id, finish.id) && finish.edit_count > 0, "Workspace seal differs from the original publication"),
  sealRetained: z.null(),
  sealConfirmed: z.boolean(),
};

export function excludes(selection: { excluded_subtrees: readonly string[] }, path: string): boolean {
  return selection.excluded_subtrees.some(excluded => path === excluded || path.startsWith(`${excluded}/`));
}

function permitsFileWrite(selection: { excluded_subtrees: readonly string[] }, path: string): boolean {
  return !excludes(selection, path) && !selection.excluded_subtrees.some(excluded => excluded.startsWith(`${path}/`));
}

export function equalBytes(left: ArrayLike<number>, right: ArrayLike<number>): boolean {
  return left.length === right.length && Array.from(left).every((value, index) => value === right[index]);
}

export function utf8Order(left: string, right: string): number {
  const a = text.encode(left);
  const b = text.encode(right);
  for (let index = 0; index < Math.min(a.length, b.length); index++) {
    if (a[index] !== b[index]) return a[index]! - b[index]!;
  }
  return a.length - b.length;
}

export class WorkspaceContentVerifier {
  private seen = 0;
  private readonly hash = sha256.create();
  constructor(private readonly expected: WorkspaceContentIdentity) { }

  update(bytes: Uint8Array): void {
    if (bytes.byteLength > this.expected.size - this.seen) throw new Error("Workspace file length exceeds its manifest");
    this.seen += bytes.byteLength;
    this.hash.update(bytes);
  }

  finish(): void {
    if (this.seen !== this.expected.size) throw new Error("Workspace file length differs from its manifest");
    if (!equalBytes(this.hash.digest(), this.expected.sha256)) throw new Error("Workspace file SHA-256 differs from its manifest");
  }
}

export function workspaceDigest(bytes: Uint8Array): WorkspaceContentDigest {
  return revision.parse(Array.from(sha256(bytes)));
}

/** Computes the server's publication identity without retaining edit pages. */
export class WorkspacePublicationTranscript {
  private readonly header: WorkspacePublicationStart;
  private readonly hash = sha256.create();
  private count = 0;
  private finished = false;

  constructor(start: WorkspacePublicationStart) {
    this.header = streamedWorkspaceSchemas.publicationStart.parse(start);
    this.hash.update(text.encode("runmat-workspace-publication-v2\0"));
    this.hash.update(Uint8Array.from(this.header.id));
    this.hashString(this.header.selection.root);
    this.hashNumber(this.header.selection.excluded_subtrees.length);
    for (const path of this.header.selection.excluded_subtrees) this.hashString(path);
    this.hash.update(Uint8Array.from(this.header.expected_revision));
  }

  append(value: WorkspacePublicationAppend): void {
    const page = streamedWorkspaceSchemas.append.parse(value);
    const next = this.count + page.edits.length;
    if (this.finished || page.start !== this.count || !equalBytes(this.header.id, page.id) || !Number.isSafeInteger(next)) {
      throw new Error("Workspace publication page is out of order");
    }
    for (const edit of page.edits) {
      const scope = this.header.selection;
      const allowed = edit.type === "rename" ? !excludes(scope, edit.from) && permitsFileWrite(scope, edit.to)
        : edit.type === "write" ? permitsFileWrite(scope, edit.path)
        : !excludes(scope, edit.path);
      if (!allowed) throw new Error("Workspace edit targets or shadows an excluded path");
    }
    for (const edit of page.edits) {
      switch (edit.type) {
        case "write":
          this.hash.update(Uint8Array.of(1));
          this.hashString(edit.path);
          this.hashString(edit.upload.stage_id);
          this.hashNumber(edit.upload.content.size);
          this.hash.update(Uint8Array.from(edit.upload.content.sha256));
          break;
        case "remove":
          this.hash.update(Uint8Array.of(2));
          this.hashString(edit.path);
          break;
        case "rename":
          this.hash.update(Uint8Array.of(3));
          this.hashString(edit.from);
          this.hashString(edit.to);
          break;
      }
    }
    this.count = next;
  }

  finish(): WorkspacePublicationFinish {
    if (this.finished) throw new Error("Workspace publication transcript is already sealed");
    this.finished = true;
    this.hash.update(Uint8Array.of(0));
    this.hashNumber(this.count);
    return { id: [...this.header.id], edit_count: this.count, fingerprint: revision.parse(Array.from(this.hash.digest())) };
  }

  private hashString(value: string): void {
    const bytes = text.encode(value);
    this.hashNumber(bytes.length);
    this.hash.update(bytes);
  }

  private hashNumber(value: number): void {
    const encoded = new Uint8Array(8);
    new DataView(encoded.buffer).setBigUint64(0, BigInt(value));
    this.hash.update(encoded);
  }
}
