import { Encoder } from "cbor-x";
import { MAX_WORKSPACE_PUBLICATION_BYTES } from "../generated/fea-workspace-contracts.js";

// Standard maps and byte strings. JS typed-array extension tags cannot be
// consumed by Serde's internally tagged enum content deserializer.
const codec = new Encoder({ useRecords: false, tagUint8Array: false });
export const encodeWorkspace = (value: unknown): Uint8Array => codec.encode(value);
export const decodeWorkspace = (bytes: Uint8Array): unknown => codec.decode(bytes);

const streamedCodec = new Encoder({ useRecords: false, tagUint8Array: false });
// cbor-x normally writes large JS numbers as floating point. Rust's wire
// integers require CBOR integer major types, even above the uint32 range.
function integerFrames(value: unknown): unknown {
  if (typeof value === "number" && Number.isSafeInteger(value) && value > 0xffff_ffff) return BigInt(value);
  if (Array.isArray(value)) return value.map(integerFrames);
  if (value instanceof Uint8Array) return value;
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value)
    .map(([key, item]) => [key, integerFrames(item)]));
  return value;
}
export const encodeStreamedWorkspace = (value: unknown): Uint8Array => streamedCodec.encode(integerFrames(value));

// Keep uint64s exact on decode until their representability as SDK numbers
// is known. Never let a rounded length pass the content identity checks.
function safeStreamedIntegers(value: unknown): unknown {
  if (typeof value === "bigint") {
    const number = Number(value);
    if (!Number.isSafeInteger(number)) throw new Error("Workspace integer exceeds the SDK's supported range");
    return number;
  }
  if (Array.isArray(value)) return value.map(safeStreamedIntegers);
  if (value instanceof Uint8Array) return value;
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value)
    .map(([key, item]) => [key, safeStreamedIntegers(item)]));
  return value;
}
export const decodeStreamedWorkspace = (bytes: Uint8Array): unknown =>
  safeStreamedIntegers(streamedCodec.decode(bytes));

/** Enforce the wire budget while reading, before allocating the final payload. */
export async function readWorkspaceResponse(
  response: Response, limit = 2 * MAX_WORKSPACE_PUBLICATION_BYTES + 8 * 1024 * 1024
): Promise<Uint8Array> {
  const declared = Number(response.headers.get("content-length"));
  if (Number.isFinite(declared) && declared > limit) {
    await response.body?.cancel();
    throw new Error("Workspace response exceeds byte budget");
  }
  if (!response.body) return new Uint8Array();
  const reader = response.body.getReader();
  let complete = false;
  try {
    let size = 0;
    const chunks: Uint8Array[] = [];
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) break;
      size += chunk.value.byteLength;
      if (size > limit) throw new Error("Workspace response exceeds byte budget");
      chunks.push(chunk.value);
    }
    const bytes = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
    complete = true;
    return bytes;
  } finally {
    if (!complete) await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
