/** Enforce the immutable manifest length before collecting the response bytes. */
export async function readImmutableFilesystemResponse(response: Response, size: number): Promise<Uint8Array> {
  const chunks: Uint8Array[] = [];
  await consumeImmutableFilesystemResponse(response, size, chunk => { chunks.push(chunk); });
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
  return bytes;
}

/** Feed bounded consumers before collecting an entire immutable file. */
export async function consumeImmutableFilesystemResponse(
  response: Response,
  size: number,
  consume: (chunk: Uint8Array) => void | Promise<void>,
): Promise<void> {
  if (!Number.isSafeInteger(size) || size < 0) throw new Error("Invalid immutable input size");
  if (!response.ok) throw new Error(`Immutable download failed (${response.status})`);
  const declared = response.headers.get("content-length");
  if (declared !== null && Number(declared) !== size) {
    await response.body?.cancel();
    throw new Error("Immutable input length differs from its manifest");
  }
  const reader = response.body?.getReader();
  if (!reader) {
    if (size === 0) return;
    throw new Error("Immutable input length differs from its manifest");
  }
  let complete = false;
  try {
    let length = 0;
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) break;
      length += chunk.value.byteLength;
      if (length > size) throw new Error("Immutable input length differs from its manifest");
      await consume(chunk.value);
    }
    if (length !== size) throw new Error("Immutable input length differs from its manifest");
    complete = true;
  } finally {
    if (!complete) await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
