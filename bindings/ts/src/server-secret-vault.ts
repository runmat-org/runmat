import type { SecretHandler, SecretRefusal, SecretReply, SecretRequest } from "./index.js";

/** The RunMat Server account vault as a page secret store. A request goes to
 * `POST {server}/v1/orgs/{orgId}/secret-vault/requests` unchanged; the
 * server's reply is already a `SecretReply`. */
export interface ServerSecretVaultOptions {
  /** RunMat Server base URL, for example `https://api.runmat.com`. */
  readonly server: string;
  readonly orgId: string;
  /** Headers that authenticate the signed-in person, read per request so a
   * refreshed token is used. */
  readonly headers: () => HeadersInit | Promise<HeadersInit>;
  readonly fetch?: typeof fetch;
}

const refusals: Readonly<Record<string, SecretRefusal>> = {
  "secret_vault.not_found": "NotFound",
  "secret_vault.already_exists": "AlreadyExists",
  "secret_vault.invalid_name": "InvalidName",
  "secret_vault.value_too_large": "ValueTooLarge",
  "secret_vault.disabled": "Unavailable",
  "secret_vault.key_provider_unavailable": "Unavailable",
  "secret_vault.deleted": "Unavailable",
};

/** The getSecret refusal for a server `error.code`, or undefined when the code
 * is a host failure. The runtime's `secret_vault_wire::server_refusal` applies
 * the same table. */
export function serverSecretRefusal(code: unknown): SecretRefusal | undefined {
  return typeof code === "string" && Object.prototype.hasOwnProperty.call(refusals, code) ? refusals[code] : undefined;
}

function errorCode(body: unknown): unknown {
  if (body === null || typeof body !== "object") return undefined;
  const error = (body as { error?: unknown }).error;
  return error !== null && typeof error === "object" ? (error as { code?: unknown }).code : undefined;
}

/** Codes are short identifiers; other text is not echoed into errors. */
function boundedCode(code: unknown): string {
  return typeof code === "string" && code.length <= 64 && /^[A-Za-z0-9._-]+$/.test(code) ? code : "unrecognized code";
}

export function createServerSecretHandler(options: ServerSecretVaultOptions): SecretHandler {
  const url = `${options.server.replace(/\/+$/, "")}/v1/orgs/${encodeURIComponent(options.orgId)}/secret-vault/requests`;
  const send = options.fetch ?? globalThis.fetch.bind(globalThis);
  return async (request: SecretRequest, signal: AbortSignal): Promise<SecretReply> => {
    const headers = new Headers(await options.headers());
    headers.set("content-type", "application/json");
    const response = await send(url, { method: "POST", headers, body: JSON.stringify(request), signal, redirect: "error" });
    const text = await response.text();
    let body: unknown = {};
    if (text.length > 0) {
      try {
        body = JSON.parse(text);
      } catch {
        throw new Error(`The RunMat Server returned an invalid secret vault reply (HTTP ${response.status}).`);
      }
    }
    if (response.ok) return body as SecretReply;
    const code = errorCode(body);
    const refusal = serverSecretRefusal(code);
    if (refusal) return { error: refusal };
    throw new Error(`The RunMat Server refused the secret request (HTTP ${response.status}, ${boundedCode(code)}).`);
  };
}
