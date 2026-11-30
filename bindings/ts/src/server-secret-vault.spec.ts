import { describe, expect, it } from "vitest";
import { createServerSecretHandler, serverSecretRefusal } from "./server-secret-vault.js";

function reply(status: number, body: unknown): Response {
  return new Response(body === undefined ? "" : JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

describe("server secret handler", () => {
  it("forwards the request unchanged with the person's headers", async () => {
    const seen: Array<{ url: string; init: RequestInit }> = [];
    const handler = createServerSecretHandler({
      server: "https://api.example.test/",
      orgId: "org_1",
      headers: async () => ({ authorization: "Bearer token" }),
      fetch: async (url, init) => {
        seen.push({ url: String(url), init: init ?? {} });
        return reply(200, { value: "server-secret" });
      },
    });
    const signal = new AbortController().signal;
    await expect(handler({ op: "read", name: "ApiKey" }, signal)).resolves.toEqual({ value: "server-secret" });
    expect(seen[0].url).toBe("https://api.example.test/v1/orgs/org_1/secret-vault/requests");
    expect(JSON.parse(String(seen[0].init.body))).toEqual({ op: "read", name: "ApiKey" });
    const headers = new Headers(seen[0].init.headers);
    expect(headers.get("authorization")).toBe("Bearer token");
    expect(seen[0].init.signal).toBe(signal);
  });

  it("maps server refusal codes to getSecret refusals", async () => {
    const answers: Array<[number, unknown]> = [
      [404, { error: { code: "secret_vault.not_found", message: "m" } }],
      [409, { error: { code: "secret_vault.already_exists", message: "m" } }],
      [400, { error: { code: "secret_vault.invalid_name", message: "m" } }],
      [413, { error: { code: "secret_vault.value_too_large", message: "m" } }],
      [503, { error: { code: "secret_vault.disabled", message: "m" } }],
      [200, undefined],
    ];
    const handler = createServerSecretHandler({
      server: "https://api.example.test",
      orgId: "org_1",
      headers: () => ({}),
      fetch: async () => { const [status, body] = answers.shift()!; return reply(status, body); },
    });
    const signal = new AbortController().signal;
    const request = { op: "remove", name: "ApiKey" } as const;
    for (const expected of ["NotFound", "AlreadyExists", "InvalidName", "ValueTooLarge", "Unavailable"]) {
      await expect(handler(request, signal)).resolves.toEqual({ error: expected });
    }
    await expect(handler(request, signal)).resolves.toEqual({});
  });

  it("reports other refusals as host failures without echoing text", async () => {
    const handler = createServerSecretHandler({
      server: "https://api.example.test",
      orgId: "org_1",
      headers: () => ({}),
      fetch: async () => reply(401, { error: { code: "<b>secret</b>", message: "value" } }),
    });
    await expect(handler({ op: "list" }, new AbortController().signal)).rejects.toThrow(
      "The RunMat Server refused the secret request (HTTP 401, unrecognized code)."
    );
    expect(serverSecretRefusal("secret_vault.failed")).toBeUndefined();
    expect(serverSecretRefusal("secret_vault.key_provider_unavailable")).toBe("Unavailable");
  });
});
