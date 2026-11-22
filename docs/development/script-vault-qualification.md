# Use and qualify the native script vault

## Select a macOS vault for one script

Create a dedicated file-based keychain in Keychain Access. Use a canonical
absolute path whose filename is `runmat-script-vault-UUID.keychain-db`, with a
distinct UUID. Keep the file private to your user. The CLI uses the filename's
UUID as the namespace and searches only that keychain. It never selects the
login or default keychain or unlocks a locked keychain.

To add a new entry, pipe nonempty UTF-8 from a trusted input provider into
`runmat script-vault-add Fixture/Key --keychain "$vault" --stdin`, where
`$vault` names the dedicated keychain. The command preserves the bytes it
reads and refuses to replace an existing entry. Do not put a secret value on
the command line.

In an interactive terminal, run a trusted standalone `.m` file:

```sh
runmat run script.m --keychain "$vault" --allow-secret Fixture/Key
```

Repeat `--allow-secret` for each exact case-sensitive name. Approval is for
one invocation and its prepared source and executable. A bare
`getSecret("Fixture/Key")` prints a fixed mask and leaves `ans` unchanged.
Ending it with a semicolon makes a metadata-only check quiet. Assigning
`value = getSecret("Fixture/Key");` reads the value without echo; omitting
that semicolon echoes only the mask. An argument to a semicolon-suppressed
call can also read the value. The resulting value is an ordinary string:
trusted scripts can explicitly print or export it. Do not approve scripts you
do not trust. This route refuses projects, remote or worker options,
diagnostic logging, and structured output.

On macOS, this fixture uses a synthetic in-memory provider through real
foreground CLI approval and selected compilation. It does not open a keychain:

```sh
cargo test --locked --offline -p runmat --lib --no-default-features -- \
  commands::script::vault::foreground::tests::injected_native_vault_requests_only_approved_names_and_emits_console_only \
  --exact
```

A signed native run with a disposable keychain is still required to qualify
the actual Security.framework round trip.

## Qualify the Linux provider

The Linux Secret Service adapter is available only to CLI tests. Stock RunMat
does not select it, expose a Linux vault option, or provision a collection.
Core's foreground approval binds a provider and exact script revision; the
qualification below exercises the provider's connection and lookup boundary.

Run this test on Linux with `/usr/bin/dbus-daemon` and a writable, canonical
`/tmp`:

```sh
cargo test --locked --offline -p runmat --lib --no-default-features -- \
  commands::script::vault::linux::tests::private_bus::selected_linux_vault_uses_only_the_private_encrypted_service \
  --exact --ignored
```

The test starts a disposable daemon on a socket inside a private temporary
directory. It uses synthetic values and does not read the desktop session bus
or activate a service. It checks the selected collection and case-sensitive
name, metadata-only Probe, encrypted OpenSession/GetSecret/Close, and denial
after a different connection acquires the service name.

Before enabling the adapter in a product, the native host must provision or
select a dedicated vault and record its namespace and exact service-assigned
collection path. Queries do not create collections, unlock them, prompt, use
plaintext session negotiation, or fall back to the login or another store.
