# Qualify the Linux script vault

The Linux Secret Service adapter is available only to CLI tests. Stock RunMat
does not select it, expose a Linux vault option, or provision a collection.
Core's foreground approval binds a provider and exact script revision; the
qualification below exercises the provider's connection and lookup boundary.

Run this test on Linux with `/usr/bin/dbus-daemon` and a writable, canonical
`/tmp`:

```sh
cargo test --locked --offline -p runmat --bin runmat --no-default-features -- \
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
