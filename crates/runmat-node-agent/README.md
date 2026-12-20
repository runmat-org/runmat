# runmat-node-agent

`runmat-node-agent` turns a machine into a RunMat cluster execution node. It is the library behind `runmat cluster join` and `runmat node` in the `runmat` executable: it keeps the node's credentials, reports a signed coarse inventory, validates allocation fencing and local capability policy, launches contained RunMat driver and worker processes, drains, and stops every process it owns on shutdown. It also installs the node as a systemd service on Linux, a LaunchDaemon on macOS or a LocalSystem service on Windows.

This crate is part of RunMat's execution layer; most users want the `runmat` CLI instead. Its API is not stable for outside use.

The agent does not schedule MATLAB tasks and never grants itself work. RunMat Server offers coarse allocation leases; the portable execution driver in `runmat-execution-runner` is the only fine-grained scheduler.

## Join a cluster

On the machine that will run the work, sign in with an account allowed to register machines, then join the cluster:

```bash
runmat cluster join engineering             # run in this terminal
runmat cluster join engineering --service   # install and start a boot service (needs admin rights)
```

For automated provisioning, an administrator issues a short-lived, single-use token with `runmat cluster enroll engineering`, and the machine reads it from stdin so it never appears in process arguments:

```bash
runmat node enroll --token-stdin
runmat node run
```

The node keeps its rotating credential and endpoint identity in a private state directory and never writes the enrollment token to the service definition. `runmat node status` prints the saved identity, `runmat node inventory` prints the capabilities the node advertises, and `runmat node rotate-credential` rotates its credential.

## Operating-system service

Register and install the service under the same OS identity and `--state-directory`. To inspect the plan for an explicitly configured Linux installation before applying it:

```bash
sudo /usr/local/bin/runmat node --server https://api.runmat.com \
  --state-directory /var/lib/runmat/node-agent --runmat /usr/local/bin/runmat \
  service install --dry-run
```

`runmat node service install` validates the configuration, writes a canonical JSON config, installs the boot service and starts it. `--dry-run` and `runmat node service print` print the exact file and command plan without changing the host. The installed service runs `runmat node --node-config <config> run`; the config holds no enrollment token, node credential, workload key or registry credential.

`runmat node service uninstall` stops and removes the service and its config. It keeps the private state directory and credential so the node can be reinstalled with the same identity. Revoke the node in RunMat before deleting that directory.

The services restart on failure. On Linux, the systemd unit enables filesystem and process hardening and grants write access only to `/var/lib/runmat/node-agent`. On Windows, the state directory's inherited ACLs are removed and access is limited to SYSTEM and Administrators.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs, GPUs and clusters. RunMat, CompileCAD and RunPhysics share this execution layer, along with one runtime, matrix and GPU math substrate, and sign-in.

- Product page: https://runmat.com/runtime/parallel
- Docs: https://runmat.com/docs/runtime/execution/remote
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
