# runmat-server-client

`runmat-server-client` is the Rust client the `runmat` CLI and native hosts use to talk to RunMat Server. It includes a client generated at build time from the public OpenAPI description (`openapi/runmat-public.yaml`, via progenitor), sign-in and token refresh with credentials kept in the OS keyring or a file, organization and project selection, cluster name resolution and remote-execution trust evidence, package registry and publication clients, project snapshot restore, account secret-vault routes, and the simulation usage-lease transport with retry during brief Server outages.

This crate is part of RunMat's account and remote-execution layer; most users want the `runmat` CLI instead. Its API follows RunMat Server and is not stable for outside use.

## Part of RunMat

RunMat runs MATLAB-syntax code on your computer, in the browser and on clusters coordinated by RunMat Server. RunMat, CompileCAD and RunPhysics share one sign-in, runtime and execution substrate.

- Product page: https://runmat.com
- Remote execution docs: https://runmat.com/docs/runtime/execution/remote
- Remote projects docs: https://runmat.com/docs/runtime/getting-started/cli#remote-projects
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
