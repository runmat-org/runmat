# runmat-fea-admission-native

`runmat-fea-admission-native` lets a RunMat cluster driver run FEA studies under a RunMat Server simulation lease. `NativeFeaAdmission::for_driver` takes the driver's Server URL, organization, driver lease ID, fencing token and credential. As an implementation of the runtime's `FeaRunAdmission` trait, it starts a lease when a dispatched FEA run asks for admission, reports cumulative operation counts on each heartbeat, requests larger grants ahead of need, and maps Server answers to typed denials such as sign-in required, allowance used or lease expired.

This crate is part of RunPhysics's simulation execution; `runmat-execution-runner-native` installs it for cluster drivers. Most users want the `runmat` CLI instead. Its API is not stable for outside use.

Local runs do not use this crate: the runtime admits them offline (`LocalFeaRunAdmission`), with no sign-in or Server connection. The adapter refuses requests that are not dispatched cluster runs. Each admitted run owns a lease thread with its own single-threaded Tokio runtime, so a synchronous FEA root can wait for replies without blocking the caller's async runtime. No personal token, organization discovery or credential file is consulted on this route.

## Part of RunPhysics

RunPhysics runs FEA and multiphysics studies on the same runtime, matrix and GPU math substrate, parallel and distributed execution substrate, and sign-in as RunMat and CompileCAD.

- Product page: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/usage-accounting
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
