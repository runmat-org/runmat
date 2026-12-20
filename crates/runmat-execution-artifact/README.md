# runmat-execution-artifact

`runmat-execution-artifact` builds and reads the self-contained bundles that carry a RunMat program to the machine that runs it. A bundle holds either a frozen project (its sources as content-addressed logical objects) or an exact compiled code closure, plus the package graph, program revision, object digests and project runtime policy. Native and browser workers verify a bundle and run it without resolving packages or touching the submitter's filesystem.

This crate is part of RunMat's execution layer; most users want the `runmat` CLI instead. Its API is not stable for outside use.

The crate consumes an already frozen package graph. It does not resolve packages, schedule work, execute programs, authorize tenants or expose physical paths.

## Bundles

Schema-v6 bundles carry the frozen-project handoff with its storage paths rebound to canonical logical source objects, or an exact compiled code closure. A native or browser worker validates the graph, source catalog, program revision, object digests, callable inventory and project runtime policy before rebasing that handoff onto a private, host-owned copy. Workers never resolve package locators, fetch Git, project or registry sources, or receive package credentials.

## Project runtime policy

`BundleManifest.project_runtime_policy` names one optional, digest-bound `ProjectRuntimePolicy` object. It is optional only for local, non-cluster bundles. Cluster producers and receivers require it and capture and decode the config crate's typed `ClusterRuntimePolicy` losslessly before execution. Workers never fall back to their own working directory or the submitter's user settings.

The object has schema version 1, media type `application/vnd.runmat.project-runtime-policy+json`, a digest-derived `project-runtime-policy/<digest>` logical name and a 64 KiB maximum. JSON object keys are ordered canonically at every level; arrays keep their order. The typed decoder must re-encode to the exact original bytes, which rejects ignored fields and defaults that would change the captured settings. Collector, logging, product-telemetry and header settings are excluded; worker OpenTelemetry stays under administrator and process control. Portable environment snapshots also reject OpenTelemetry environment overrides and headers.

The descriptor is part of the bundle identity and the canonical manifest archive. The exact object inventory rejects missing, extra, substituted or duplicate policy objects. The reader checks the descriptor's size, media type and name before reading policy bytes. Selecting a unit from an admitted parent bundle keeps the parent's policy object; fresh compiled-unit constructors require the producer to attach one. The schema-v6 manifest rejects schema-v5 bytes. Archive framing is unchanged.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs, GPUs and clusters. RunMat, CompileCAD and RunPhysics share this execution layer, along with one runtime, matrix and GPU math substrate, and sign-in.

- Product page: https://runmat.com/runtime/parallel
- Docs: https://runmat.com/docs/runtime/execution/remote
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
