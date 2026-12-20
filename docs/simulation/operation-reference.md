# Operation reference

This page maps the public command, language, runtime-object, and host-operation surfaces. The typed `.fea` compiler is the source-authoring authority; runtime functions operate on already typed objects and published results.

## Command Line

| Command | Purpose |
| --- | --- |
| `runmat check <file>` | Resolve and type-check one complete source graph without execution |
| `runmat plan <file>` | Print canonical logical phases and the selected study or sweep definition |
| `runmat run <file>` | Realize geometry, mesh, compile, solve, and publish one study or sweep |
| `runmat check <file.fea>` | Shorthand for typed FEA check |
| `runmat run <file.fea>` | Shorthand for typed FEA run |
| `runmat mesh <cad-file>` | Produce a canonical solver mesh plus bound meshing evidence |

FEA root-selection options are `--study <id>` and `--sweep <id>`. `check`, `plan`, and `run` accept `--json`; `run` additionally accepts `--cluster`, `--project`, `--queue`, `--trust-identity`, `--idempotency-key`, `--workers`, and `--detach`.

`runmat mesh --help` is authoritative for direct meshing controls. Principal options are `--source-units`, `--target-size`, `--deviation`, `--element-order tet4|tet10`, `--max-elements`, `--seed`, `--output`, `--evidence`, `--force`, and the same remote placement options.

## `.fea` Declarations

| Declaration | Required core |
| --- | --- |
| `geometry <id> { ... }` | exactly one imported, constructed, or generated source plus typed regions as needed |
| `geometry <id> from geometry.<source> { derive { ... } }` | immutable derived feature graph |
| `mesh <id> on geometry.<id> { tetrahedra { ... } }` | `order`, `target_size`, and `maximum_deviation`; optional `maximum_grading_ratio`, `deterministic_seed`, `cells_across_gap`, `maximum_non_orthogonality`, `refine <name> { on, target_size }` blocks and `boundary_layer <name> { on, first_height, growth, layers }` blocks |
| `material <id> { ... }` | one or more physical capability properties required by its consumers |
| `model <id> { ... }` | assignments, conditions, actions/signals, cases, properties, and composition |
| `study <id> { ... }` | geometry, matching mesh, model, at least one analysis, and optional outputs/inputs/execution |
| `sweep <id> over study.<id> { ... }` | axes with `product|zip`, or explicit cases |
| `execution <id> { ... }` | optional placement/resource/fan-out/cooperative/resilience preferences |

See the [language reference](./language/) for exact syntax and operation signatures.

## Geometry And Meshing In `.m`

| Function | Result |
| --- | --- |
| `geometry.inspect(path)` | immutable facts about source format, topology, metadata, parameters, and properties |
| `geometry.load(path, Name, Value, ...)` | typed `geometry.Asset` |
| `geometry.listRegions(asset)` | selectable region inventory |
| `geometry.meshes(asset)` | render-oriented geometry meshes |
| `meshing.generate(asset, Name, Value, ...)` | validated `meshing.Mesh` with bound evidence |
| `meshing.nodes(meshValue)` | node ids and coordinates |
| `meshing.elements(meshValue)` | typed element topology |
| `meshing.boundaryFaces(meshValue)` | boundary-face topology and provenance |
| `meshing.regions(meshValue)` | physical mesh-region inventory |
| `meshing.quality(meshValue)` | per-element and summary quality measures |
| `meshing.evidence(meshValue)` | request, stage, invariant, resource, and provenance evidence |
| `meshing.save(meshValue, meshPath, evidencePath)` | atomically save the jointly validated pair |
| `meshing.load(meshPath, evidencePath)` | load and jointly validate a saved pair |
| `mesh(assetOrMesh, Name, Value, ...)` | display geometry or a solver mesh; numeric `mesh(X,Y,Z)` is unchanged |

Geometry/mesh display options affect rendering only; they do not alter exact geometry or canonical solver-mesh identity.

## Result Access In `.m`

| Function | Contract |
| --- | --- |
| `fea.results(runOrRunId, Name, Value, ...)` | load typed result metadata and selected descriptors from a result object or persisted run id |
| `fea.field(resultsOrRun, selector, sample)` | select one typed field or authored output at an optional typed independent-domain sample |
| `fea.fieldPage(field, start, count)` | load a bounded one-based page, at most 4096 logical values |
| `plot(field, Name, Value, ...)` | render a selected field using the runtime's ordinary plotting dispatch |
| `mesh(runOrResultsOrField, Name, Value, ...)` | display the exact solver mesh carried by FEA result context |
| `fea.compare(baselineRunId, candidateRunId)` | compare persisted runs |
| `fea.trends(Name, Value, ...)` | query bounded result trends |

Selectors are typed objects such as `fea.OutputField.named("von_mises")`, structural field selectors, and independent-domain values such as `fea.Frequency.hertz(120)` or `fea.Time.seconds(0.0122)`. A transient state can also be selected by its one-based position in time order: `fea.field(results, fea.StructuralField.displacement(), 123)`. A time selects the retained state within one part in 10^9 of the run's time span, and the returned field reports that state's exact time in `sample`; read its values with `fea.fieldPage`. Field choice belongs to `fea.field`; it is not a string option to `plot`.

## Programmatic Typed Objects

The `fea` namespace also exposes typed constructors for materials, assignments, constraints, signals, excitations, sequences, accuracy policies, sampling/storage policies, and result selectors. They are useful when `.m` code creates an in-memory study object. `fea.validate` and `fea.plan` accept typed `fea.Study` or `fea.Sweep` values. `fea.run` accepts those values and also a `.fea` path: on a host with a native study runner, such as the CLI, `fea.run("study.fea")` runs the file the way `runmat run study.fea` does and returns its result. The file must have one runnable study or sweep, and `fea.run` does not override its inputs. Use the CLI/source compiler to execute a `.fea` module graph.

Introspection and completion are generated from builtin descriptors, so the active runtime remains the signature authority for the full constructor inventory.

## Host Operations

Host integrations use versioned operation envelopes. The main object-oriented operations are:

| Operation | Purpose |
| --- | --- |
| `fea.validate_study/v1` | validate an in-memory study |
| `fea.plan_study/v1` | plan an in-memory study |
| `fea.run_study/v1` | execute an in-memory study through the configured runtime provider |
| `fea.validate_study_sweep/v1` | validate an in-memory sweep |
| `fea.plan_study_sweep/v1` | plan an in-memory sweep |
| `fea.run_study_sweep/v1` | execute an in-memory sweep |
| `fea.results/v1` | query persisted result metadata |
| `fea.results_compare/v1` | compare persisted results |
| `fea.trends/v1` | query result trends |
| `fea.results_probe/v1` | read one result field at picked elements or nodes ([not yet in the current release](pending:results.probe-extrema)) |
| `fea.results_extrema/v1` | find the smallest and largest stored value of one result field ([not yet in the current release](pending:results.probe-extrema)) |

### Probe and extrema

`fea.results_probe` and `fea.results_extrema` read one field of a saved run. A result viewer uses them for a picked value and for a minimum and maximum readout. Both name the run's solver mesh with `solver_mesh_artifact_path`, the path in the study run data, because the saved run record does not name its mesh yet. The field is optional in the request shape; a request without it is refused with `RM.FEA.RESULTS_PROBE.MESH_REQUIRED` (or `RM.FEA.RESULTS_EXTREMA.MESH_REQUIRED`). Element and node numbers are zero-based indices into that mesh's volume elements and nodes; the element index is the one a field scene's picked triangle carries. Positions are undeformed reference positions in metres.

A probe location is `{ "element": e, "point_m": [x, y, z] }` or `{ "node": n }`. `at` takes one location or a list:

```json
{
  "run_id": "run_1765500000000_3",
  "field_id": "structural.displacement",
  "solver_mesh_artifact_path": "<solver mesh path from the study run data>",
  "component": "magnitude",
  "at": [
    { "element": 412, "point_m": [0.12, 0.004, 0.03] },
    { "node": 97 }
  ]
}
```

The probe evaluates a nodal field at a point with the element's shape functions: Tet4 elements use barycentric coordinates, and Tet10 elements use their quadratic shape functions. The point's natural coordinates come from the element's own geometric map, which the probe inverts exactly for a straight-sided element and by Newton iteration for a curved one. An element field returns the element's value. An integration-point field returns the mean of the element's integration-point values, with `interpolation` set to `integration_point_mean` and `integration_point_count` giving the number of points. A complex field returns the modulus of each interpolated component.

The probe accepts a point within a small tolerance of its element: 10^-6 of the element's longest edge plus the rounding of single-precision coordinates at the element's position. A pick on a boundary face therefore passes. The probe evaluates such a point at the closest point of the element and reports `distance_to_element_m`. A point farther away is refused with `RM.FEA.RESULTS_PROBE.OUTSIDE_ELEMENT`, whose `context` carries `distance_to_element_m` and `tolerance_m`.

A single location returns one value or one error envelope. A list returns `{ "values": [...] }` with one slot per location, in request order. Each slot is either a probe value or `{ "error": <error envelope> }`, so one refused location does not fail the others. Errors that apply to the whole request, such as an unknown run, field or component, fail the whole request.

`component` takes a name from the observation component vocabulary (`magnitude`, `x`, `y`, `z`, `von_mises`, `maximum_principal`, `minimum_principal`, `trace`, `hydrostatic`, and `all` for the three components of a vector) or an integer index into the field's stored components, in descriptor order. A vector field defaults to `magnitude` and a symmetric stress or strain tensor to `von_mises`; a scalar field ignores `component`. A component that does not apply to the field's value shape is refused with `COMPONENT_INVALID`. `mode` selects one mode of a per-mode field.

`fea.results_extrema` takes the same `run_id`, `field_id`, `solver_mesh_artifact_path`, `component` and `mode`, and an optional `region`. It reads every stored node, element or integration-point value, so display smoothing cannot hide a peak. `count` is the number of values compared. `min` and `max` each give the value and its node, or its element (and integration point), with `position_m`: the node position or the element's corner centroid. `region` is a canonical analysis selection id (`persistent-entity:sha256:...`), the id a field scene's regions carry. A solid region keeps its elements and their nodes. A boundary region keeps its faces' nodes and the elements next to those faces.

Error codes start with `RM.FEA.RESULTS_PROBE.` or `RM.FEA.RESULTS_EXTREMA.`. Codes include `RUN_NOT_FOUND`, `FIELD_NOT_FOUND`, `SAMPLE_REQUIRED`, `MESH_REQUIRED`, `MESH_UNAVAILABLE`, `MESH_MISMATCH`, `COMPONENT_REQUIRED`, `COMPONENT_INVALID`, `LOCATION_UNSUPPORTED`, `ELEMENT_OUT_OF_RANGE`, `NODE_OUT_OF_RANGE`, `OUTSIDE_ELEMENT`, `REGION_INVALID` and `REGION_NOT_FOUND`. The TypeScript contracts are `FeaResultsProbeRequest`, `FeaResultsProbeData`, `FeaResultsExtremaRequest` and `FeaResultsExtremaData` in the generated FEA analysis contracts.

Typed `.fea` source checking and native root execution use their public source/result contracts directly rather than serializing an authoring document through these object operations.

## Identity And Errors

Source/module revision, exact geometry, mesh request, compiled properties, procedure workloads, generated inputs, outputs, and execution artifacts each have separate canonical identities. Physical paths, process ids, worker ids, queue names, retry attempts, and timings do not enter the placement-neutral study identity.

Errors are structured by phase and stable code. Syntax/type/topology/model errors are distinct from unavailable capabilities, exact-geometry admission, meshing quality/budget failures, scheduler failures, numerical failures, cancelled work, and result-publication or reconstruction failures. Callers should branch on the stable code/status and present the accompanying message and source span or evidence witness.

## Read next

- [Geometry features and AP242](./language/reference/geometry-features-and-ap242.md)
- [Constraints, loads and interfaces](./language/reference/constraints-loads-and-interfaces.md)
