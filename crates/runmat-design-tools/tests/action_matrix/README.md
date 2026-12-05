# Action matrix

The action matrix runs every catalog command on every entity of the example designs and
records each cell as a pass or as a failure with a cause. It runs headless on OCCT through
`commands::run`, the dispatcher the Desktop, the agent's design tools and `runmat design run`
share. `baseline.json` holds the counts and every cell's outcome. `SUMMARY.md` is the readable
version of the same data.

## What a cell is

A cell is one command on one entity of one design:

- **Designs:** each `.part` and `.assembly` in the drone project, the simulation examples
  (`runmat-cad/wasm/tests/sim/*`), the part-kind, showcase and hand-built fixtures, and the
  disc cam. The two whole-drone assemblies (`drone.assembly`, `drone_folded.assembly`) run only
  with `RUNMAT_ACTION_MATRIX_HEAVY=1`, because each of their cells rebuilds every drone part
  twice and takes over two minutes. The arm, gimbal and motor-station sub-assemblies always run.
- **Entities:** faces, edges, vertices and bodies (by the reference text the canvas sends),
  sketches and sketch entities for parts, and components and mates for assemblies. Faces, edges
  and vertices drawn without a reference cannot be picked; the summary counts them as unnamed.
- **Commands:** every catalog command the editor offers that accepts the entity kind, through a
  selection field, its enablement rule or the kind's right-click menu. Commands that run only on
  the Desktop canvas (views, modes, agent prompts) are left out. Evaluate, report and export
  commands that take no selection run once per design, as `file` cells.
- **Values:** the entity fills each selection field that accepts it, and the first row of a
  list of picks that takes it. A required body field takes the entity's own body. A required
  text field with no default takes its placeholder, the example a person would type. A list
  starts with its minimum number of rows at the item's default. Every other field takes its
  default; a choice without a default takes its first option. Each other option of a `type`
  choice adds a variant cell, such as `part.fillet[type=face]`.
- **Open sketch:** a sketch tool on a sketch entity runs in that entity's sketch. On a model
  face, edge or vertex it runs in the design's last sketch, which comes after the most
  features.

After a successful edit, the matrix rebuilds the edited design and compares it with the design
as checked in.

| Cause | Meaning |
|---|---|
| `pass` | The command answered, and the edited design rebuilt with no new errors and passed the volume check. |
| `not_offered` | No field of the form takes the entity in this variant (an edge for an axis of type Cylindrical face, a vertex for a distance chamfer), or the editor greys the command out on this design because its enablement needs a facet the design lacks (a sheet metal command on a part with no sheet metal). The editor never offers the pick, so this is a correct refusal, decided from the catalog and the design; the cell isn't run. |
| `refused` | The command refused the input. The reason gives its message, for example a missing pick or a value out of range. |
| `kernel_error` | OCCT failed to build the new feature, or a kernel analysis failed. The reason gives OCCT's message. |
| `feature_error` | The edit was written, then a feature failed to resolve or build for a non-kernel reason, such as a reference that no longer resolves. |
| `invalid_result` | The edit rebuilt, but the result is wrong: the text no longer compiles, a body is invalid or disconnected, or the volume did not change or moved the wrong way. Holes and shells must reduce volume. Fillets, chamfers and drafts must change it. |
| `missing_handler` | No handler runs the command. The command is in the gap ledger, the catalog marks it unavailable, or a dispatcher fell through. |
| `panic`, `timeout`, `crash` | A bug in every case. Each cell runs in a worker process, so one of these costs one cell and the run continues. |

## Run it

The test needs the `occt` feature. Run cargo on a build machine, never on a laptop:

```sh
# CI sample: three of the full run's cells per command × kind.
cargo test -p runmat-design-tools --features occt --test action_matrix -- --nocapture

# Full run (nightly; the baseline's cells): up to 12 entities per design × command × kind.
RUNMAT_ACTION_MATRIX=full cargo test --release -p runmat-design-tools --features occt --test action_matrix -- --nocapture

# Every cell, in four shards on four machines (report only for cells outside the baseline).
RUNMAT_ACTION_MATRIX=all RUNMAT_ACTION_MATRIX_SHARD=0/4 cargo test --release -p runmat-design-tools --features occt --test action_matrix -- --nocapture

# Cells whose id contains a string; no ratchet. Use this while fixing a command. With
# RUNMAT_ACTION_MATRIX=full it keeps to the full run's cells.
RUNMAT_ACTION_MATRIX_ONLY='|part.fillet|edge|' cargo test -p runmat-design-tools --features occt --test action_matrix -- --nocapture
```

Each run writes every outcome to `target/tmp/action-matrix/results.jsonl`, with one JSON line
per cell holding its id, cause, reason and time. Each worker's stderr is in the same folder.

| Variable | Effect |
|---|---|
| `RUNMAT_ACTION_MATRIX=full` | Runs the full run's cells: up to `RUNMAT_ACTION_MATRIX_CAP` entities (default 12) per design × command × kind. `all` runs every cell. Without it, the test runs the CI sample. |
| `RUNMAT_ACTION_MATRIX_SAMPLE=n` | Sets the CI sample to `n` of the full run's cells per command × kind. The default is 3. All picks use a stable hash of the cell ids. |
| `RUNMAT_ACTION_MATRIX_HEAVY=1` | Adds the two whole-drone assemblies. Their cells are not in the baseline. |
| `RUNMAT_ACTION_MATRIX_SHARD=i/n` | Runs shard `i` of `n`. Shards are stable across machines. |
| `RUNMAT_ACTION_MATRIX_JOBS=n` | Sets the number of worker processes. The default is the CPU count, up to 16. |
| `RUNMAT_ACTION_MATRIX_TIMEOUT=s` | Sets the per-cell time limit in seconds. The default is 120. |
| `RUNMAT_ACTION_MATRIX_ONLY=a;b` | Runs only the cells whose id contains `a` or `b` (any number of `;`-separated substrings). No ratchet. |
| `RUNMAT_ACTION_MATRIX_BLESS=1` | Writes `baseline.json` and `SUMMARY.md` from this run. |

## The ratchet and blessing

The test fails when:

- a cell fails that passes in the baseline, or a failing cell turns into a panic, timeout or
  crash. The baseline comes from a release build, so outside a full run a new timeout is
  printed as a warning instead: a debug build under load can run a slow cell past the limit;
- a cell that fails in the baseline now passes, because the baseline is stale and that cell
  would not be protected;
- a cell is missing from the baseline, because the catalog or the example designs changed; or
- on a full run, any command × kind has fewer passing cells than the baseline.

After you fix commands, bless the baseline in the same commit:

```sh
RUNMAT_ACTION_MATRIX=full RUNMAT_ACTION_MATRIX_BLESS=1 cargo test --release -p runmat-design-tools --features occt --test action_matrix -- --nocapture
```

A full bless rewrites the baseline from the run. A bless without `full`, or with
`RUNMAT_ACTION_MATRIX_ONLY`, updates only the cells it ran. After fixing one command, bless
its cells with `RUNMAT_ACTION_MATRIX=full RUNMAT_ACTION_MATRIX_ONLY='|<command>|'`. Review the `baseline.json` diff before committing.

`outcomes` in `baseline.json` has one string per design × command × kind, with one letter per
entity in the design's entity order: `.` pass, `-` not offered, `r` refused, `k` kernel error, `f` feature
error, `i` invalid result, `m` missing handler, `P` panic, `T` timeout, `C` crash and `?` not
run. In the diff, a `.` that becomes another letter is a cell that stopped working.

When the catalog or the example designs change, cells are added or removed. Run a full bless
and check the diff of the counts in `SUMMARY.md`.

## The baseline's OCCT version

`occt` in `baseline.json` is the OCCT version the full bless ran on. The test compares a run
with the outcomes only when the build links the same OCCT version. Outcomes are kept by entity
position, and the entity order follows the order of a body's faces in the kernel's result.
Another OCCT version can order the faces differently. The same position then names another
entity, and edge and vertex names, which list faces in face order, change text. For example,
OCCT 8.0.0 names an edge of the drone's `body_top` vent
`edges_between(feature.vents.face.side(vent_s.v4_top), feature.vents.face.side(vent_s.v4_left))`,
and OCCT 7.8.1 names the same edge with the two faces swapped.

On another OCCT version the test runs the same cells and fails only when a cell panics or
crashes. It prints the two versions. CI builds link different OCCT versions: macOS builds
the bundled OCCT 7.8.1 (`occt-sys`), and the Linux and Windows runners link vcpkg's OCCT
8.0.0. Bless on a machine that builds the bundled OCCT, as the macOS check does, so that a
CI check compares outcomes. A bless of the flips (without `full`) must run on the baseline's
version; a full bless records the version it ran on.

## Reading the summary

`SUMMARY.md` lists the pass rate by entity kind and by command family. It then lists the
largest failure groups, each with an example reason and cell, followed by every command × kind.
A cell id is `<design>|<command>[<variant>]|<kind>|<pick>`. To reproduce one cell, pass a
unique part of its id to `RUNMAT_ACTION_MATRIX_ONLY`.
