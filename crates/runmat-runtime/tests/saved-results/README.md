# Results saved by released versions

The tests in `src/analysis/storage/publication/tests/saved_results.rs` open these results with the
current code. They compare the numbers with what the release that solved the study shows, and check
which uses of an earlier result are refused.

`<release>/<study>.zip` holds one study that the release solved:

- `results/`: the `publications`, `objects`, `publication-bindings`, `run-attempts` and `meshes`
  folders of the project's `.artifacts` folder, unchanged.
- `shown-<n>.json`: what that release shows for each run of the study, in the order of
  `step_run_ids`. It is the `jsonencode` text of
  `fea.results(run_id, 'IncludeFieldValues', true, 'IncludeTransientResults', true)`, without the
  `__runmat_json_projection` member. `omitted_fields` names the fields of more than 1000 values,
  which are left out of `fields` to keep the file small. Releases up to 0.7.8 cannot read an
  acoustic sweep in a script. The file of such a run holds the `run_status` and
  `numerically_acceptable` that `runmat run --json` printed.

`heat-preload-modes` has a thermal, a static and a modal run on one mesh. 0.7.5 also stands for
0.7.6 and 0.7.7, which write the same record formats.

`shock-spectrum` has a modal and a response-spectrum run. The published study of the second holds
its memory plans, which a later version can estimate differently.

`rotating-field` is a harmonic electromagnetic run in a cube, driven by a current whose direction
turns during the cycle. The plot ranges that 0.7.8 stored for its complex fields are wrong; the
field values and the study outputs are right.

`one-frequency` is a harmonic run of a block at one frequency. Its displacement is complex. Its
`shown` file holds the same two entries as that of an acoustic sweep.

`sweep` is a harmonic run of a block at 900 Hz and 1550 Hz. Its displacement is largest at the
first frequency and its stress at the second.

`acoustic-sweep` is an acoustic run of a cube of air at 100 Hz, 200 Hz and 400 Hz. Its pressure is
largest at 400 Hz.

`0.7.9-preview` is not a release. It stands for the builds between 0.7.8 and 0.7.9, the only ones
that wrote `analysis_run_artifact/2026-12-004`. Their records name 0.7.8 or 0.7.9 as the version
that saved them, and RunMat calls them "0.7.9 preview" instead. `heated-channel` is a plate and a
coolant channel with a thermal conductance at the wall between them. It was solved with
a 0.7.9 test build, SHA-256
`023a4dbfec5b98384fe288f546a39fbb795d044e9d5111bd10589e779038d71f`.

## Adding a release

Add a study only when a release changes a record format. Solve it with the released binary, on the
smallest mesh that works, in a project folder and under a user account with neutral names. Search
every file for paths, names, addresses and tokens before you add it. If one holds such text, solve
the study again; an edited record no longer matches its digests.
