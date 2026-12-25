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

## Adding a release

Add a study only when a release changes a record format. Solve it with the released binary, on the
smallest mesh that works, in a project folder and under a user account with neutral names. Search
every file for paths, names, addresses and tokens before you add it. If one holds such text, solve
the study again; an edited record no longer matches its digests.
