---
description: RunMat Desktop, the runmat command line and the RunMat agent read and write the same project files, so a change made in one shows up in the others.
keywords: [RunMat Desktop, runmat command line, CLI, agent, project files, EML, MATLAB syntax]
---
# Desktop, command line and agent

RunMat Desktop, the `runmat` command line and the RunMat agent work on the same project files: `.m` code and the Engineering Model Language (EML) files. None of them keeps a private copy or a binary format, so a change made in one appears in the others as an ordinary text change.

| | Opens a project | Checks a file | Runs a file |
|---|---|---|---|
| RunMat Desktop | Open or create a project ([Desktop projects](/docs/desktop/projects)) | As you type, with the same rules and messages as `runmat check` | **Run** in the editor ([Run code](/docs/desktop/run-code)) |
| `runmat` command line | Runs in the project folder; `runmat.toml` sets its roots and entrypoints | `runmat check <file>` | `runmat <script.m>`, `runmat run <entrypoint or .fea file>` |
| RunMat agent | Works in the project open in Desktop, or through an MCP client | Runs the same checks and reports each problem | Runs code and studies, and proposes edits as diffs you review |

Use whichever fits the moment: draw a sketch in Desktop, ask the agent to add a fillet, and run `runmat check` in continuous integration on the same files.

## Read next

- [RunMat Desktop](/docs/desktop)
- [Command Line Interface](/docs/runtime/getting-started/cli)
- [Agent](/docs/agent)
