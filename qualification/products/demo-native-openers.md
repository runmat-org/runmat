# Qualify `demo` and the local Linux file opener

Use an installed CLI and a matched RunMat Desktop app in disposable local
profiles. Record the artifact digests, source revisions, operating system,
display backend, and default browser. For Linux, test a local X11 session and
a local Wayland session with the user session bus and XDG OpenURI portal.
Use the ordinary local Desktop or terminal; an SSH-forwarded display is not
the local desktop authority.

## Confirm the selected product and original run

Save this script in an empty local project. Run it from the native Desktop
editor, then from the terminal-backed stock CLI. The script uses both command
and function syntax and checks that the no-output calls leave `ans` alone.

```matlab
ans = 723;
demo toolbox stats
assert(isequal(ans, 723));
fprintf('\nDEMO_COMMAND_CONTINUED\n');
demo("simulink", "slcontrol");
assert(isequal(ans, 723));
fprintf('\nDEMO_FUNCTION_CONTINUED\n');
```

In Desktop, each prompt must show the original selected destination. Approve
the first two requests and record that the system browser receives the exact
R2026a `stats/examples.html` and `slcontrol/examples.html` addresses under
`https://www.mathworks.com/help/releases/R2026a/`. Check that each continuation
marker appears after its own approval. Repeat and decline the first request:
the first destination must not open and neither marker may appear. An
acknowledgement is evidence of submission; page load and online availability
are separate observations. Never use a search result as the destination.

Check bare `demo`, `demo matlab`, `demo simulink`, `demo toolbox vision`,
and `demo blockset mcb` separately if recording every currently supported
selector. Bare `demo` opens the featured RunMat examples. `demo toolbox`,
`demo matlab stats`, and a full product marketing name must fail without
opening a browser. `demos` is not part of this check.

## Confirm local file handoff on Linux

Create a file `selected-report.html` in the disposable CLI project with the
title and visible body text `RUNMAT_SELECTED_PORTAL_HTML`. In the local
interactive terminal, start the stock CLI in that project and call:

```matlab
status = web('selected-report.html', '-browser');
assert(status == 0);
fprintf('\nRUNMAT_LOCAL_HTML_ACKNOWLEDGED\n');
```

Choose a browser in the actual desktop chooser. Check the displayed body and
the acknowledgement marker. Repeat with `file:///…/selected-report.html`
using the absolute local path, and repeat once with chooser cancellation:
no browser should open, and the call must not report status 0. A URL query
or fragment, network file URL, and non-HTML file must not open. Test a
local portal with chooser support (version 3 or newer). The native Desktop
project's Sandbox does not export a stable file to another application;
do not use it as a substitute for this CLI check.
