# Qualify `demo` in the selected browser

Run the [signed fixture](fixtures/demo-selected-browser.m) with the packaged
CLI and a paired native Desktop app. Use an empty local project and a
disposable OS browser profile. Record the public and private source
revisions, artifact digests, OS and browser. On Linux, use a local graphical
session with its own XDG OpenURI portal. An SSH-forwarded display cannot
stand in for the local desktop.

## Check command and function forms

Copy the fixture to the empty project as `selected_demo.m`. In the stock CLI
run `runmat selected_demo.m` from a local interactive terminal. In the
native Desktop app, run the same file from the editor. The fixture checks
that all three calls leave `ans` unchanged.

| Call | Exact destination | Continuation |
| --- | --- | --- |
| `demo` | `https://github.com/runmat-org/runmat-examples` | `DEMO_FEATURED_SUBMITTED` |
| `demo matlab` | `https://www.mathworks.com/help/releases/R2026a/matlab/examples.html` | `DEMO_PRODUCT_SUBMITTED` |
| `demo("toolbox", 'stats')` | `https://www.mathworks.com/help/releases/R2026a/stats/examples.html` | `DEMO_NAMED_SUBMITTED` |

In Desktop, confirm the displayed address and approve each request in turn.
The corresponding marker must appear only after approval and submission.
Repeat and choose **Cancel** on the first prompt. The browser must receive
no request and none of the markers may appear. The CLI's local terminal is
its opt-in; it does not display this app prompt. Supplying non-interactive
stdin must refuse with `RunMat:demo:BrowserUnavailable` and open no browser.
Record browser submission separately from the external site's load status.

The focused Runtime test
`context::host_web::invocation::tests::demo_opens_verified_examples_only_in_the_selected_browser`
checks all seven configured destinations, no outputs, failed acknowledgements
and invalid or mismatched selectors without visiting external sites.
The parser test `demo_command_forms_pass_product_and_short_name_as_text` checks command
syntax. These are source-side controls; neither qualifies a packaged opener.

## Check Browser Desktop

Use the existing loopback `paired-desktop-demo.spec.cjs` witness from the
workspace qualification harness. Run only that selector, using its
`paired-desktop-demo.playwright.config.cjs` and the packaged app's locked
Playwright. Provide the packaged app's loopback origin as
`RUNMAT_E2E_PACKAGED_DESKTOP_ORIGIN`. Verify the served Wasm and JS against
the exact matched package before and after the selector; retain the artifact
manifest, test and config digests, and the one-pass Playwright receipt.
The witness routes the exact example navigation to a local response and
blocks other external requests. It checks the real consent dialog, a tab
with no opener, and script resumption after approval.

At the product build, regenerate the Wasm registry with the normal SDK
producer. Check that it registers `demo`; the checked fallback registry
in the source-only baseline predates this binding. Do not copy a registry
from another revision. The checked descriptor row comes from the existing
reviewed catalog export and does not activate a named route.

## Keep the support boundary visible

The [R2026a MathWorks reference](https://jp.mathworks.com/help/matlab/ref/demo.html)
lists bare, family and family/short-name forms. Its archived documentation
product catalog identifies product names and destinations; it does not map
command families to accepted short names. The selected implementation
supports the documented examples and refuses unverified pairs. Product
acceptance does not establish additional pairs or a `demos` alias.
