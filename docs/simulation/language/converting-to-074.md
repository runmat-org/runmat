---
description: How to convert .fea simulation studies written for RunMat 0.7.2 to the 0.7.4 syntax, with the converter command and each change it makes.
keywords: [.fea conversion, RunMat 0.7.4, convert studies, static_correction off, truncation_correction off, compression uncompressed]
doc_type: language-reference
---
# Converting studies to 0.7.4

RunMat 0.7.4 reads one syntax across design files and `.fea` studies. A study written for 0.7.2 that uses a removed form gets an error from `runmat check` that names the form to write instead. The converter rewrites those forms for you.

Conversion changes how a study is written, never what it computes. Each converted setting selects the same solver policy it selected before.

## Convert files from the command line

The converter is a Node.js script in the RunMat repository. It rewrites `.fea` files and the `fea` code blocks in Markdown pages:

```sh
node scripts/fea/convert-074.mjs path/to/project
```

With `--check`, it writes nothing, lists the files that would change, and exits with status 1 when any would. Comments, blank lines and the layout of unchanged statements stay as they are. Text inside comments and strings is left unchanged.

## What changes

0.7.4 has no `none` value. Each setting that took `none` now takes a word that says what it selects:

| Before (0.7.2) | After (0.7.4) | Where |
|---|---|---|
| `static_correction = none` | `static_correction = off` | A modal-reduced frequency step. `off` is the default, so you can also leave the setting out. |
| `truncation_correction = none` | `truncation_correction = off` | A `response_spectrum` in a model. `off` is the default. |
| `compression = none` | `compression = uncompressed` | An `output` block. The samples are stored as raw values. |

The other values of these settings are unchanged: `static_correction = applied_loads`, `truncation_correction = residual_mode` or `missing_mass`, and `compression = lossless` or `error_bounded`.

The error for an old form names its replacement. For example, `runmat check` reports `compression = none` as "an output stored without compression writes `compression = uncompressed` in place of `compression = none`".
