# Qualify Portfolio through the normal call owner

The staged `Portfolio` constructor and two read methods use the existing
selected Runtime builtin dispatcher. Enable the developer-only
`portfolio-qualification` feature to exercise them through normal compiled
expressions. It installs no default class declaration or builtin entry.
The selected service is valid only for its original session and cancellation
generation; a replaced service cannot inherit its grant.

The [MathWorks Portfolio reference](https://www.mathworks.com/help/finance/portfolio.html)
documents the empty constructor, property name/value pairs, and updates to a
copy of an existing Portfolio. Use complete case-insensitive names or the
listed shortcuts. The `budget` shortcut sets both budget values. Portfolio
is a value object: an edit to the copy must leave the original untouched.
The archived R2026a URL was unavailable; the current English and localized
MathWorks pages agree on these forms. Duplicate or conflicting names,
dimension inference edge cases, and the exact diagnostics need pinned
observations. The staged implementation rejects duplicate fields.

The Runtime constructor reads the existing retained arguments and constructs
one authored value. The shared HIR call-argument lowering transforms
`Name=Value` into a text name followed by its value. The selected compiler
marks `Portfolio` as eligible for a bare call after ordinary variable
resolution; it supplies no runtime authority. The authored receiver seal
authorizes the read methods. They return the authored entries in the
documented order:

- [`getBudget`](https://www.mathworks.com/help/finance/portfolio.getbudget.html):
  lower, then upper budget.
- [`getAssetMoments`](https://www.mathworks.com/help/finance/portfolio.getassetmoments.html):
  asset mean, then covariance.

The selected binding can return the requested prefix and admits two-result
storage under the original finite allocation policy. One compiled VM fixture
uses `getBudget(p)`, `p.getBudget()` and `p.getAssetMoments()`. The documented
no-parenthesis dotted form still needs a class-method read path that
preserves ordinary stored-property resolution.

## Remaining before activation

- The existing continuous kernels cover asset names and initial holdings,
  moments, simple bounds/budgets, proportional costs, linear and basic group
  constraints, average turnover, portfolio mean/risk/moments and all four
  frontier entrypoints. The Build Mac validated selected Rust fixtures for
  the constructor, finite admission and original frontier certificates at
  `915463cea3`. That is independent of the new dispatcher fixture.
- Initializing `BoundType` is observable, even for
  [`setDefaultConstraints`](https://www.mathworks.com/help/finance/portfolio.setdefaultconstraints.html):
  configured simple bounds have categorical `BoundType`. The staged
  default setter does not implement that property. Missing constructor
  families also include ratio groups, one-way turnover, tracking error and
  tracking portfolio, cardinality, and conditional bounds and budgets.
- `estimateAssetMoments`, `checkFeasibility`, `estimateBounds`,
  `plotFrontier`, `estimateMaxSharpeRatio`, custom objectives, and solver
  selection are outside this packet. The moments setter does not yet resolve
  all documented clearing behavior. The omitted-upper-budget edit with an
  existing upper budget remains gated. The client supplied a constructor
  token without a call site; it establishes no narrower documented method
  or solver profile.
- Before enabling the class, agree the supported property/solver boundary
  and qualify real constructor expressions, names and aliases, stored
  access, function and dotted methods, an authored same-name shadow, and
  zero/one/multiple-output semantics on the supported products. MAT and
  portable codec owners must either retain the authored value's authority or
  refuse before publication. Generic nominal reconstruction is not an
  authored Portfolio.

Use the existing Runtime suite and select
`builtins::value_classes::portfolio_constructor::tests::selected_portfolio_calls_use_constructor_and_rooted_method_output_prefixes`.
It covers the empty constructor, aliases, copy isolation, finite output
prefixes, excessive output and an unissued same-named receiver without
enabling the public command.

Qualify the compiled route with:

```sh
cargo test --locked -p runmat-vm --features portfolio-qualification --test basics \
  compiled_portfolio_uses_the_selected_constructor_and_receiver_methods -- --exact
```

This selector uses both constructor syntaxes, verifies the original and
copied budget values, and checks a variable shadow, too many outputs, and
refusal without the original runtime selection.
