# Qualify Portfolio through the normal call owner

Enable the developer-only `portfolio-qualification` feature to exercise
the staged `Portfolio` constructor and methods in compiled expressions.
The opt-in adds only the staged names to an ordinary Runtime session.
Stock functions such as `sqrt` keep their normal bindings, and the feature
adds no default class declaration or builtin entry. A session with an
explicit executable catalog keeps its own complete name authority and
does not use this opt-in or the ordinary catalog as a fallback.

The grant binds to the original session and cancellation generation.
Reusing the same service table in another session does not authorize a
call. A retained dotted method also checks the exact issuing grant.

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

## Measure supplied portfolios

Pass a real double matrix of risky-asset weights to
[`estimatePortRisk`](https://www.mathworks.com/help/finance/portfolio.estimateportrisk.html),
[`estimatePortReturn`](https://www.mathworks.com/help/finance/portfolio.estimateportreturn.html)
or [`estimatePortMoments`](https://www.mathworks.com/help/finance/portfolio.estimateportmoments.html).
Rows follow asset order; each column is one portfolio. Each result is a
column in the same portfolio order. The combined call returns risk first
and expected return second. Its one-output form evaluates only risk.
Function calls and dotted methods share the same selected binding.

Measurements use the supplied weights directly. They do not solve or
enforce the portfolio's budget, group, or turnover constraints. Return
includes the risk-free cash balance and subtracts configured trading costs.
Risk uses the same covariance verification as the optimizer. A diagonal or
already certified covariance can be measured under a finite allocation
grant; certifying a new correlated covariance still requires the exact
unbounded verification workspace. The archived R2026a pages could not be
retrieved. MathWorks documents these argument and result shapes in both its
current reference and earlier Financial Toolbox guide. The treatment of
zero-column input still needs a pinned executable observation.

## Solve the continuous efficient frontier

The selected call owner supports these forms with or without dotted syntax:

- [`estimateFrontierLimits(p,Choice)`](https://ch.mathworks.com/help/finance/portfolio.estimatefrontierlimits.html)
  returns minimum-risk and maximum-return weights by default. Omit
  `Choice`, pass `[]`, or specify `Both` for both columns. `Min` and
  `Max` select one.
- [`estimateFrontier(p,NumPorts)`](https://www.mathworks.com/help/finance/portfolio.estimatefrontier.html)
  returns points equally spaced in efficient return. The selected model
  uses the documented stock defaults: ten points, or the minimum-risk
  point when one is requested. Overrides of the hidden MATLAB settings
  `defaultNumPorts` and `defaultFrontierLimit` still need a pinned
  reference observation and property admission.
- [`estimateFrontierByReturn(p,TargetReturn)`](https://www.mathworks.com/help/finance/portfolio.estimatefrontierbyreturn.html)
  and [`estimateFrontierByRisk(p,TargetRisk)`](https://www.mathworks.com/help/finance/portfolio.estimatefrontierbyrisk.html)
  retain target order and replace out-of-range targets with the nearest
  endpoint. The risk method defaults to direct optimization with the
  original quadratic cap. Pass `Method="iterative"` to search the return
  frontier instead.

Each method can return weights, purchases, and sales, in that order.
Rows follow asset order; columns follow the selected solutions. Purchases
and sales are relative to `InitPort` or zero when it is absent. The
selected invocation requests and publishes only the requested prefix.
The solvers still require an unbounded workspace grant. The Runtime
uses the original LP and QP certificates and checks direct risk results
against the unmodified covariance and authored constraints. It does
not fall back to iterative search when a direct solve can't be certified.
Passing back the reported upper endpoint does not warn when it meets the
exact cap. If a reported lower endpoint rounds down and the exact cap
admits no portfolio, the direct method returns the certified minimum only
after proving infeasibility and reports the clamp. The reference does not
specify how MATLAB handles this rounding boundary.

Direct risk can use positive-definite covariance to bound a shortable
set when the uncapped linear rows do not provide a finite enclosure.
An exact rational point on the original linear rows supplies a variance
that bounds the global minimum. The solver uses the larger of that
variance and the requested caps to derive outward holding bounds from the
exact Schur proof. It derives cash and directional trade bounds from the
original relations. These redundant bounds apply within the enclosing cap;
the original model and requested quadratic cap still govern publication.

The solver can clamp at the upper end only when it can publish a certified
maximum-return portfolio. A certified improving ray proves that the
uncapped return has no finite maximum. If a finite maximum cannot be
published, a positive cap can still return a result when its exact dual
bound proves that every portfolio under the cap earns strictly less than
an original feasible point. If that comparison does not settle the range,
the method reports an unverified result. A feasible zero cap uses the exact
covariance nullspace and cannot exceed the risk of an efficient maximum.

The analytic fixture uses the unbounded budget equation `w1 + w2 = 1`
and covariance `[1 2; 2 5]`. With mean `[1; 0]`, the targeted risk
caps 1 and 5 give optima `[2; -1]` and `[5; -4]`. The selected
compiled fixture also asks for a cap below the true minimum and checks
the resulting minimum holdings. A second compiled case uses identity
covariance with only `3*w1 <= 1` and free `w2`. The maximum return
at `w1 = 1/3` has no exact binary64 holding, but the caps `0.25` and
`0` still yield feasible certified portfolios. A missing positive-definite
proof, uncertified linear outcome, or nonrepresentable bound remains an error.
The iterative route still needs a certified finite uncapped maximum and
does not use this direct-cap proof.

The archived R2026a URLs were unavailable. These forms agree between the
[R2025b Financial Toolbox guide](https://www.mathworks.com/help/pdf_doc/finance/fintbx.pdf)
and the current individual references. Before public activation, check
tie behavior on the maximum-return face, empty target inputs, and
hidden setting overrides against R2026a. Current tests do not establish
those cases or MATLAB solver-option compatibility.

## Bound constraints

The constructor accepts the [documented BoundType text inputs](https://www.mathworks.com/help/finance/portfolio.html):
character vectors, strings, and vectors of strings or cells of character
vectors. An omitted constructor property remains `[]`, including when the
constructor sets numeric bounds. Omitting it when copying keeps the source's
authored value. A supplied scalar expands to the resolved asset count; a
nonscalar input must provide one kind per asset.

[`setBounds`](https://www.mathworks.com/help/finance/portfolio.setbounds.html)
uses the same parser and categorical owner. Explicit `[]` clears the type
property and leaves bounds with their effective Simple meaning. The
categorical output is a column labeled `simple` or `conditional` by asset.
Conditional bounds cannot be negative at the corresponding asset coordinate.
[`setDefaultConstraints`](https://www.mathworks.com/help/finance/portfolio.setdefaultconstraints.html)
sets the lower bounds to zero, clears the upper bounds, assigns the Simple
column, and sets both budgets to one. It retains unrelated fields.
[`getBounds`](https://www.mathworks.com/help/finance/portfolio.getbounds.html)
returns the two authored numeric bounds.

The continuous frontier refuses retained conditional kinds before solving.
Reading properties and measuring supplied weights do not solve a feasibility
problem and can still use the model. The pinned reference still needs to
settle dictionary levels for unobserved categories and type-only calls
without a known asset count. Direct property writes and partially reversed
bound vectors are outside this packet.

## Remaining before activation

- The existing continuous kernels cover asset names and initial holdings,
  moments, simple bounds/budgets, proportional costs, linear and basic group
  constraints, average turnover, portfolio mean/risk/moments and all four
  frontier entrypoints. The Build Mac validated selected Rust fixtures for
  the constructor, finite admission and original frontier certificates at
  `915463cea3`. That is independent of the new dispatcher fixture.
- Missing constraint families include ratio groups, one-way turnover,
  tracking error and tracking portfolio, cardinality, and conditional
  budgets. Conditional kinds are stored but the solver does not optimize
  their semicontinuous feasible set.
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
refusal without the original runtime selection. It also reads methods and
typed bound properties through the same selected Runtime dispatch. It
checks the full three-result endpoint form, both risk methods, default
and explicit counts, and a target-return list in caller order.

## Asset names, holdings and costs

Use `setAssetList(p, ["Alpha", "Beta"])` to name the assets without
reordering them. You can pass the names in a cell vector or as separate
text arguments. With no names, the method keeps an existing list or
fills an empty list with numbered asset names.

Use `setInitPort(p, [0.5; 0.5])` to set initial weights in asset order.
A scalar weight expands to the asset count. An optional third argument
sets the count when the Portfolio has no asset dimension yet.

Use `setCosts(p, 0.125, [0.25; 0.5])` to set proportional purchase and
sale costs. The arguments after purchase cost can be omitted. If cost
is set without initial holdings, the method uses zero weights and
warns. `getCosts(p)` returns the purchase costs first and the sale costs
second. The selected binding shares the same finite output admission
as the other two-result methods. These calls use the existing
qualification feature; they do not register the stock class.
