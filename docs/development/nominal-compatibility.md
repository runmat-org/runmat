# Read legacy nominal arrays

`nominal` retains a distinct legacy class and uses the existing category code and
dictionary storage. Read indexing replaces only the codes through the canonical
object property replacement transaction. It preserves the dictionary, undefined
codes and source value. The immutable class shape declaration points to those
same codes, so structural queries and contextual indices use the stored shape.

`B.getlabels()` returns a row cell array of character vectors in dictionary order,
including levels with no observations. The selected method binds the Runtime
callable `nominal.getlabels`. Managed output uses the existing rooted final slot,
character payload and Cell shape owners. It does not allocate a replacement
dictionary or format category codes as labels.

The authored table/indexing catalog includes `nominal.getlabels` and
`nominal.subsref` with `MethodOnly` completion policy and required default
bindings. The constructor calls the existing table class registration owner;
its nominal registration obtains methods from the immutable class declaration.
The ordinary Runtime dispatcher selects `getlabels(A)` from the first object's
registered instance methods even when there is no global builtin named
`getlabels`. It invokes the exact registered Runtime callable. No additional
global name or dispatch path is introduced. The existing table VM fixture now
contains unqualified/dotted calls, shape queries and contextual `end`; these
source witnesses still require compiled qualification.

`B(indices)` uses the shared object selector planner and numeric payload reader.
Scalar selection remains a nominal array with a 1-by-1 codes component. Empty
selection keeps the dictionary. This route currently refuses finite managed
contexts before standard-substruct parsing: that shared parser still creates
ordinary control vectors. Closing that boundary requires admitted parsing in the
existing object indexing owner, followed by tensor-only scalar publication.
Dotted `B.getlabels()` traverses the same subscript decoder and shares that limit;
direct selected-method invocation can admit managed label output.

## Reference evidence

The current official [nominal reference](https://www.mathworks.com/help/stats/nominal.html)
describes numeric-style subscripting. The official
[getlabels reference](https://www.mathworks.com/help/stats/nominal.getlabels.html)
specifies cell character labels and records introduction in R2007a. The
[droplevels example](https://www.mathworks.com/help/stats/nominal.droplevels.html)
shows row cell arrays before and after unused levels are removed.

The exact R2026a archive pages, including regional variants, were unavailable
during this source review. These current primary references establish the legacy
operations; they do not qualify every R2026a edge case. A pinned MATLAB receipt
is still needed for empty `getlabels` orientation, chained read syntax and exact
errors. Run the following under R2026a and retain `version`, `ver('stats')`, sizes,
classes and labels in the receipt:

```matlab
A = nominal([3 1 NaN 3], {'low','high','unused'}, [1 3 5]);
L = getlabels(A);
B = A([4 3 1]);
C = A([]);
D = A(logical([1 0 1 0]));
E = A(end);
Z = nominal([]);
LZ = getlabels(Z);
```

## Remaining methods

The official legacy method list also includes `getlevels`, `islevel`,
`levelcounts`, `addlevels`, `droplevels`, `mergelevels`, `reorderlevels` and
`setlabels`. They are not registered by this checkpoint. `getlevels` is documented
as a vector of the input's class; its exact orientation and empty geometry need
an independent receipt. Assignment, concatenation, reshape, conversions,
`isundefined`, summary and grouping require their actual legacy dispatch
contracts. Categorical support alone does not establish nominal support.

The existing table indexing fixture covers distinct class identity, dictionary
retention, undefined/scalar/empty selections, bound/dotted label lookup and exact
managed label admission/release. Source checks are not compiled qualification.
