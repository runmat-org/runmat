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

`getlevels(A)` returns a nominal row with one observation per declared level
in dictionary order. It reuses the source dictionary and creates new codes.
`levelcounts(A)` counts observations of each level on the first nonsingleton
axis. Pass a positive single or double integer to count along another axis.
Counts follow dictionary order, and levels with no observations receive zero.
The counter skips undefined codes and reports invalid nonmissing codes.

`islevel(levels,A)` tests dictionary membership, including unused levels.
String and cell arrays keep their shape; a character matrix supplies one label
per row. The method reads borrowed text and admits the logical output under
finite host memory. The second argument is the nominal receiver.

`droplevels(A)` removes unused levels. `droplevels(A,oldlevels)` removes the
named levels and marks their observations undefined. Both forms preserve the
original observation shape and the order of the remaining levels. RunMat
publishes the new dictionary and codes together; the original value stays
unchanged. A direct call admits its temporary remap and final backing under
the original finite host authority. Cancellation releases the tentative
output and its scratch without charging the live input. Dotted method lookup
still requires unrestricted host workspace.

`addlevels(A,newlevels)` appends unused levels in the supplied order.
`setlabels(A,labels)` replaces every label in dictionary order. Use
`setlabels(A,labels,levels)` to rename selected levels together; the third
argument refers to the original labels. Both edits preserve the observation
shape and codes. Direct calls admit the tentative dictionary under finite host
authority. RunMat requires nonempty, unique final labels.

The table/indexing catalog gives the receiver-first methods and
`nominal.subsref` method-only bindings. The separate `islevel` binding
checks the receiver in the second argument. The constructor calls the existing table class registration owner;
its nominal registration obtains methods from the immutable class declaration.
The ordinary Runtime dispatcher selects `getlabels(A)` from the first object's
registered instance methods even when there is no global builtin named
`getlabels`. It invokes the exact registered Runtime callable. No additional
global name or dispatch path is introduced. The existing table VM fixture now
contains unqualified/dotted calls, shape queries and contextual `end`; these
source witnesses still require compiled qualification.

`B(indices)` uses the shared object selector planner and numeric payload reader.
Scalar selection remains a nominal array with a 1-by-1 codes component. Empty
selection keeps the dictionary. Single-step parenthesis selection supports finite
managed contexts. The shared parser decodes directly into admitted path and
component arrays, retains existing UTF-8 text and copies character selectors
through the canonical exact text owner. It validates Cell geometry and checks the
original allocation authority during decoding. A tensor-only view of the existing
numeric payload reader preserves scalar components without a second allocation.

Dotted `B.getlabels()` and chained paths still require unrestricted workspace:
general declared-method resolution copies owned method/class metadata beyond the
path decoder. Nominal refuses that route before entering it under finite
authority. Direct selected-method invocation can admit managed label output.

## Reference evidence

The current official [nominal reference](https://www.mathworks.com/help/stats/nominal.html)
describes numeric-style subscripting. The official
[getlabels reference](https://www.mathworks.com/help/stats/nominal.getlabels.html)
specifies cell character labels and records introduction in R2007a. The
[droplevels example](https://www.mathworks.com/help/stats/nominal.droplevels.html)
shows row cell arrays before and after unused levels are removed. The
[getlevels reference](https://www.mathworks.com/help/stats/nominal.getlevels.html)
defines a vector of the receiver's type; the nominal example shows a row. The
[levelcounts reference](https://www.mathworks.com/help/stats/nominal.levelcounts.html)
defines the default matrix and N-D operations and the explicit dimension form.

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
levels = getlevels(A);
emptyLevels = getlevels(Z);
counts = levelcounts(A);
columnCounts = levelcounts(reshape(A,[],1));
emptyCounts = levelcounts(Z);
beyondRank = levelcounts(A,3);
textMatrix = islevel(['low ';'none'],A);
characterColumn = islevel(['l';'h'],A);
emptyNames = islevel('',A);
dropped = droplevels(A,{'high'});
added = addlevels(A,{'new'});
swapped = setlabels(A,{'high','low'},{'low','high'});
unknownRemoval = droplevels(A,{'absent'});
```

## Remaining methods

RunMat uses a 1-by-0 nominal row for an empty level dictionary. Counts replace
the selected axis with the number of levels. Dimensions beyond the input rank
begin as singleton axes; for a scalar the default axis is the first. Compare
these choices, vector count orientation, and empty shapes with R2026a before
claiming parity for those cases.

Compare empty and padded character membership, the exact missing-label
diagnostic, and repeated labels in explicit removal lists with R2026a.

The current [addlevels reference](https://www.mathworks.com/help/stats/nominal.addlevels.html)
specifies ordered append, and the [setlabels reference](https://www.mathworks.com/help/stats/nominal.setlabels.html)
specifies full and selective renaming. Verify conflicting or missing labels,
repeated selectors and padded character rows against R2026a. The release
archive pages could not be read during this review.

`mergelevels(A,oldlevels,newlevel)` follows the [mergelevels reference](https://www.mathworks.com/help/stats/nominal.mergelevels.html):
the merged level takes the place of the earliest merged level, and without
`newlevel` it keeps the first label in `oldlevels`. The page's example
(`red` and `blue` into `purple`, then `getlevels` returning `purple green`)
runs in `NOMINAL_FORMS`. `reorderlevels(A,newlevels)` requires every level
exactly once. `ismember` compares nominal and categorical operands by label
against text, with undefined elements matching nothing. Assignment,
concatenation, `isequal`, `double` and `grp2idx` run in `NOMINAL_FORMS`
(runmat-core `tests/data_family_programs.rs`), natively and in the browser.
`summary` of a nominal array uses the categorical summary owner and counts
each level per column. `pie` of a nominal array is not covered.
RunMat's current ordinal constructor produces an ordinal categorical value.
These methods accept only the distinct nominal class.

`reshape` changes the shape of the existing observation code storage and keeps
the source dictionary. It uses the same dimension parser and finite shape
admission as numeric reshape, then publishes the new object properties under
the authority captured before parsing. The compiled indexing fixture and the
managed reshape fixture include this route.

The constructor keeps empty strings, missing strings and the literal
`"<missing>"` distinct when matching explicit levels. A cell containing an
empty character vector can also match an explicitly labeled level. Without an
explicit level, empty or missing observations stay undefined. The numeric
comparison path accepts explicit logical levels as exact zero or one.

`isundefined(A)` uses the shared observation decoder and retains the array's
shape. Undefined codes set the mask; an invalid nonmissing code raises an
error. The finite allocation path admits only the logical payload and shape
under the captured session. Dotted lookup keeps its existing host requirement.

RunMat MAT files retain the nominal class, level dictionary and array shape.
The shared MAT decoder restores the typed codes and dictionary before method
dispatch. Managed MAT restoration still needs an exact workspace bound. This
path does not establish compatibility with MATLAB's saved legacy object format.

The existing table indexing fixture covers distinct class identity, dictionary
retention, undefined/scalar/empty selections, bound/dotted method lookup and exact
managed label, level, count and subset admission/release. The existing object indexing fixture
also round-trips admitted paths and checks denied decode cleanup. Source checks
are not compiled qualification.
