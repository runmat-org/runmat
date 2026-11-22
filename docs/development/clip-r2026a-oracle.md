# Capture the remaining clip behavior in MATLAB R2026a

Run these observations in an independent MATLAB R2026a installation. Retain the
release/build receipt and native outputs, including failures. Do not substitute
RunMat results or current R2026b results for this receipt. No expected result is
assigned to an unresolved case below.

The [official Japanese clip page](https://jp.mathworks.com/help/matlab/ref/clip.html)
is labeled R2026a. It establishes inclusive clipping, unchanged missing input,
same input/result type and size for arrays, one-row table bounds, DataVariables
selectors and append. It does not settle the following questions:

- Are NaN bounds rejected for empty data, and which error takes precedence?
- Which mixed-class bounds are accepted, especially non-scalar integer bounds,
  fractional bounds on integer data and double arrays on single data?
- Do ordinal text-bound arrays, missing bounds and differing dictionaries
  succeed, and what are their errors or resulting categories?
- How are differently zoned datetime bounds interpreted? What happens when a
  zoned and an unzoned operand are mixed?
- Which suffix resolves an appended-name collision? Does explicitly reordered
  DataVariables reorder appended columns or preserve source order?
- Is sparse input accepted, and does output remain sparse when the clipping
  interval excludes zero? Does output storage depend on the bounds being dense
  or sparse, or on a single broadcast column excluding zero? Which sparse bound
  forms and classes are accepted for dense input?

## Store native outputs and exact errors

Save the following as a script in a scratch directory and run it there. The
script writes a local MAT receipt. `capture` stores the native value without
converting sparse data to full data or changing its class.

```matlab
assert(strcmp(version('-release'),'2026a'));
receipt.release = version('-release');
receipt.version = version;
receipt.products = ver;
receipt.nanLower = capture(@() clip([0 NaN 2],NaN,1));
receipt.nanUpper = capture(@() clip([0 NaN 2],0,NaN));
receipt.emptyNaN = capture(@() clip(zeros(0,3),NaN,1));
receipt.emptyReversed = capture(@() clip(zeros(0,3),2,1));
receipt.emptyRows = capture(@() clip(zeros(0,3),[0 1 2],3));
receipt.singleDoubleBounds = capture(@() clip(single([-1 2]),[0 0],[1 1]));
receipt.integerFractional = capture(@() clip(int8([-2 2]),-0.5,1.5));
receipt.mixedIntegerBounds = capture(@() clip(int16([-2 2]),int8([0 1]),uint8([1 3])));
b = bitshift(uint64(1),53);
receipt.wideInteger = capture(@() clip(b+uint64([1 2 3]),b+uint64(2),intmax('uint64')));
receipt.infinities = capture(@() clip([-Inf -0 NaN Inf],-1,1));

labels = strings(1,3);
labels(1) = "low"; labels(2) = missing; labels(3) = "high";
O = categorical(labels,["low" "medium" "high"],Ordinal=true);
receipt.ordinalText = capture(@() clip(O,"medium","high"));
receipt.ordinalTextArray = capture(@() clip(O,["low" "medium" "high"],"high"));
receipt.ordinalMissingBound = capture(@() clip(O,missing,"high"));
receipt.ordinalUndefinedBound = capture(@() clip(O,O(2),Inf));
receipt.ordinalMissingText = capture(@() clip(O,labels(2),"high"));
P = categorical("medium",["high" "medium" "low"],Ordinal=true);
receipt.ordinalDictionary = capture(@() clip(O,P,Inf));

X = datetime(2024,1,1,0:2,0,0,TimeZone="UTC");
L = datetime(2023,12,31,19,30,0,TimeZone="America/New_York");
U = datetime(2024,1,1,1,30,0,TimeZone="UTC");
receipt.zoned = capture(@() clip(X,L,U));
N = datetime(2024,1,1,0:2,0,0);
receipt.mixedZones = capture(@() clip(N,L,U));

T = table([-1;9],[10;20],[30;40],VariableNames=["A" "A_clipped" "B"]);
receipt.collision = capture(@() clip(T,0,5,DataVariables="A",ReplaceValues=false));
receipt.appendOrder = capture(@() clip(T,0,5,DataVariables=["B" "A"],ReplaceValues=false));
receipt.appendIndexOrder = capture(@() clip(T,0,5,DataVariables=[3 1],ReplaceValues=false));
S = sparse([1 2],[1 2],[-2 3],2,3);
receipt.sparseZeroInside = capture(@() clip(S,-1,2));
receipt.sparseZeroOutside = capture(@() clip(S,1,2));
receipt.sparseLogical = capture(@() clip(logical(S),false,true));
receipt.sparseSingle = capture(@() clip(single(S),single(-1),single(2)));
receipt.sparseRowZeroInside = capture(@() clip(S,[-1 -2 -3],2));
receipt.sparseRowZeroOutside = capture(@() clip(S,[-1 1 -3],2));
receipt.sparseInputAndBounds = capture(@() clip(S,sparse([-1 0 -3]),sparse([2;2])));
D = [-3 -3;1 NaN;9 9];
receipt.denseWithSparseBounds = capture(@() clip(D,sparse([0 2]),sparse([5;4;6])));
receipt.denseWithSparseLogicalScalar = capture(@() clip(D,-Inf,logical(sparse(1))));
receipt.pagedWithSparsePlane = capture(@() clip(cat(3,D,D),-Inf,sparse([0 2;5 3;6 4])));
save('clip-r2026a-receipt.mat','receipt');

function record = capture(call)
    record = struct;
    try
        value = call();
        record.ok = true;
        record.value = value;
        record.class = class(value);
        record.size = size(value);
        record.sparse = issparse(value);
    catch cause
        record.ok = false;
        record.identifier = cause.identifier;
        record.message = cause.message;
    end
end
```

## Qualify resident execution separately

The R2026a clip reference lists C/C++ and GPU *code generation*. That does not
establish gpuArray or distributed execution in ordinary MATLAB. On an R2026a
host with the relevant toolbox and a real device/worker pool, record whether
`clip(gpuArray([-2 0 3]),-1,2)` and the corresponding distributed call succeed,
their output carriers and underlying classes, or their exact errors. Preserve
device/pool and toolbox versions. A generated-code capability is not evidence
for a Runtime provider dispatch route.
