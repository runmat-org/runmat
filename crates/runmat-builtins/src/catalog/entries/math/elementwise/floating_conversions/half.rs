use crate::catalog::inference::{argument_error, finish_fixed, intrinsic_half_fact};
use crate::*;
use runmat_types::{
    standard, CallInference, CallRequest, EffectKind, ExecutionStackRequirement, ResidencyFact,
    ShapeFact, StorageFact, ValueKindFact,
};

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "Y = half(X)",
        inputs: &[BuiltinParamDescriptor {
            name: "X",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Dense host numeric or logical scalar or array, including complex data.",
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "Y",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "A half object with the original array dimensions and complexity.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.HALF.INVALID_INPUT",
            identifier: Some("RunMat:half:InvalidInput"),
            when: "The input is not an admitted dense host value or the call has invalid arity.",
            message: "Expected one dense logical, single, double, integer or issued half value.",
        },
        BuiltinErrorDescriptor {
            code: "RM.HALF.ALLOCATION",
            identifier: Some("RunMat:half:HostAllocation"),
            when: "The selected host cannot admit the result's binary16 storage.",
            message: "Cannot allocate the half value.",
        },
    ],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let shape = match request.arguments.as_slice() {
        [input] => {
            let host_class = match &input.kind {
                ValueKindFact::Numeric(_) | ValueKindFact::Logical | ValueKindFact::Unknown => true,
                ValueKindFact::Object(object) => object
                    .runtime_class
                    .as_ref()
                    .is_none_or(|class| class.is(standard::HALF)),
                _ => false,
            };
            if !host_class
                || input.storage == StorageFact::Sparse
                || matches!(
                    input.residency,
                    ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
                )
            {
                diagnostics.push(argument_error(
                    "RM.HALF.INVALID_INPUT",
                    "expected a dense host numeric, logical or half value",
                    0,
                ));
            }
            input.shape.clone()
        }
        _ => {
            diagnostics.push(argument_error(
                "RM.HALF.INVALID_INPUT",
                "expected one input",
                0,
            ));
            ShapeFact::Unknown
        }
    };
    finish_fixed(entry, request, intrinsic_half_fact(shape), diagnostics)
}

pub const HALF_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "half" },
    category: "math/elementwise",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("half"),
        slug: Some("half"),
        summary: "Convert a dense host value to half precision.",
        description: "Use `Y = half(X)` to convert a dense logical, single, double, integer, or half value. Scalars and arrays retain their dimensions. Complex inputs retain both components, even when the imaginary component rounds to zero.",
        keywords: &["half precision", "binary16", "conversion"],
        related: &["cast", "single", "double", "eps", "realmin", "realmax", "flintmax", "reshape", "fma", "storedInteger", "fixed.interp1", "fixed.interpn"],
        sections: &[BuiltinDocumentationSection {
            heading: "Conversion and storage",
            paragraphs: &[
                "Conversion rounds directly to IEEE 754 binary16, with ties to even. It preserves signed zero and subnormals and rounds overflow to signed infinity. Pass a half value back to `half` to retain its stored components. Use `single` or `double` to widen it, or use `logical` or a fixed-width integer conversion to change its class. `cast(X, \"half\")` and `cast(X, \"like\", H)` convert through the same constructor.",
                "Create half arrays with `zeros`, `ones`, `eye`, `nan`, and `inf`. Pass `'half'` as the class or use `'like'` with a half prototype to preserve its complexity. For an empty half array, use `half.empty` or supply a shape, such as `half.empty(0, 3)`.",
                "Use `eps(\"half\")`, `realmin(\"half\")`, `realmax(\"half\")`, and `flintmax(\"half\")` for scalar limits. These functions also accept a half prototype with `like`. Use `eps(H)` for the spacing at each value in a half array.",
                "The constructor does not gather device values or materialize sparse arrays. MAT files and workspace transport do not yet persist this class.",
                "Elementwise arithmetic (`+`, `-`, `.*`, `./`, `.\\` and `plus`, `minus`, `times`, `rdivide`, `ldivide`) accepts two half operands, or a half operand with a single or double operand, real or complex, with implicit expansion. The single or double operand is first rounded to half, and the result is half. Each result component is computed exactly or correctly rounded and then rounded once to half, so `half(1) ./ half(3)` equals `half(1/3)`. Overflow gives signed infinity and `0 ./ 0` gives NaN. Combining half with logical values (as the MathWorks half reference states), integer classes or text raises the operation's `InvalidInput` error, such as `RunMat:times:InvalidInput`.",
                "Other operations compute in double and round once to half. A half operand is widened exactly to double, the double implementation of the function runs, and each floating result is rounded once to half. This covers matrix arithmetic (`*`, `/`, `\\`, `^`, `.^` and `mtimes`, `mrdivide`, `mldivide`, `mpower`, `power`); `atan2`, `hypot`, `mod`, `rem`; unary math (`exp`, `expm1`, `log`, `log1p`, `log2`, `log10`, `pow2`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `sinpi`, `cospi`, `abs`, `sign`, `round`, `floor`, `ceil`, `fix`); and `transpose`, `ctranspose`, `reshape`, `permute`, `squeeze`, `flip`, `fliplr`, `flipud`, `circshift`, `repmat`, `repelem`.",
                "In binary arithmetic a single or double operand is first rounded to half, and logical, integer or text operands raise the function's `InvalidInput` error, such as `RunMat:mtimes:InvalidInput`. A function that returns complex results for real input, such as `log(half(-1))`, returns complex half.",
                "Reductions `sum`, `prod`, `mean`, `cumsum` and `dot` return half; pass `\"double\"` as the output type, as in `sum(H, \"double\")`, to keep the double result. Because the accumulation runs in double, `sum(half([2048 1 -1]))` is 2048, as the MathWorks reference shows. `min`, `max` and `sort` return half values; their index outputs are double. Relational operators (`==`, `~=`, `<`, `<=`, `>`, `>=`), `&`, `|`, `~`, `xor`, `any`, `all`, `isequal`, `isequaln`, `issorted`, `allfinite` and `anynan` compare the exact half values and return logical results.",
                "Concatenation builds a half array: `[H1 H2]`, `[H; 3]`, `horzcat`, `vertcat` and `cat` widen half operands exactly, concatenate in double and round once to half, so `[half(1) 0.1]` holds `half(0.1)`. Logical, single and double operands join a half array; an integer operand makes the result that integer class, as it does for double.",
                "`conv`, `conv2` and `colon` (`half(0):0.25:1`) first round single and double operands to half, compute in double and round the result to half; shape options such as `'same'` pass through. `fft`, `ifft`, `fft2`, `ifft2`, `fftn` and `ifftn` return complex half results; size and dimension arguments are unchanged. `chol` returns a half factor and a double failure index `p`; `lu` returns half factors. Plotting functions (`plot`, `scatter`, `bar`, `surf` and the other graphics functions) receive the values widened to double.",
                "`typecast(H, newtype)` reinterprets the binary16 bit patterns of a real or complex half vector, as for `uint16` data; `typecast(X, \"half\")` and `typecast(X, \"like\", H)` publish the bit patterns as half. For example, `typecast(half(1), \"uint16\")` is `uint16(15360)`.",
                "Lookup tables: `fixed.interp1`, `fixed.interp2`, `fixed.interp3` and `fixed.interpn` take half sample points, sample values, query points and `extrapval` (all inputs half), interpolate in double and round the result once to half. A half table mixed with single or double inputs raises `RunMat:fixed.interp1:ClassMismatch` (and the matching identifier for the other three).",
                "`fma(A,B,C)` rounds `A.*B+C` once to half, and `storedInteger(H)` returns the binary16 encodings as `uint16`.",
            ],
        }],
        examples: &[
            BuiltinExample {
            id: "convert",
            title: "Convert and widen a row",
            program: "H = half([1, 2]);\nY = double(H);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isa(H, 'half')); assert(isequal(Y, [1, 2]));",
            },
        },
            BuiltinExample {
                id: "operations",
                title: "Matrix arithmetic, reductions and relations",
                program: "H = half([1.5 -2; 3 0.25]);\nP = H * H;\ns = sum(H);\n[v, k] = sort(H(:));\nt = H < 1;\nb = typecast(half(1), \"uint16\");",
                display_output: None,
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isa(P, 'half') && isequal(double(P), [-3.75 -3.5; 5.25 -5.9375])); assert(isa(s, 'half') && isequal(double(s), [4.5 -1.75])); assert(isequal(double(v), [-2; 0.25; 1.5; 3]) && isequal(k, [3; 4; 1; 2])); assert(islogical(t)); assert(b == uint16(15360));",
                },
            },
        ],
        status: Some(BuiltinDocumentationStatus::Stable),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Complete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[BuiltinIntegerCapabilityDescriptor {
        form: "Y = half(integer_X)",
        inputs: &[BuiltinIntegerInputCapability {
            name: "X",
            classes: &ALL_INTEGER_CLASSES,
            availability: BuiltinIntegerInputAvailability::Documented,
            scalar_double: BuiltinIntegerScalarDoubleRule::NotApplicable,
            notes: "Use the exact original integer value to classify binary16 overflow.",
        }],
        computation_domain: BuiltinIntegerComputationDomain::FloatingPoint,
        output_class: BuiltinIntegerOutputClassRule::FunctionSpecific,
        overflow: BuiltinIntegerOverflowRule::NotApplicable,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::ElementwiseShapePreserving,
        notes: "Round finite integer values to binary16 and return signed infinity on binary16 overflow.",
    }],
    integer_audit: None,
    suppress_auto_output: false,
};
