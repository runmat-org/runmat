use crate::*;

const X: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "X",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Real single or double bases, including variables of a table or timetable.",
};
const N: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "N",
    description:
        "Real root degrees of compatible size. Negative bases require odd integer degrees.",
    ..X
};
const Y: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Y",
    description: "Real roots after implicit expansion.",
    ..X
};
pub const NTHROOT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "Y = nthroot(X, N)",
        inputs: &[X, N],
        outputs: &[Y],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.NTHROOT.INVALID_INPUT",
            identifier: Some("RunMat:nthroot:InvalidInput"),
            when: "An operand does not contain real floating-point data.",
            message: "nthroot: invalid input",
        },
        BuiltinErrorDescriptor {
            code: "RM.NTHROOT.DOMAIN",
            identifier: Some("RunMat:nthroot:Domain"),
            when: "A negative base has a degree other than an odd integer.",
            message: "nthroot: negative bases require odd integer degrees",
        },
        BuiltinErrorDescriptor {
            code: "RM.NTHROOT.SIZE",
            identifier: Some("RunMat:nthroot:SizeMismatch"),
            when: "Operand shapes or tabular labels are incompatible.",
            message: "nthroot: incompatible operands",
        },
        BuiltinErrorDescriptor {
            code: "RM.NTHROOT.OUTPUTS",
            identifier: Some("RunMat:nthroot:TooManyOutputs"),
            when: "More than one output was requested.",
            message: "nthroot: too many outputs",
        },
        BuiltinErrorDescriptor {
            code: "RM.NTHROOT.INTERNAL",
            identifier: Some("RunMat:nthroot:Internal"),
            when: "An array or provider operation failed.",
            message: "nthroot: evaluation failed",
        },
    ],
};
const DOCUMENTATION:BuiltinDocumentation=BuiltinDocumentation {
    authority:BuiltinDocumentationAuthority::Catalog,
    title:Some("nthroot"),slug:Some("nthroot"),
    summary:"Compute real roots of matching elements.",
    description:"Use nthroot to keep an odd root of a negative number real. A negative degree gives the reciprocal root.",
    keywords:&["nthroot","cube root","real roots"],related:&["sqrt","power","realsqrt"],
    sections:&[BuiltinDocumentationSection {heading:"Array inputs",paragraphs:&["Singleton dimensions expand to match the other operand. For tables and timetables, use a tabular first input. RunMat computes roots for each aligned variable. GPU arrays use host evaluation and return to the input provider."]}],
    examples:&[BuiltinExample {
        id:"cube",title:"Find real cube roots",program:"Y = nthroot([-27 0 8],3)",display_output:Some("Y = [-3 0 2]"),
        compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Portable,
        fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,
        verification:BuiltinExampleVerification::Assertions{source:"assert(max(abs(Y - [-3 0 2])) < 1e-12);"},
    }],
    ..BuiltinDocumentation::EMPTY
};
const INTEGER: BuiltinIntegerInputCapability = BuiltinIntegerInputCapability {
    name: "X",
    classes: &[],
    availability: BuiltinIntegerInputAvailability::Rejected,
    scalar_double: BuiltinIntegerScalarDoubleRule::NotApplicable,
    notes: "Use real floating-point data.",
};
pub const NTHROOT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "nthroot" },
    descriptor: &NTHROOT_DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Math(MathInferenceRule::Root(RootKind::Nth)),
        ..HYPOT_CATALOG_ENTRY.contract
    },
    placement: BuiltinPlacementContract {
        fusion: BuiltinFusionPolicy::Never,
        ..HYPOT_CATALOG_ENTRY.placement
    },
    extensions: &[],
    integer_capabilities: &[BuiltinIntegerCapabilityDescriptor {
        form: "Y = nthroot(X, N) with fixed-width integer input",
        inputs: &[
            INTEGER,
            BuiltinIntegerInputCapability {
                name: "N",
                ..INTEGER
            },
        ],
        output_class: BuiltinIntegerOutputClassRule::NotApplicable,
        notes: "Both operands require floating-point data.",
        ..HYPOT_INTEGER_CAPABILITIES[0]
    }],
    ..HYPOT_CATALOG_ENTRY
};
