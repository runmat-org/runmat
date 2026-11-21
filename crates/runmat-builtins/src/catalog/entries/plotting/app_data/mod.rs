use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, StructFact, ValueFact, ValueKindFact,
};

const OBJECT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "obj",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "One live graphics handle.",
};
const NAME: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "name",
    ty: BuiltinParamType::PropertyName,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Case-sensitive application-data name.",
};
const VALUE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "value",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Application value, with its original type.",
};
const FIELDS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "values",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Scalar struct with one field for each stored name.",
};
const ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor {
        code: "RM.APP_DATA.INVALID_ARGUMENTS",
        identifier: Some("RunMat:graphics:InvalidAppDataArguments"),
        when: "The object, name or argument count is invalid.",
        message: "Invalid graphics application-data arguments.",
    },
    BuiltinErrorDescriptor {
        code: "RM.APP_DATA.TOO_MANY_OUTPUTS",
        identifier: Some("RunMat:graphics:AppDataTooManyOutputs"),
        when: "The requested output count exceeds the signature.",
        message: "Too many output arguments.",
    },
];
pub const SETAPPDATA_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "setappdata(obj,name,value)",
        inputs: &[OBJECT, NAME, VALUE],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: ERRORS,
};
pub const GETAPPDATA_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "value = getappdata(obj,name)",
            inputs: &[OBJECT, NAME],
            outputs: &[VALUE],
        },
        BuiltinSignatureDescriptor {
            label: "values = getappdata(obj)",
            inputs: &[OBJECT],
            outputs: &[FIELDS],
        },
    ],
    ..SETAPPDATA_DESCRIPTOR
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use crate::catalog::inference::{argument_error, finish_fixed_outputs};
    let read = entry.identity.name == "getappdata";
    let count = request.arguments.len();
    let valid = if read {
        (1..=2).contains(&count)
    } else {
        count == 3
    };
    let diagnostics = if valid {
        vec![]
    } else {
        vec![argument_error(
            "RM.APP_DATA.INVALID_ARGUMENTS",
            if read {
                "expected an object and optional name"
            } else {
                "expected an object, name, and value"
            },
            0,
        )]
    };
    let outputs = if !read {
        vec![]
    } else if count == 1 {
        vec![ValueFact::scalar(ValueKindFact::Struct(
            StructFact::scalar(Default::default(), false),
        ))]
    } else {
        vec![ValueFact::unknown(DynamicReason::RuntimeValue)]
    };
    finish_fixed_outputs(entry, request, outputs, diagnostics)
}

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection {
        heading: "Choose an object and name",
        paragraphs: &[
            "Pass a single live handle, such as a figure, axes, chart, legend, text object, axis ruler, or app control. Use `groot` to share data at the graphics root within your session.",
            "Use a character vector or string scalar as the name. Start with an ASCII letter, then use ASCII letters, digits, or underscores up to `namelengthmax`. Names are case sensitive. Writing the same name on the same object replaces the value.",
            "Read the value by name or read the fields of the struct returned by `getappdata(obj)`. These names do not become graphics properties. RunMat retains GPU and distributed values as handles without gathering their data.",
        ],
    },
    BuiltinDocumentationSection {
        heading: "Lifetime and limits",
        paragraphs: &[
            "Deleting an object retires its data. For example, hiding a legend preserves its data, but deleting it with `legend('off')` does not. Clearing a figure keeps the figure's data and retires the data on removed children.",
            "An overwrite or close in the originating session releases revoked values before returning. Closure from another context can revoke the handle immediately, but physical cleanup must run in the originating session.",
            "Use the handle returned for the object. Retired axes and chart handles cannot address a replacement at the same position. When the session has a finite host-memory limit, RunMat charges storage and readback to it.",
        ],
    },
];

const SET_DOCS: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("setappdata"),
    slug: Some("setappdata"),
    summary: "Store a named value on a graphics object.",
    description: "Use `setappdata(obj,name,value)` to store a value that another callback can retrieve from the same graphics object with `getappdata`. The value keeps its type and shape.",
    keywords: &["graphics", "application data", "callback"],
    related: &["getappdata", "figure", "groot"],
    sections: SECTIONS,
    examples: &[BuiltinExample {
        id: "store-application-data",
        title: "Store a scale factor on the graphics root",
        program: "r = groot;\nsetappdata(r,'scaleFactor',2);\ns = getappdata(r,'scaleFactor');",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(s == 2);" },
    }],
    links: &[BuiltinDocumentationLink {
        label: "MathWorks setappdata reference",
        target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/matlab/ref/setappdata.html"),
    }],
    status: Some(BuiltinDocumentationStatus::Partial),
    ..BuiltinDocumentation::EMPTY
};

const GET_DOCS: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("getappdata"),
    slug: Some("getappdata"),
    summary: "Read a named value or all application data on a graphics object.",
    description: "`getappdata(obj,name)` returns the stored value in its original type and shape, or an empty array if the name is absent. `getappdata(obj)` returns a scalar struct whose fields are the stored names.",
    related: &["setappdata", "figure", "groot"],
    examples: &[BuiltinExample {
        id: "read-application-data",
        title: "Read the named fields from a graphics object",
        program: "r = groot;\nsetappdata(r,'scaleFactor',2);\nsetappdata(r,'enabled',true);\nsettings = getappdata(r);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(settings.scaleFactor == 2 && settings.enabled);" },
    }],
    links: &[BuiltinDocumentationLink {
        label: "MathWorks getappdata reference",
        target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/matlab/ref/getappdata.html"),
    }],
    ..SET_DOCS
};

pub const SETAPPDATA_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "setappdata" },
    documentation: SET_DOCS,
    descriptor: &SETAPPDATA_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        purity: BuiltinPurity::Impure,
        effects: &[
            runmat_types::EffectKind::UserInterface,
            runmat_types::EffectKind::MayThrow,
        ],
        ..crate::GROOT_CATALOG_ENTRY.contract
    },
    placement: BuiltinPlacementContract {
        residency: BuiltinResidencyPolicy::PreserveInputs,
        distributed: BuiltinDistributedPolicy::InspectHandles,
        ..crate::GROOT_CATALOG_ENTRY.placement
    },
    suppress_auto_output: true,
    ..crate::GROOT_CATALOG_ENTRY
};
pub const GETAPPDATA_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "getappdata" },
    documentation: GET_DOCS,
    descriptor: &GETAPPDATA_DESCRIPTOR,
    suppress_auto_output: false,
    ..SETAPPDATA_CATALOG_ENTRY
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&GETAPPDATA_CATALOG_ENTRY, &SETAPPDATA_CATALOG_ENTRY];
