use std::collections::BTreeMap;

use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    standard, CallInference, CallRequest, ObjectFact, ShapeFact, StorageFact, ValueFact,
    ValueKindFact,
};

pub const TALL_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TALL.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:tall:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "tall: too many output arguments",
};

pub const TALL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "T = tall(A)",
        inputs: &[BuiltinParamDescriptor {
            name: "A",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Dense host numeric or logical array, table, timetable, or row-wise arrayDatastore over one of these sources with OutputType='same'.",
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "T",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Tall value retaining the source's original class and shape.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[TALL_TOO_MANY_OUTPUTS],
};

pub const TALL_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "tall" },
    category: "table",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("tall"),
        slug: Some("tall"),
        summary: "Retain a host array or row-wise arrayDatastore until you gather it.",
        description: "`T = tall(A)` retains a host value in the current session. Use `gather(T)` to recover its class, shape, and values.",
        keywords: &["tall", "deferred", "gather", "table"],
        related: &["gather", "arrayDatastore", "table", "timetable"],
        sections: &[BuiltinDocumentationSection {
            heading: "Supported inputs and operations",
            paragraphs: &[
                "Pass a dense host numeric or logical array, a table, or a timetable. The tall value shares the source data until you gather it.",
                "To use a datastore for one of those sources, create `ds = arrayDatastore(A,'OutputType','same')` and call `T = tall(ds)`. Use iteration dimension 1. Gather returns the complete source in row order without changing its class.",
                "In an unrestricted session with an existing pinned input selection, a file-mode `fileDatastore` over explicit files can use its selected reader. With default nonuniform output, each file contributes one cell. `tall(ds)` does not read the files or invoke the reader; `gather(tail(T,k))` reads every file and keeps only the trailing `k` cells.",
                "For UniformRead=true, native host array batches must have compatible trailing dimensions, class and complexity. Gather concatenates retained rows using the native array concatenation engine. The result class is unknown before executing the reader. With ReadMode='partialfile', the selected reader receives file name and userdata and returns a batch, next userdata and a scalar logical done flag. The initial userdata is an empty double matrix for each file.",
                "Gather the value before saving it, querying its size, or applying a table predicate. Uniform tabular or custom-object batches, nonuniform partial-file output, other datastore sources, and finite-managed tall execution remain unsupported.",
            ],
        }],
        examples: &[BuiltinExample {
            id: "gather-in-memory-source",
            title: "Gather a tall array",
            program: "T = tall(single([1;2])); A = gather(T);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(strcmp(class(T), 'tall')); assert(isequal(A, single([1;2])));",
            },
        }],
        example_exemption: None,
        faqs: &[],
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a tall reference",
            target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/tall.tall.html"),
        }],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Tall source ownership and gather",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/builtins/tall.rs"),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "Compiled tall and gather calls",
                location: "crates/runmat-vm/tests/tables_timetables.rs",
            }],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Partial),
    },
    descriptor: &TALL_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[],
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
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "The deferred plan retains the original integer source and performs no arithmetic or type conversion.",
    }),
    suppress_auto_output: false,
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if request.arguments.len() == 1 {
        Vec::new()
    } else {
        vec![argument_error(
            "RM-TALL-ARITY",
            "expected exactly one input",
            0,
        )]
    };
    let fact = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(standard::TALL.owned()),
            properties: BTreeMap::new(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Unknown,
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, fact, diagnostics)
}
