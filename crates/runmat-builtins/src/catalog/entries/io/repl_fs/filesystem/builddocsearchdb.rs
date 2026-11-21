//! Build a native RunMat index from an authored toolbox's HTML.

use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, EffectKind, ExecutionStackRequirement,
};

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "builddocsearchdb(folder)",
        inputs: &[BuiltinParamDescriptor {
            name: "folder",
            ty: BuiltinParamType::StringScalar,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Selected documentation folder, as a string scalar or character row vector.",
        }],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.BUILDDOCSEARCHDB.FOLDER",
            identifier: Some("RunMat:documentationSearch:LocalIndex"),
            when: "The folder is not selected, a source is invalid, or the selected filesystem cannot publish the index.",
            message: "Could not build the selected documentation index.",
        },
        BuiltinErrorDescriptor {
            code: "RM.BUILDDOCSEARCHDB.CONTEXT",
            identifier: Some("RunMat:builddocsearchdb:RuntimeContextUnavailable"),
            when: "The call has no active Runtime session.",
            message: "builddocsearchdb requires a selected Runtime session.",
        },
    ],
};

pub(super) const ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "builddocsearchdb",
    },
    category: "io/repl_fs",
    documentation: DOCUMENTATION,
    descriptor: &DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Complete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::RunMat,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::Filesystem,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::FilesystemRead,
            EffectKind::FilesystemWrite,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[CapabilityRequirement::Filesystem],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeOnly,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::HostRuntime,
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &[BuiltinBindingDeclaration {
        variant: "default",
        availability: BuiltinBindingAvailability::TargetConditional,
        owned_worker: BuiltinOwnedWorkerPolicy::Forbidden,
    }],
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "The sole input is folder text. The statement returns no value.",
    }),
    suppress_auto_output: true,
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostic = match request.arguments.as_slice() {
        [folder] if !super::super::text_input::scalar(folder) => Some(argument_error(
            "RM-CATALOG-BUILDDOCSEARCHDB-FOLDER",
            "builddocsearchdb requires a string scalar or character row vector",
            0,
        )),
        [_] => None,
        _ => Some(argument_error(
            "RM-CATALOG-BUILDDOCSEARCHDB-ARITY",
            "builddocsearchdb requires one folder argument",
            0,
        )),
    };
    finish_fixed_outputs(entry, request, vec![], diagnostic.into_iter().collect())
}

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("builddocsearchdb"),
    slug: Some("builddocsearchdb"),
    summary: "Build a RunMat search index for a toolbox's local HTML documentation.",
    description: "Call `builddocsearchdb(folder)` in a native RunMat session to write `runmat-helpsearch-v1.json` in the selected documentation folder. The call takes one string scalar or character row vector and returns no value.",
    keywords: &["builddocsearchdb", "toolbox", "documentation", "html", "search"],
    related: &["addpath", "fullfile"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Select the documentation folder",
            paragraphs: &[
                "Add the toolbox root to your RunMat search path. For a toolbox at `upslope` whose `info.xml` declares `<type>toolbox</type>` and an `html` help folder, run `addpath('upslope'); builddocsearchdb(fullfile('upslope', 'html'));` from the parent folder. The command form `builddocsearchdb ./upslope/html` selects the same relative folder.",
                "A relative folder must match the declared help location of a toolbox on the selected search path. For a standalone documentation folder without toolbox metadata, add that folder to the search path and pass its absolute path. A declaration cannot grant access outside its toolbox. RunMat does not index its installation documentation through this command.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Index contents and availability",
            paragraphs: &[
                "The index includes UTF-8 `.html` and `.htm` files in the selected folder and its subfolders. Each page must have a title and distinct body text. RunMat skips symlinks and existing MATLAB search index folders. It indexes text without running markup or scripts.",
                "The command replaces the index after the complete build succeeds. Run it again after editing the HTML. The selected native filesystem must support bounded reads and atomic replacement. This command is unavailable in the browser and in finite managed workspaces.",
                "An embedding application can search this index through the selected local documentation service. The command does not open a viewer or register the folder with the RunMat website's documentation search.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Use the same toolbox with MATLAB",
            paragraphs: &[
                "RunMat and MATLAB build separate search indexes from the same authored HTML. RunMat does not read, create or replace MATLAB's version-specific `helpsearch-v4` database. Run MATLAB's own command for the release that will search the toolbox in MATLAB.",
            ],
        },
    ],
    example_exemption: Some("The command needs an authored toolbox tree and a writable native filesystem. The selected Runtime fixture creates a toolbox and runs the public binding against it."),
    links: &[BuiltinDocumentationLink {
        label: "MathWorks builddocsearchdb reference",
        target: BuiltinDocumentationLinkTarget::External(
            "https://www.mathworks.com/help/matlab/ref/builddocsearchdb.html",
        ),
    }],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Selected documentation index and publication",
            target: BuiltinDocumentationLinkTarget::Source(
                "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/documentation_search/mod.rs",
            ),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Public call and selected toolbox ownership",
            location: "documentation_search::tests::selected_toolbox_folder_forms_require_authored_location_and_original_scope",
        }],
        notes: &[],
    },
    introduced: Some("0.7.3"),
    status: Some(BuiltinDocumentationStatus::Stable),
    ..BuiltinDocumentation::EMPTY
};
