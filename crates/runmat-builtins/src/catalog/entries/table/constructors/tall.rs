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
            description: "Dense host numeric, logical, string, character, or cell array; table or timetable; a row-wise arrayDatastore with OutputType='same'; a fileDatastore over selected immutable locations; or a parquetDatastore over selected immutable files.",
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
        summary: "Defer work on a host array or selected datastore until you gather it.",
        description: "`T = tall(A)` retains a host value in the current session. Use `gather(T)` to recover its class, shape, and values.",
        keywords: &["tall", "deferred", "gather", "table"],
        related: &["gather", "arrayDatastore", "fileDatastore", "parquetDatastore", "table", "timetable", "tail", "extract", "uplus", "uminus"],
        sections: &[
            BuiltinDocumentationSection {
            heading: "Supported inputs and operations",
            paragraphs: &[
                "Pass a dense host numeric, logical, string, character, or cell array, a table, or a timetable. The tall value shares the source data until you gather it.",
                "To use a datastore for one of those sources, create `ds = arrayDatastore(A,'OutputType','same')` and call `T = tall(ds)`. Use iteration dimension 1. Gathering `T` returns the source in row order without changing its class.",
                "Use `+T`, `-T`, or `tail(T,k)` to record operations without computing them. For example, `gather(tail(-T,4))` negates the values and returns the last four rows. Each operation uses the same class rules as it does on an ordinary array.",
                "Use `extract(T,selector)` to defer extraction from a string array, character vector, or cell array of character vectors. For a row-wise arrayDatastore, gather evaluates the transform in row batches using ReadSize.",
                "In an unrestricted session with an existing pinned input selection, use `fileDatastore` with file or folder paths and an exact selected reader. RunMat resolves the source files from the original immutable inventory and calls the reader under that selection with filesystem writes disabled. Folder discovery honors `FileExtensions` and `IncludeSubfolders`. RunMat visits the locations in input order and each folder's entries in pinned inventory order.",
                "A path can include a `*` wildcard in its final name, such as `measurements/*.csv`. Matching folders are treated like explicit folder paths. Wildcards in parent directory names, recursive `**` patterns, URLs, and FileSet/DsFileSet locations are unavailable on this route.",
                "With default nonuniform output in file mode, each file contributes one cell. `tall(ds)` does not enumerate folders, read files or invoke the reader. `gather(tail(T,k))` reads every selected file and keeps only the trailing `k` cells.",
                "With `UniformRead=true`, each reader result must have compatible class, complexity and trailing dimensions. A table or timetable matches columns by variable name; the first batch sets the variable order. Tables need unnamed rows. Timetables need compatible civil datetime or duration row times. RunMat learns the batch class when it runs the reader.",
                "Uniform results and table variables can use native host arrays, built-in temporal arrays with matching formats, or categorical arrays with matching ordering and protection. Unprotected categorical batches contribute categories in source order, even if the final suffix omits their rows.",
                "With `ReadMode='partialfile'` and `UniformRead=true`, the reader receives a file name and userdata. It returns the batch, the next userdata, and a scalar logical done flag. RunMat starts each file with an empty double matrix as userdata. Keep returning `false` to read another batch from the same file.",
                "A native, unrestricted session with an immutable range-capable provider can gather tables or timetables from a `parquetDatastore` over selected files or folders. The first file binds variable names, selected columns and row times. Gather decodes one row group at a time and `gather(tail(T,k))` retains the last `k` rows. File, row-group, and positive integer `ReadSize` settings preserve the same gathered row order.",
                "Gather the value before saving it, querying its size, or applying a table predicate. Finite-managed tall execution, file-backed unary arithmetic, nonuniform partial-file output, other datastore sources, and custom-object batches are unavailable.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Remote locations",
            paragraphs: &["A location may be a remote folder, file or wildcard pattern given by its full URL: `s3://bucket/path`, `wasbs://container@account/path`, `gs://bucket/path`, `hdfs:///path` or `hdfs://host:port/path`, and `runmat-server://org/project/path` for a RunMat server project. The host that starts the run lists \
                the remote objects in the run's immutable input inventory with each object's version (its ETag or generation, its modification time and length on HDFS, or the server's content hash). Reads use that version: object stores answer with `If-Match` where the service supports it; otherwise RunMat compares \
                the version before and after each read. A remote object that changed after the run started fails the read with an error that names it; run again to read the new version. A remote location that the inventory does not list is refused inside the run, as an unlisted local file is. Credentials come from the \
                environment variables listed in Work with Remote Data (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_DEFAULT_REGION`; `MW_WASB_SAS_TOKEN` or `MW_WASB_SECRET_KEY`; the Hadoop installation variables), plus `GOOGLE_APPLICATION_CREDENTIALS` for `gs://` and `RUNMAT_SERVER_URL` and \
                `RUNMAT_API_KEY` for `runmat-server://`."],
        },
        ],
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
