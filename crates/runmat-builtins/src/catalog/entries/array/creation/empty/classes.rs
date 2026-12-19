//! `ClassName.empty` for numeric, logical and temporal receivers.
//! MATLAB reference: the double.empty, single.empty and logical.empty pages
//! ("Create empty array of class ...") in the MATLAB documentation.
use super::contract::{EMPTY_DESCRIPTOR, EMPTY_INTEGER_SIZE_INPUT, EMPTY_STATIC_EXTENSIONS};
use crate::*;

macro_rules! class_empty_entry {
    ($const_name:ident, $name:literal, $infer:path, $summary:literal, $description:literal, $program:literal, $assertions:literal) => {
        pub const $const_name: BuiltinCatalogEntry = BuiltinCatalogEntry {
            audience: BuiltinCatalogAudience::Public,
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: BuiltinCatalogIdentity { name: $name },
            category: "array/creation",
            documentation: BuiltinDocumentation {
                title: Some($name),
                slug: Some($name),
                summary: $summary,
                description: $description,
                examples: &[BuiltinExample {
                    id: "shape",
                    title: "Create a shaped empty array",
                    program: $program,
                    display_output: None,
                    compatibility: BuiltinExampleCompatibility::Matlab,
                    harness: BuiltinExampleHarness::Portable,
                    fixture: BuiltinExampleFixture::None,
                    requirements: BuiltinExampleRequirements::NONE,
                    verification: BuiltinExampleVerification::Assertions {
                        source: $assertions,
                    },
                }],
                ..super::documentation::DOCUMENTATION
            },
            descriptor: &EMPTY_DESCRIPTOR,
            contract: BuiltinContractDeclaration {
                maturity: BuiltinContractMaturity::Complete,
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                    $infer,
                )),
                compatibility: BuiltinCompatibility::Matlab,
                async_behavior: BuiltinAsyncBehavior::MaySuspend,
                purity: BuiltinPurity::Pure,
                semantic_kind: BuiltinSemanticKind::General,
                workspace_effect: None,
                environment_effect: None,
                effects: &[
                    runmat_types::EffectKind::MaySuspend,
                    runmat_types::EffectKind::MayThrow,
                ],
                capabilities: &[],
            },
            placement: BuiltinPlacementContract {
                preparation: BuiltinOperandPreparation::RuntimeOwned,
                portability: BuiltinPortability::NativeAndWasm,
                accelerator: BuiltinAcceleratorPolicy::Optional,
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
            extensions: &EMPTY_STATIC_EXTENSIONS,
            integer_capabilities: &[BuiltinIntegerCapabilityDescriptor {
                form: concat!("A = ", $name, "(sz1, ..., szN) or ", $name, "(sizeVector)"),
                inputs: &[EMPTY_INTEGER_SIZE_INPUT],
                computation_domain: BuiltinIntegerComputationDomain::Structural,
                output_class: BuiltinIntegerOutputClassRule::FunctionSpecific,
                overflow: BuiltinIntegerOverflowRule::Error,
                backend: BuiltinIntegerBackendRule::GatherFallback,
                overload: BuiltinIntegerOverloadKind::StructuralParameter,
                notes: "Integer sizes define the shape, not the output class. At least one normalized dimension must be zero. Resident size controls use the separate RunMat extension.",
            }],
            integer_audit: None,
            suppress_auto_output: false,
        };
    };
}

class_empty_entry!(
    DOUBLE_EMPTY_CATALOG_ENTRY,
    "double.empty",
    super::inference::infer_double,
    "Create an empty double array.",
    "Use `double.empty` for a 0-by-0 double array, as MATLAB's double.empty does. Pass separate dimensions or a size vector to set the shape. At least one dimension must be zero.",
    "A = double.empty(0, 3);",
    "assert(isempty(A)); assert(isequal(size(A), [0 3])); assert(strcmp(class(A), \"double\"));"
);
class_empty_entry!(
    SINGLE_EMPTY_CATALOG_ENTRY,
    "single.empty",
    super::inference::infer_single,
    "Create an empty single-precision array.",
    "Use `single.empty` for a 0-by-0 single array. Pass separate dimensions or a size vector to set the shape. At least one dimension must be zero.",
    "A = single.empty(3, 0);",
    "assert(isempty(A)); assert(isequal(size(A), [3 0])); assert(strcmp(class(A), \"single\"));"
);
class_empty_entry!(
    LOGICAL_EMPTY_CATALOG_ENTRY,
    "logical.empty",
    super::inference::infer_logical,
    "Create an empty logical array.",
    "Use `logical.empty` for a 0-by-0 logical array. Pass separate dimensions or a size vector to set the shape. At least one dimension must be zero.",
    "A = logical.empty(0, 1);",
    "assert(isempty(A)); assert(isequal(size(A), [0 1])); assert(islogical(A));"
);
class_empty_entry!(
    DATETIME_EMPTY_CATALOG_ENTRY,
    "datetime.empty",
    super::inference::infer_datetime,
    "Create an empty datetime array.",
    "Use `datetime.empty` for a 0-by-0 array. Pass dimensions or a size vector with at least one zero to set the shape.",
    "A = datetime.empty(0, 3);",
    "assert(isempty(A)); assert(isequal(size(A), [0 3])); assert(isa(A, 'datetime'));"
);
class_empty_entry!(
    DURATION_EMPTY_CATALOG_ENTRY,
    "duration.empty",
    super::inference::infer_duration,
    "Create an empty duration array.",
    "Use `duration.empty` for a 0-by-0 array. Pass dimensions or a size vector with at least one zero to set the shape.",
    "A = duration.empty(0, 3);",
    "assert(isempty(A)); assert(isequal(size(A), [0 3])); assert(isa(A, 'duration'));"
);
