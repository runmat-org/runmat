//! Cluster profiles: the default profile, saving cluster settings, and the
//! `NumWorkers` member of `parallel.cluster.Local`.
use super::*;
use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, EffectKind, ValueFact};

fn infer_dynamic(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_positional(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
    )
}

const CLUSTER_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "cluster",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A local cluster object that parcluster returned in this session.",
};
const PROFILE_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "profile",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Cluster profile name.",
};
const PROFILE_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "profile",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "Default profile name (character vector); the previous default when a new one is set.",
}];
const ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor {
        code: "RM.PROFILE.UNKNOWN",
        identifier: Some("RunMat:parallel:defaultProfile:UnknownProfile"),
        when: "parallel.defaultProfile names a profile that is neither Processes nor saved.",
        message: "profile does not exist",
    },
    BuiltinErrorDescriptor {
        code: "RM.PROFILE.STORE",
        identifier: Some("RunMat:parallel:ProfileStoreUnavailable"),
        when: "The application preference store that holds cluster profiles cannot be read or written.",
        message: "cluster profile store failed",
    },
    BuiltinErrorDescriptor {
        code: "RM.PROFILE.INVALID_CLUSTER",
        identifier: Some("RunMat:saveProfile:InvalidCluster"),
        when: "The first argument is not a local cluster object that parcluster returned in this session (saveAsProfile reports RunMat:saveAsProfile:InvalidCluster).",
        message: "a local cluster object is required",
    },
    BuiltinErrorDescriptor {
        code: "RM.PROFILE.INVALID_NAME",
        identifier: Some("RunMat:saveAsProfile:InvalidProfile"),
        when: "The profile name is not nonempty scalar text.",
        message: "profile name must be nonempty scalar text",
    },
    BuiltinErrorDescriptor {
        code: "RM.CLUSTER.NUM_WORKERS",
        identifier: Some("RunMat:parcluster:InvalidNumWorkers"),
        when: "NumWorkers is set to a value that is not a positive integer scalar, or exceeds the workers the local supervisor can run.",
        message: "NumWorkers must be a positive integer no larger than the local capacity",
    },
];
const DEFAULT_SIGNATURES: &[BuiltinSignatureDescriptor] = &[
    BuiltinSignatureDescriptor {
        label: "profile = parallel.defaultProfile",
        inputs: &[],
        outputs: PROFILE_OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "oldProfile = parallel.defaultProfile(newProfile)",
        inputs: &[PROFILE_INPUT],
        outputs: PROFILE_OUTPUT,
    },
];
const SAVE_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "saveProfile(cluster)",
    inputs: &[CLUSTER_INPUT],
    outputs: &[],
}];
const SAVE_AS_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "saveAsProfile(cluster, profile)",
    inputs: &[CLUSTER_INPUT, PROFILE_INPUT],
    outputs: &[],
}];
const MEMBER_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "value",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "NumWorkers (double), or the cluster after a set.",
}];
const GET_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "value = member(cluster)",
    inputs: &[CLUSTER_INPUT],
    outputs: MEMBER_OUTPUT,
}];
const SET_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "cluster = member(cluster, value)",
    inputs: &[
        CLUSTER_INPUT,
        BuiltinParamDescriptor {
            name: "value",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "New NumWorkers value.",
        },
    ],
    outputs: MEMBER_OUTPUT,
}];
macro_rules! profile_descriptor {
    ($name:ident, $signatures:ident, $policy:expr) => {
        const $name: BuiltinDescriptor = BuiltinDescriptor {
            signatures: $signatures,
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: $policy,
            errors: ERRORS,
        };
    };
}
profile_descriptor!(
    DEFAULT_DESCRIPTOR,
    DEFAULT_SIGNATURES,
    BuiltinCompletionPolicy::Public
);
profile_descriptor!(
    SAVE_DESCRIPTOR,
    SAVE_SIGNATURES,
    BuiltinCompletionPolicy::Public
);
profile_descriptor!(
    SAVE_AS_DESCRIPTOR,
    SAVE_AS_SIGNATURES,
    BuiltinCompletionPolicy::Public
);
profile_descriptor!(
    GET_DESCRIPTOR,
    GET_SIGNATURES,
    BuiltinCompletionPolicy::MethodOnly
);
profile_descriptor!(
    SET_DESCRIPTOR,
    SET_SIGNATURES,
    BuiltinCompletionPolicy::MethodOnly
);

const STORE_EFFECTS: [EffectKind; 4] = [
    EffectKind::EnvironmentRead,
    EffectKind::EnvironmentWrite,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection {
        heading: "Select the default profile",
        paragraphs: &[
            "`parallel.defaultProfile` returns the name of the default cluster profile as a character vector. The factory default is `'Processes'`. `oldProfile = parallel.defaultProfile(newProfile)` makes `newProfile` the default and returns the previous default. `newProfile` must be `'Processes'` (or its older name `'local'`) or a profile saved with `saveAsProfile`; any other name raises `RunMat:parallel:defaultProfile:UnknownProfile`.",
            "`parcluster` with no argument returns a cluster for the default profile, and `batch` uses the same default when no cluster or `Profile` is given.",
        ],
    },
    BuiltinDocumentationSection {
        heading: "Save cluster settings as a profile",
        paragraphs: &[
            "`c = parcluster; c.NumWorkers = 2;` changes the cluster object and sets `c.Modified` to true. `saveProfile(c)` saves the changed settings to the profile named by `c.Profile` and sets `c.Modified` to false. `saveAsProfile(c, 'Small')` saves them as a new profile named `Small`, replacing a saved profile of that name, and sets `c.Profile` to `'Small'`.",
            "`parcluster('Small')` and `batch(..., 'Profile', 'Small')` then select the local Processes supervisor with the saved settings. A profile saves `NumWorkers`, which must be a positive integer no larger than the workers the local supervisor can run; `batch` uses it for the `Pool` worker check.",
            "Profiles persist in the application preference store, the same store that `setpref` writes, so they survive the session. Hosts without a preference store report its capability error.",
        ],
    },
];
const EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "save-a-cluster-profile",
    title: "Save a cluster profile and make it the default",
    program: "c = parcluster;\nc.NumWorkers = 1;\nchanged = c.Modified;\nsaveAsProfile(c, 'OneWorker');\nold = parallel.defaultProfile('OneWorker');\nd = parcluster;\nparallel.defaultProfile(old);",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Native,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(changed); assert(~c.Modified); assert(strcmp(c.Profile, 'OneWorker')); assert(strcmp(d.Profile, 'OneWorker') && d.NumWorkers == 1);",
    },
}];

const fn documentation(name: &'static str, summary: &'static str) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(name),
        slug: Some(name),
        summary,
        description: summary,
        keywords: &["parallel", "cluster", "profile", "parcluster"],
        related: &["parcluster", "parallel.defaultProfile", "saveProfile", "saveAsProfile", "batch"],
        sections: SECTIONS,
        examples: EXAMPLES,
        example_exemption: None,
        faqs: &[],
        links: &[
            BuiltinDocumentationLink {
                label: "MATLAB R2026a parallel.defaultProfile",
                target: BuiltinDocumentationLinkTarget::External(
                    "https://www.mathworks.com/help/releases/R2026a/parallel-computing/parallel.defaultprofile.html",
                ),
            },
            BuiltinDocumentationLink {
                label: "MATLAB R2026a saveProfile",
                target: BuiltinDocumentationLinkTarget::External(
                    "https://www.mathworks.com/help/releases/R2026a/parallel-computing/saveprofile.html",
                ),
            },
            BuiltinDocumentationLink {
                label: "MATLAB R2026a saveAsProfile",
                target: BuiltinDocumentationLinkTarget::External(
                    "https://www.mathworks.com/help/releases/R2026a/parallel-computing/saveasprofile.html",
                ),
            },
        ],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Cluster profile store",
                target: BuiltinDocumentationLinkTarget::Source(
                    "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/parallel/cluster/profiles.rs",
                ),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "Cluster profile regressions",
                location: "crates/runmat-cli/tests/parallel_execution.rs",
            }],
            notes: &[],
        },
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
    }
}

const fn setter_documentation(name: &'static str) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(name),
        slug: Some(name),
        summary: "Executable set method of a parallel.cluster.Local property.",
        description: "MethodOnly target of the parallel.cluster.Local class: validates and sets the named property on the cluster handle and marks the cluster Modified.",
        keywords: &[
            "parcluster",
            "NumThreads",
            "PreferredPoolNumWorkers",
            "JobStorageLocation",
        ],
        related: &["parcluster", "saveProfile"],
        example_exemption: Some("MethodOnly cluster member; exercised through the public parcluster example."),
        ..BuiltinDocumentation::EMPTY
    }
}

const fn member_documentation(name: &'static str) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(name),
        slug: Some(name),
        summary: "Executable NumWorkers member of parallel.cluster.Local.",
        description: "MethodOnly target of the parallel.cluster.Local class: reads or sets NumWorkers on the cluster handle and marks the cluster Modified after a set.",
        keywords: &["parcluster", "NumWorkers"],
        related: &["parcluster", "saveProfile"],
        example_exemption: Some("MethodOnly cluster member; exercised through the public saveAsProfile example."),
        ..BuiltinDocumentation::EMPTY
    }
}

fn infer_scheduler(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut result = crate::catalog::inference::finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
        Vec::new(),
    );
    if !request.arguments.is_empty() {
        result
            .diagnostics
            .push(crate::catalog::inference::argument_error(
                "RM-SCHEDULER-ARITY",
                "The scheduler constructor accepts no inputs",
                0,
            ));
    }
    result
}
macro_rules! scheduler {
    ($entry:ident,$descriptor:ident,$sigs:ident,$name:literal,$launcher:literal)=>{
        const $sigs:&[BuiltinSignatureDescriptor]=&[BuiltinSignatureDescriptor{
            label:concat!("c = ",$name,"()"),inputs:&[],outputs:&[BuiltinParamDescriptor{description:"Cluster handle for independent jobs.",..CLUSTER_INPUT}]
        }];
        profile_descriptor!($descriptor,$sigs,BuiltinCompletionPolicy::Public);
        parallel_entry!($entry,$name,
            BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_scheduler)),
            BuiltinDocumentation{
                description:concat!("Set JobStorageLocation to an absolute shared directory with file locking. Configure ",$launcher," in the supervisor environment with the absolute path to a launcher that schedules its arguments and waits for completion. The arguments are the absolute RunMat executable and its driver mode. Preserve the supplied job environment and mount paths on the worker. For Slurm, the launcher can invoke srun for one task. Use createJob and createTask for independent work."),
                examples:&[BuiltinExample{id:"cluster",title:"Create a scheduler handle",program:concat!("c = ",$name,"();"),display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:concat!("assert(isa(c,'",$name,"'));")}}],
                ..documentation($name,"Create a cluster handle for independent jobs on a shared filesystem.")
            },
            $descriptor,BuiltinContractMaturity::Incomplete,BuiltinAsyncBehavior::NeverSuspends,BuiltinPurity::Impure,
            &[EffectKind::EnvironmentRead,EffectKind::MayThrow]
        );
    }
}
scheduler!(
    SLURM_ENTRY,
    SLURM_DESCRIPTOR,
    SLURM_SIGNATURES,
    "parallel.cluster.Slurm",
    "RUNMAT_SLURM_LAUNCHER"
);
scheduler!(
    GENERIC_ENTRY,
    GENERIC_DESCRIPTOR,
    GENERIC_SIGNATURES,
    "parallel.cluster.Generic",
    "RUNMAT_GENERIC_LAUNCHER"
);
const IMPORT_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "profile = parallel.importProfile(filename)",
    inputs: &[BuiltinParamDescriptor {
        name: "filename",
        description: "Path to a JSON or MAT file containing a cluster profile.",
        ..PROFILE_INPUT
    }],
    outputs: &[BuiltinParamDescriptor {
        description: "Name of the imported profile as a character vector.",
        ..PROFILE_OUTPUT[0]
    }],
}];
profile_descriptor!(
    IMPORT_DESCRIPTOR,
    IMPORT_SIGNATURES,
    BuiltinCompletionPolicy::Public
);
fn infer_import(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = vec![];
    if request.arguments.len() != 1 {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM-PROFILE-IMPORT-ARITY",
            "Expected one profile file",
            0,
        ));
    }
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        ValueFact::proven(
            runmat_types::ValueKindFact::Character,
            runmat_types::ShapeFact::from(vec![Some(1), None]),
            runmat_types::StorageFact::Dense,
        ),
        diagnostics,
    )
}
parallel_entry!(
 PARALLEL_IMPORT_PROFILE_CATALOG_ENTRY,
 "parallel.importProfile",
 BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_import)),
 BuiltinDocumentation{
 description:"Supply a JSON object or a MAT file containing one scalar struct. Set Name and Type (local, Processes, Slurm or Generic). Set JobStorageLocation to an absolute shared path for scheduler profiles. Optional fields are NumWorkers, NumThreads and PreferredPoolNumWorkers. A duplicate gets a numbered suffix. MLSETTINGS archives are unsupported.",
 ..documentation("parallel.importProfile","Save one cluster profile without changing the default.")
 },
 IMPORT_DESCRIPTOR,
 BuiltinContractMaturity::Incomplete,
 BuiltinAsyncBehavior::MaySuspend,
 BuiltinPurity::Impure,
 &[EffectKind::EnvironmentRead,EffectKind::EnvironmentWrite,EffectKind::FilesystemRead,EffectKind::MaySuspend,EffectKind::MayThrow]
);
const LIST_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "[profiles, defaultProfile] = parallel.listProfiles",
    inputs: &[],
    outputs: &[
        BuiltinParamDescriptor {
            name: "profiles",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Cell array of available profile names.",
        },
        BuiltinParamDescriptor {
            name: "defaultProfile",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Current default profile as a character vector.",
        },
    ],
}];
profile_descriptor!(
    LIST_DESCRIPTOR,
    LIST_SIGNATURES,
    BuiltinCompletionPolicy::Public
);

fn infer_list(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use runmat_types::*;
    let mut rule = CallContract::fixed(vec![
        ValueFact::unknown(DynamicReason::RuntimeValue),
        ValueFact::proven(
            ValueKindFact::Character,
            ShapeFact::from(vec![Some(1), None]),
            StorageFact::Dense,
        ),
    ]);
    rule.effects = entry.contract.effect_set();
    rule.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&rule, request);
    if !request.arguments.is_empty() {
        result
            .diagnostics
            .push(crate::catalog::inference::argument_error(
                "RM-PROFILE-LIST-INPUT",
                "parallel.listProfiles accepts no inputs",
                0,
            ));
    }
    result
}

parallel_entry!(
    PARALLEL_LIST_PROFILES_CATALOG_ENTRY,
    "parallel.listProfiles",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_list)),
    BuiltinDocumentation{
      examples:&[BuiltinExample{id:"list-profiles",title:"Find the default cluster profile",program:"[names, selected] = parallel.listProfiles;",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(iscell(names) && ischar(selected) && any(strcmp(names, selected)));"}}],
      ..documentation("parallel.listProfiles","List the available cluster profiles and return the current default. Processes is always available.")
    },
    LIST_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::DeterministicReadOnly,
    &[EffectKind::EnvironmentRead,EffectKind::MaySuspend,EffectKind::MayThrow]
);
parallel_entry!(
    PARALLEL_DEFAULT_PROFILE_CATALOG_ENTRY,
    "parallel.defaultProfile",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    documentation(
        "parallel.defaultProfile",
        "Return or set the default cluster profile."
    ),
    DEFAULT_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &STORE_EFFECTS
);
parallel_entry!(
    SAVE_PROFILE_BASE_ENTRY,
    "saveProfile",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    documentation(
        "saveProfile",
        "Save a cluster's changed settings to its profile."
    ),
    SAVE_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &STORE_EFFECTS
);
parallel_entry!(
    SAVE_AS_PROFILE_BASE_ENTRY,
    "saveAsProfile",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    documentation(
        "saveAsProfile",
        "Save a cluster's settings as a new profile."
    ),
    SAVE_AS_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &STORE_EFFECTS
);
parallel_entry!(
    CLUSTER_GET_NUM_WORKERS_CATALOG_ENTRY,
    "__runmat_cluster_get_num_workers",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    member_documentation("__runmat_cluster_get_num_workers"),
    GET_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::NeverSuspends,
    BuiltinPurity::Impure,
    &[EffectKind::EnvironmentRead, EffectKind::MayThrow]
);
parallel_entry!(
    CLUSTER_SET_NUM_WORKERS_CATALOG_ENTRY,
    "__runmat_cluster_set_num_workers",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    member_documentation("__runmat_cluster_set_num_workers"),
    SET_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::NeverSuspends,
    BuiltinPurity::Impure,
    &[EffectKind::EnvironmentWrite, EffectKind::MayThrow]
);
parallel_entry!(
    CLUSTER_GET_JOBS_CATALOG_ENTRY,
    "__runmat_cluster_get_jobs",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    member_documentation("__runmat_cluster_get_jobs"),
    GET_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::NeverSuspends,
    BuiltinPurity::Impure,
    &[EffectKind::EnvironmentRead, EffectKind::MayThrow]
);
parallel_entry!(
    CLUSTER_SET_NUM_THREADS_CATALOG_ENTRY,
    "__runmat_cluster_set_num_threads",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    setter_documentation("__runmat_cluster_set_num_threads"),
    SET_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::NeverSuspends,
    BuiltinPurity::Impure,
    &[EffectKind::EnvironmentWrite, EffectKind::MayThrow]
);
parallel_entry!(
    CLUSTER_SET_PREFERRED_POOL_CATALOG_ENTRY,
    "__runmat_cluster_set_preferred_pool_num_workers",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    setter_documentation("__runmat_cluster_set_preferred_pool_num_workers"),
    SET_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::NeverSuspends,
    BuiltinPurity::Impure,
    &[EffectKind::EnvironmentWrite, EffectKind::MayThrow]
);
parallel_entry!(
    CLUSTER_SET_JOB_STORAGE_CATALOG_ENTRY,
    "__runmat_cluster_set_job_storage_location",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_dynamic)),
    setter_documentation("__runmat_cluster_set_job_storage_location"),
    SET_DESCRIPTOR,
    BuiltinContractMaturity::Complete,
    BuiltinAsyncBehavior::NeverSuspends,
    BuiltinPurity::Impure,
    &[EffectKind::EnvironmentWrite, EffectKind::MayThrow]
);
// The save calls have no output, so a statement never sets ans.
pub const SAVE_PROFILE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    suppress_auto_output: true,
    ..SAVE_PROFILE_BASE_ENTRY
};
pub const SAVE_AS_PROFILE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    suppress_auto_output: true,
    ..SAVE_AS_PROFILE_BASE_ENTRY
};
