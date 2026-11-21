use crate::*;
use runmat_types::*;

const RELEASE_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "release",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Full release name RYYYYa or RYYYYb.",
};
const STAGE_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "stage",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "release or prerelease.",
};
const UPDATE_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "update",
    ty: BuiltinParamType::NumericScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Nonnegative integer numeric scalar.",
};

pub const MATLAB_RELEASE_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MATLAB_RELEASE.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:matlabRelease:TooManyOutputs"),
    when: "The caller requests more than one output.",
    message: "matlabRelease: too many output arguments",
};

pub const MATLAB_RELEASE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor { label: "info = matlabRelease", inputs: &[], outputs: &[BuiltinParamDescriptor { name: "info", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None, description: "matlabRelease value object with read-only Release, Stage, Update and Date properties." }] }],
    output_mode: BuiltinOutputMode::Fixed, completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[MATLAB_RELEASE_TOO_MANY_OUTPUTS, BuiltinErrorDescriptor { code: "RM.MATLAB_RELEASE.INVALID_INPUT", identifier: Some("RunMat:matlabRelease:InvalidArgument"), when: "Any input is supplied.", message: "matlabRelease: expected no inputs" }],
};
const RELEASE_COMPARISON_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "tf",
    ty: BuiltinParamType::LogicalArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Logical scalar comparison with the compatibility baseline.",
}];
pub const IS_MATLAB_RELEASE_OLDER_THAN_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.IS_MATLAB_RELEASE_OLDER_THAN.TOO_MANY_OUTPUTS",
        identifier: Some("RunMat:isMATLABReleaseOlderThan:TooManyOutputs"),
        when: "The caller requests more than one output.",
        message: "isMATLABReleaseOlderThan: too many output arguments",
    };
pub const IS_MATLAB_RELEASE_OLDER_THAN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "tf = isMATLABReleaseOlderThan(release)",
            inputs: &[RELEASE_INPUT],
            outputs: RELEASE_COMPARISON_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "tf = isMATLABReleaseOlderThan(release,stage)",
            inputs: &[RELEASE_INPUT, STAGE_INPUT],
            outputs: RELEASE_COMPARISON_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "tf = isMATLABReleaseOlderThan(release,stage,update)",
            inputs: &[RELEASE_INPUT, STAGE_INPUT, UPDATE_INPUT],
            outputs: RELEASE_COMPARISON_OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        IS_MATLAB_RELEASE_OLDER_THAN_TOO_MANY_OUTPUTS,
        BuiltinErrorDescriptor {
            code: "RM.IS_MATLAB_RELEASE_OLDER_THAN.INVALID_INPUT",
            identifier: Some("RunMat:isMATLABReleaseOlderThan:InvalidArgument"),
            when: "Release, stage, update or argument count is invalid.",
            message: "isMATLABReleaseOlderThan: invalid release comparison arguments",
        },
    ],
};

fn release_infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let date = ValueFact::scalar(ValueKindFact::Object(ObjectFact {
        class: None,
        runtime_class: Some(standard::DATETIME.owned()),
        properties: Default::default(),
        properties_complete: false,
        handle_semantics: Some(false),
    }));
    let output = ValueFact::scalar(ValueKindFact::Object(ObjectFact {
        class: None,
        runtime_class: Some(standard::MATLAB_RELEASE.owned()),
        properties: [
            ("Release".into(), ValueFact::scalar(ValueKindFact::String)),
            ("Stage".into(), ValueFact::scalar(ValueKindFact::String)),
            (
                "Update".into(),
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
            ),
            ("Date".into(), date),
        ]
        .into_iter()
        .collect(),
        properties_complete: true,
        handle_semantics: Some(false),
    }));
    let mut contract = CallContract::fixed(vec![output]);
    contract.effects = entry.contract.effect_set();
    let mut result = infer_call(&contract, request);
    if !request.arguments.is_empty() {
        result
            .diagnostics
            .push(crate::catalog::inference::argument_error(
                "RM.MATLAB_RELEASE.ARITY",
                "expected no inputs",
                0,
            ));
    }
    result
}

fn comparison_infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut contract = CallContract::fixed(vec![ValueFact::scalar(ValueKindFact::Logical)]);
    contract.effects = entry.contract.effect_set();
    let mut result = infer_call(&contract, request);
    let is_resident = |argument: &ValueFact| {
        matches!(
            argument.residency,
            ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
        )
    };
    if !(1..=3).contains(&request.arguments.len()) {
        result
            .diagnostics
            .push(crate::catalog::inference::argument_error(
                "RM.RELEASE_COMPARISON.ARITY",
                "expected one to three inputs",
                0,
            ));
    }
    for (index, argument) in request.arguments.iter().take(2).enumerate() {
        if !matches!(
            argument.kind,
            ValueKindFact::Unknown | ValueKindFact::String | ValueKindFact::Character
        ) || is_resident(argument)
            || crate::catalog::inference::known_invalid_text_scalar(argument)
        {
            result
                .diagnostics
                .push(crate::catalog::inference::argument_error(
                    "RM.RELEASE_COMPARISON.TEXT",
                    "expected host text scalar",
                    index,
                ));
        }
    }
    if let Some(argument) = request.arguments.get(2) {
        if !matches!(
            argument.kind,
            ValueKindFact::Unknown
                | ValueKindFact::Numeric(NumericFact {
                    domain: NumericDomain::Real,
                    ..
                })
        ) || is_resident(argument)
            || argument
                .shape
                .element_count()
                .is_some_and(|count| count != 1)
        {
            result
                .diagnostics
                .push(crate::catalog::inference::argument_error(
                    "RM.RELEASE_COMPARISON.UPDATE",
                    "expected host numeric scalar update",
                    2,
                ));
        }
    }
    result
}

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("matlabRelease"), slug: Some("matlabRelease"),
    summary: "Read the active MATLAB compatibility release baseline.",
    description: "`info = matlabRelease` returns the RunMat compatibility baseline in a value object with read-only `Release`, `Stage`, `Update`, and `Date` properties. The baseline is R2026a, stage `release`, update 0. RunMat does not inspect an installed copy of MATLAB.",
    keywords: &["matlabRelease", "compatibility", "release"], related: &["isMATLABReleaseOlderThan", "version"],
    sections: &[BuiltinDocumentationSection { heading: "Build date", paragraphs: &["`info.Date` is March 21, 2026, the build date recorded for R2026a Update 0. It is a scalar datetime."] }, BuiltinDocumentationSection { heading: "Save and load", paragraphs: &["RunMat MAT files preserve the release, stage, update number, and build date you saved. Loading a result keeps those values even if the active compatibility target has changed. Restoring this object from a MAT file requires an unrestricted host workspace."] }, BuiltinDocumentationSection { heading: "Host memory", paragraphs: &["In a finite workspace, the result and its properties use the selected session's memory allowance."] }],
    examples: &[BuiltinExample { id: "release-info", title: "Inspect the compatibility baseline", program: "info = matlabRelease;", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isa(info, 'matlabRelease')); assert(isstring(info.Release)); assert(isstring(info.Stage)); assert(isa(info.Update, 'double')); assert(isdatetime(info.Date));" } }],
    links: &[BuiltinDocumentationLink { label: "MathWorks R2026a matlabRelease reference", target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlabrelease.html") }],
    faqs: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Runtime implementation",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/introspection/runtime_compat.rs"),
        }],
        verification: &[
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Typed read-only fields, managed allocation and MAT round trips",
                location: "crates/runmat-runtime/src/builtins/introspection/runtime_compat/tests.rs",
            },
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "Compiled release queries and result types",
                location: "crates/runmat-vm/tests/functions.rs",
            },
        ],
        notes: &["Build date from VersionInfo.xml in the MathWorks R2026a Update 0 archive (build 26.1.0.3203278)."],
    },
    status: Some(BuiltinDocumentationStatus::Stable),
    ..super::documentation_version::VERSION_DOCUMENTATION
};

pub const MATLAB_RELEASE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "matlabRelease",
    },
    descriptor: &MATLAB_RELEASE_DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Complete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(release_infer)),
        ..super::VERSION_CATALOG_ENTRY.contract
    },
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes:
            "No inputs; properties contain strings, double update number and datetime build date.",
    }),
    ..super::VERSION_CATALOG_ENTRY
};

pub const IS_MATLAB_RELEASE_OLDER_THAN_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "isMATLABReleaseOlderThan" }, descriptor: &IS_MATLAB_RELEASE_OLDER_THAN_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        title: Some("isMATLABReleaseOlderThan"), slug: Some("isMATLABReleaseOlderThan"),
        summary: "Check whether RunMat targets an earlier MATLAB release.",
        description: "`tf = isMATLABReleaseOlderThan(release)` returns a logical scalar. It is true when RunMat's compatibility release comes before the requested release. Add `stage` to compare stages within the same release, or add `update` as the third argument to compare update numbers within the same release and stage.",
        keywords: &["isMATLABReleaseOlderThan", "release", "compatibility"], related: &["matlabRelease", "verLessThan"],
        sections: &[BuiltinDocumentationSection { heading: "Release, stage, and update", paragraphs: &[
            "Use the full release name, such as `R2026a`. The stage is `prerelease` or `release`, in that order. Supply these as string scalars or character vectors.",
            "Supply the update as a real, nonnegative whole-number scalar on the host. Integer values keep their full range. Device and remote inputs are rejected without fetching their data.",
            "RunMat compares against its compatibility target, not a local MATLAB installation. Use `matlabRelease` to inspect the target.",
        ] }],
        examples: &[BuiltinExample { id: "compare-release", title: "Check the compatibility baseline", program: "older = isMATLABReleaseOlderThan('R2026b');", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(islogical(older)); assert(isscalar(older));" } }],
        links: &[BuiltinDocumentationLink { label: "MathWorks R2026a comparison reference", target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/ismatlabreleaseolderthan.html") }],
        evidence: BuiltinDocumentationEvidence {
            implementation: DOCUMENTATION.evidence.implementation,
            verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Release ordering, input validation and managed workspace", location: "crates/runmat-runtime/src/builtins/introspection/runtime_compat/tests.rs" }],
            notes: &[],
        },
        status: Some(BuiltinDocumentationStatus::Partial),
        ..DOCUMENTATION
    },
    contract: BuiltinContractDeclaration { maturity: BuiltinContractMaturity::Complete, inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(comparison_infer)), ..super::VERSION_CATALOG_ENTRY.contract },
    integer_audit: None,
    integer_capabilities: &[BuiltinIntegerCapabilityDescriptor {
        form: "tf = isMATLABReleaseOlderThan(release,stage,integer_update)",
        inputs: &[BuiltinIntegerInputCapability { name: "update", classes: &ALL_INTEGER_CLASSES, availability: BuiltinIntegerInputAvailability::Documented, scalar_double: BuiltinIntegerScalarDoubleRule::Allowed, notes: "Nonnegative scalar update numbers; host integer values are compared against the small baseline update without loss of ordering." }],
        computation_domain: BuiltinIntegerComputationDomain::Structural,
        output_class: BuiltinIntegerOutputClassRule::FunctionSpecific,
        overflow: BuiltinIntegerOverflowRule::Error,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::ScalarOnly,
        notes: "Integer updates are numeric scalar controls. Negative values and resident controls reject; output is one logical scalar.",
    }],
    ..super::VERSION_CATALOG_ENTRY
};
