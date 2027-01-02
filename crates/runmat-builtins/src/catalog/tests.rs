use super::*;
use crate::{BuiltinAsyncBehavior, BuiltinCompatibility, BuiltinPurity, BuiltinSemanticKind};
use runmat_types::{CapabilityRequirement, ClassIdentity, EffectKind};

const OUTPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "Y",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Result.",
}];
const SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "Y = pilot()",
    inputs: &[],
    outputs: &OUTPUTS,
}];
const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    summary: "Pilot builtin.",
    keywords: &["pilot"],
    related: &[],
    introduced: None,
    status: None,
    examples: &[],
    ..BuiltinDocumentation::EMPTY
};
const PLACEMENT: BuiltinPlacementContract = BuiltinPlacementContract {
    preparation: crate::BuiltinOperandPreparation::RuntimeOwned,
    portability: BuiltinPortability::NativeAndWasm,
    accelerator: BuiltinAcceleratorPolicy::Optional,
    residency: BuiltinResidencyPolicy::PreserveInputs,
    fusion: BuiltinFusionPolicy::Candidate,
    distributed: crate::BuiltinDistributedPolicy::Unsupported,
};
const LINK: BuiltinLinkContract = BuiltinLinkContract {
    reachability: BuiltinReachability::Always,
    policy: BuiltinLinkPolicy::PortableRuntime,
    execution_stack: runmat_types::ExecutionStackRequirement::Any,
    artifact_dependencies: &[],
};
const EFFECTS: [EffectKind; 1] = [EffectKind::MayThrow];
const CAPABILITIES: [CapabilityRequirement; 1] = [CapabilityRequirement::HostRuntime];

const PILOT_ID: BuiltinCatalogIdentity = BuiltinCatalogIdentity { name: "pilot" };
const PILOT_BINDINGS: [BuiltinBindingDeclaration; 1] = [BuiltinBindingDeclaration {
    variant: "default",
    availability: BuiltinBindingAvailability::Required,
    owned_worker: BuiltinOwnedWorkerPolicy::Forbidden,
}];
const PILOT: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: crate::BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: PILOT_ID,
    category: "test",
    documentation: DOCUMENTATION,
    descriptor: &DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Complete,
        inference_rule: BuiltinInferenceRule::Array(ArrayInferenceRule::Creation(
            ArrayCreationInferenceRule::Full,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &EFFECTS,
        capabilities: &CAPABILITIES,
    },
    placement: PLACEMENT,
    link: LINK,
    bindings: &PILOT_BINDINGS,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};

const SECOND_ID: BuiltinCatalogIdentity = BuiltinCatalogIdentity { name: "second" };
const SECOND_BINDINGS: [BuiltinBindingDeclaration; 1] = [BuiltinBindingDeclaration {
    variant: "default",
    availability: BuiltinBindingAvailability::Required,
    owned_worker: BuiltinOwnedWorkerPolicy::Forbidden,
}];
const SECOND: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: crate::BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: SECOND_ID,
    bindings: &SECOND_BINDINGS,
    ..PILOT
};

#[test]
fn owned_host_cpu_admission_is_only_on_the_declared_qz_family() {
    for name in ["qz", "ordqz", "ordeig"] {
        let entry = builtin_catalog_entry_by_name(name).expect("QZ canonical entry");
        assert_eq!(
            entry.bindings[0].owned_worker,
            BuiltinOwnedWorkerPolicy::PortableHostCpu,
            "{name}"
        );
    }
    let schur = builtin_catalog_entry_by_name("schur").expect("ordinary Schur entry");
    assert_eq!(
        schur.bindings[0].owned_worker,
        BuiltinOwnedWorkerPolicy::Forbidden
    );
}

const FIXTURE_PILOT: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Fixture,
    ..PILOT
};

const FIXTURE_ALIAS: BuiltinCatalogAlias = BuiltinCatalogAlias::with_provenance(
    "fixturePilotAlias",
    "pilot",
    BuiltinCatalogProvenance::new(file!(), module_path!()),
);
const PILOT_ALIAS: BuiltinCatalogAlias = BuiltinCatalogAlias::with_provenance(
    "pilotAlias",
    "pilot",
    BuiltinCatalogProvenance::new(file!(), module_path!()),
);

const FINGERPRINT_FILES: &[BuiltinFilesystemEntry] = &[BuiltinFilesystemEntry::File {
    relative_path: "input.txt",
    content: BuiltinFixtureContent::Utf8("value"),
}];
const FINGERPRINT_EXAMPLE_NONE: BuiltinExample = BuiltinExample {
    id: "fixture",
    title: "Fixture",
    program: "value = 1;",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Succeeds,
};
const FINGERPRINT_EXAMPLE_FILESYSTEM: BuiltinExample = BuiltinExample {
    fixture: BuiltinExampleFixture::Filesystem(BuiltinFilesystemFixture {
        id: BuiltinExampleFixtureId {
            local_name: "fixture",
        },
        root: BuiltinFilesystemRoot::IsolatedWorkspace,
        entries: FINGERPRINT_FILES,
    }),
    ..FINGERPRINT_EXAMPLE_NONE
};
const FINGERPRINT_DOCUMENTATION_NONE: BuiltinDocumentation = BuiltinDocumentation {
    examples: &[FINGERPRINT_EXAMPLE_NONE],
    ..DOCUMENTATION
};
const FINGERPRINT_DOCUMENTATION_FILESYSTEM: BuiltinDocumentation = BuiltinDocumentation {
    examples: &[FINGERPRINT_EXAMPLE_FILESYSTEM],
    ..DOCUMENTATION
};
const FINGERPRINT_ENTRY_NONE: BuiltinCatalogEntry = BuiltinCatalogEntry {
    documentation: FINGERPRINT_DOCUMENTATION_NONE,
    ..PILOT
};
const FINGERPRINT_ENTRY_FILESYSTEM: BuiltinCatalogEntry = BuiltinCatalogEntry {
    documentation: FINGERPRINT_DOCUMENTATION_FILESYSTEM,
    ..PILOT
};

const INCOMPLETE_CANONICAL_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    summary: "Incomplete canonical documentation.",
    ..BuiltinDocumentation::EMPTY
};
const INCOMPLETE_CANONICAL: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: crate::BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "incompleteCanonical",
    },
    documentation: INCOMPLETE_CANONICAL_DOCUMENTATION,
    ..PILOT
};

#[test]
fn valid_catalog_has_stable_order_independent_fingerprint() {
    assert!(validate_builtin_catalog(&[&PILOT, &SECOND]).is_empty());
    assert_eq!(
        canonical_catalog_fingerprint(&[&PILOT, &SECOND], &[]).unwrap(),
        canonical_catalog_fingerprint(&[&SECOND, &PILOT], &[]).unwrap()
    );
}

#[test]
fn typed_aliases_validate_and_change_the_catalog_fingerprint() {
    assert!(validate_builtin_catalog_with_aliases(&[&PILOT], &[&PILOT_ALIAS]).is_empty());
    assert_ne!(
        canonical_catalog_fingerprint(&[&PILOT], &[]).unwrap(),
        canonical_catalog_fingerprint(&[&PILOT], &[&PILOT_ALIAS]).unwrap(),
    );

    const DANGLING: BuiltinCatalogAlias = BuiltinCatalogAlias::with_provenance(
        "dangling",
        "missing",
        BuiltinCatalogProvenance::new(file!(), module_path!()),
    );
    let errors = validate_builtin_catalog_with_aliases(&[&PILOT], &[&DANGLING]);
    assert!(errors.iter().any(|error| {
        error.message == "builtin alias target is not a canonical catalog identity"
    }));

    const RELOCATED: BuiltinCatalogAlias = BuiltinCatalogAlias::with_provenance(
        "pilotAlias",
        "pilot",
        BuiltinCatalogProvenance::new(
            "catalog/aliases/relocated.rs",
            "catalog::aliases::relocated",
        ),
    );
    assert_eq!(
        canonical_catalog_fingerprint(&[&PILOT], &[&PILOT_ALIAS]).unwrap(),
        canonical_catalog_fingerprint(&[&PILOT], &[&RELOCATED]).unwrap(),
        "source provenance is migration evidence, not execution semantics",
    );
}

#[test]
fn fixture_audience_is_fingerprinted_and_cannot_acquire_a_public_alias() {
    assert_ne!(
        canonical_catalog_fingerprint(&[&PILOT], &[]).unwrap(),
        canonical_catalog_fingerprint(&[&FIXTURE_PILOT], &[]).unwrap(),
    );
    let errors = validate_builtin_catalog_with_aliases(&[&FIXTURE_PILOT], &[&FIXTURE_ALIAS]);
    assert!(errors
        .iter()
        .any(|error| { error.message == "public builtin alias cannot target a fixture identity" }));
}

#[test]
fn executable_fixture_is_excluded_only_from_public_catalog_projection() {
    let fixture =
        builtin_catalog_entry_by_name("OverIdx.subsref").expect("canonical executable fixture");
    assert_eq!(fixture.audience, BuiltinCatalogAudience::Fixture);
    assert_eq!(
        fixture.descriptor.completion_policy,
        BuiltinCompletionPolicy::MethodOnly
    );
    assert!(public_builtin_catalog_entry_by_name("OverIdx.subsref").is_none());
    assert!(public_builtin_catalog_entries()
        .iter()
        .all(|entry| entry.audience == BuiltinCatalogAudience::Public));
}

#[test]
fn typed_alias_validation_rejects_ambiguous_or_malformed_edges() {
    const WRONG_CASE: BuiltinCatalogAlias = BuiltinCatalogAlias::with_provenance(
        "wrongCase",
        "PILOT",
        BuiltinCatalogProvenance::new(file!(), module_path!()),
    );
    const COLLISION: BuiltinCatalogAlias = BuiltinCatalogAlias::with_provenance(
        "Pilot",
        "second",
        BuiltinCatalogProvenance::new(file!(), module_path!()),
    );
    const INVALID: BuiltinCatalogAlias = BuiltinCatalogAlias::with_provenance(
        "invalid-name",
        "pilot",
        BuiltinCatalogProvenance::new(file!(), module_path!()),
    );
    const INVALID_QUALIFIED: BuiltinCatalogAlias = BuiltinCatalogAlias::with_provenance(
        "invalid..name",
        "pilot",
        BuiltinCatalogProvenance::new(file!(), module_path!()),
    );
    let errors = validate_builtin_catalog_with_aliases(
        &[&PILOT, &SECOND],
        &[&WRONG_CASE, &COLLISION, &INVALID, &INVALID_QUALIFIED],
    );
    assert!(errors.iter().any(|error| {
        error.message == "builtin alias target must use the exact canonical spelling"
    }));
    assert!(errors
        .iter()
        .any(|error| error.message == "duplicate public builtin spelling"));
    assert!(errors
        .iter()
        .any(|error| error.message == "builtin alias identity has invalid syntax"));
    assert_eq!(
        errors
            .iter()
            .filter(|error| error.message == "builtin alias identity has invalid syntax")
            .count(),
        2,
    );
}

#[test]
fn fixture_contract_participates_in_catalog_fingerprint() {
    assert_ne!(
        canonical_catalog_fingerprint(&[&FINGERPRINT_ENTRY_NONE], &[]).unwrap(),
        canonical_catalog_fingerprint(&[&FINGERPRINT_ENTRY_FILESYSTEM], &[]).unwrap()
    );
}

#[test]
fn validation_rejects_duplicate_catalog_and_binding_identities() {
    let errors = validate_builtin_catalog(&[&PILOT, &PILOT]);
    assert!(errors
        .iter()
        .any(|error| error.message == "duplicate builtin catalog identity"));
    assert!(errors
        .iter()
        .any(|error| error.message == "duplicate builtin binding identity"));
}

#[test]
fn validation_rejects_incomplete_canonical_documentation() {
    let errors = validate_builtin_catalog(&[&INCOMPLETE_CANONICAL]);
    assert!(errors
        .iter()
        .any(|error| error.message == "canonical documentation description must not be empty"));
    assert!(errors
        .iter()
        .any(|error| error.message == "canonical documentation keywords must not be empty"));
    assert!(errors.iter().any(|error| {
        error.message == "canonical documentation requires examples or one explicit exemption"
    }));
}

#[test]
fn root_documentation_is_catalog_owned_and_executable() {
    for (name, expected_examples, expected_faqs) in [("sqrt", 7, 7), ("realsqrt", 6, 5)] {
        let entry = builtin_catalog_entry_by_name(name).expect("root catalog entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), expected_examples);
        assert_eq!(documentation.faqs.len(), expected_faqs);
        assert!(documentation
            .sections
            .iter()
            .any(|section| section.heading == "GPU execution"));
        assert!(!documentation.evidence.implementation.is_empty());
        assert!(!documentation.evidence.verification.is_empty());
        assert_eq!(
            documentation
                .examples
                .iter()
                .filter(|example| example.compatibility == BuiltinExampleCompatibility::Matlab)
                .count(),
            1,
            "{name} must retain its portable single-precision example"
        );
        assert!(documentation.examples.iter().all(|example| {
            matches!(
                example.compatibility,
                BuiltinExampleCompatibility::RunMat | BuiltinExampleCompatibility::Matlab
            ) && !example.id.is_empty()
        }));
    }
}

#[test]
fn numeric_limit_documentation_is_catalog_owned_and_executable() {
    for name in ["intmin", "intmax", "realmin", "realmax", "flintmax"] {
        let entry = builtin_catalog_entry_by_name(name).expect("numeric-limit catalog entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), 3, "{name}");
        assert_eq!(documentation.faqs.len(), 2, "{name}");
        assert!(
            documentation
                .sections
                .iter()
                .any(|section| section.heading == "GPU execution"),
            "{name}"
        );
        assert!(!documentation.evidence.implementation.is_empty(), "{name}");
        assert!(!documentation.evidence.verification.is_empty(), "{name}");
        assert!(documentation.examples.iter().all(|example| {
            example.compatibility == BuiltinExampleCompatibility::Matlab
                && example.harness == BuiltinExampleHarness::Portable
                && !example.id.is_empty()
        }));
    }
}

#[test]
fn exponential_documentation_is_catalog_owned_and_executable() {
    for (name, example_count, faq_count) in [("exp", 6, 6), ("expm1", 5, 7)] {
        let entry = builtin_catalog_entry_by_name(name).expect("exponential catalog entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), example_count, "{name}");
        assert_eq!(documentation.faqs.len(), faq_count, "{name}");
        assert!(
            documentation
                .sections
                .iter()
                .any(|section| section.heading == "GPU execution"),
            "{name}"
        );
        assert!(!documentation.evidence.implementation.is_empty(), "{name}");
        assert!(!documentation.evidence.verification.is_empty(), "{name}");
        assert!(documentation.examples.iter().all(|example| {
            !example.id.is_empty()
                && matches!(
                    example.verification,
                    BuiltinExampleVerification::Assertions { .. }
                )
        }));
    }
}

#[test]
fn logarithm_documentation_is_catalog_owned_and_executable() {
    for (name, example_count, faq_count) in [
        ("log", 7, 6),
        ("log10", 6, 6),
        ("log1p", 6, 11),
        ("log2", 8, 6),
    ] {
        let entry = builtin_catalog_entry_by_name(name).expect("logarithm catalog entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), example_count, "{name}");
        assert_eq!(documentation.faqs.len(), faq_count, "{name}");
        assert!(
            documentation
                .sections
                .iter()
                .any(|section| section.heading == "GPU execution"),
            "{name}"
        );
        assert!(!documentation.evidence.implementation.is_empty(), "{name}");
        assert!(!documentation.evidence.verification.is_empty(), "{name}");
        assert!(documentation.examples.iter().all(|example| {
            !example.id.is_empty()
                && matches!(
                    example.verification,
                    BuiltinExampleVerification::Assertions { .. }
                )
        }));
    }
}

#[test]
fn complex_component_documentation_is_catalog_owned_and_executable() {
    for (name, example_count) in [("conj", 6), ("real", 6), ("imag", 5)] {
        let entry = builtin_catalog_entry_by_name(name).expect("component catalog entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), example_count, "{name}");
        assert_eq!(documentation.faqs.len(), 7, "{name}");
        assert!(
            documentation
                .sections
                .iter()
                .any(|section| section.heading == "GPU execution"),
            "{name}"
        );
        assert!(!documentation.evidence.implementation.is_empty(), "{name}");
        assert!(!documentation.evidence.verification.is_empty(), "{name}");
        assert!(documentation
            .examples
            .iter()
            .all(|example| !example.id.is_empty()
                && matches!(
                    example.verification,
                    BuiltinExampleVerification::Assertions { .. }
                )));
    }
}

#[test]
fn integer_conversion_documentation_is_catalog_owned_and_executable() {
    for name in [
        "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
    ] {
        let entry = builtin_catalog_entry_by_name(name).expect("integer conversion entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), 3, "{name}");
        assert_eq!(documentation.faqs.len(), 6, "{name}");
        assert!(
            documentation
                .sections
                .iter()
                .any(|section| section.heading == "GPU execution"),
            "{name}"
        );
        assert!(!documentation.evidence.implementation.is_empty(), "{name}");
        assert!(!documentation.evidence.verification.is_empty(), "{name}");
        assert!(documentation.examples.iter().all(|example| {
            !example.id.is_empty()
                && matches!(
                    example.verification,
                    BuiltinExampleVerification::Assertions { .. }
                )
        }));
    }
}

#[test]
fn migrated_registry_is_valid_and_case_insensitive() {
    let errors = validate_complete_builtin_catalog();
    assert!(errors.is_empty(), "catalog errors: {errors:#?}");
    assert_eq!(
        builtin_catalog_entry_by_name("FULL")
            .expect("full catalog entry")
            .contract
            .inference_rule,
        BuiltinInferenceRule::Array(ArrayInferenceRule::Creation(
            ArrayCreationInferenceRule::Full
        ))
    );
}

#[test]
fn catalog_entries_keep_domain_modules_out_of_the_root() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/catalog/entries");
    let mut root_files = std::fs::read_dir(&root)
        .expect("catalog entries directory")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        // Hidden files such as Finder's .DS_Store are not catalog sources.
        .filter(|path| {
            path.is_file()
                && !path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with('.'))
        })
        .collect::<Vec<_>>();
    root_files.sort();
    assert_eq!(
        root_files,
        vec![
            root.join("aggregation.rs"),
            root.join("exports.rs"),
            root.join("mod.rs")
        ],
        "builtin contract files belong in mirrored domain directories"
    );
    let exports = std::fs::read_to_string(root.join("exports.rs"))
        .expect("generated catalog export companion");
    assert!(exports.starts_with("// @generated by RunMat builtin module composition. Do not edit."));
    for line in exports
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with("//"))
    {
        let module = line
            .strip_prefix("pub use super::")
            .and_then(|line| line.strip_suffix("::*;"))
            .expect("root export companion contains only family re-exports");
        assert!(
            !module.is_empty()
                && module
                    .chars()
                    .all(|character| character.is_ascii_alphanumeric() || character == '_')
        );
    }
}

#[path = "tests/topology.rs"]
mod topology;

#[path = "tests/object_classes.rs"]
mod object_classes;

#[test]
fn catalog_entry_families_own_registration_without_domain_builtin_lists() {
    use topology::declares_catalog_entry;

    fn visit(directory: &std::path::Path) {
        for entry in std::fs::read_dir(directory)
            .unwrap_or_else(|error| panic!("read {}: {error}", directory.display()))
        {
            let path = entry.expect("catalog entry").path();
            if path.is_dir() {
                visit(&path);
                continue;
            }
            if path.extension().and_then(|extension| extension.to_str()) != Some("rs") {
                continue;
            }
            let source = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
            if path.file_name().and_then(|name| name.to_str()) == Some("mod.rs") {
                let defines_family_entries = declares_catalog_entry(&source);
                let composes_local_contracts =
                    std::fs::read_dir(path.parent().expect("catalog module directory"))
                        .expect("catalog module directory")
                        .filter_map(Result::ok)
                        .map(|entry| entry.path())
                        .filter(|candidate| candidate != &path)
                        .any(|candidate| {
                            let source_path = if candidate.is_dir() {
                                candidate.join("mod.rs")
                            } else {
                                candidate
                            };
                            std::fs::read_to_string(source_path)
                                .is_ok_and(|child| declares_catalog_entry(&child))
                        });
                if !defines_family_entries && !composes_local_contracts {
                    assert!(
                        !source.lines().any(|line| {
                            line.trim_start().starts_with('&') && line.contains("_CATALOG_ENTRY")
                        }),
                        "domain modules compose family slices, not per-builtin lists: {}",
                        path.display()
                    );
                }
            } else if declares_catalog_entry(&source) && !source.contains("const ENTRIES") {
                let directory = path.parent().expect("family directory");
                let local_extension = source.contains(
                    "pub(super) fn extend_entries(values: &mut Vec<&'static BuiltinCatalogEntry>)",
                );
                if local_extension {
                    let (family_module_path, family_module) = topology::module_source(directory)
                        .unwrap_or_else(|error| {
                            panic!("read owner of {}: {error}", path.display())
                        });
                    let module = path
                        .file_stem()
                        .and_then(|name| name.to_str())
                        .expect("module");
                    assert!(
                        family_module.contains(&format!("{module}::extend_entries(values);")),
                        "{} does not compose the typed local entry extension from {}",
                        family_module_path.display(),
                        path.display()
                    );
                    for declaration in source.lines().filter_map(|line| {
                        line.strip_prefix("pub const ")
                            .and_then(|rest| rest.split_once("_CATALOG_ENTRY:"))
                            .map(|(prefix, _)| format!("values.push(&{prefix}_CATALOG_ENTRY);"))
                    }) {
                        assert!(
                            source.contains(&declaration),
                            "{} does not register its local entry with {declaration}",
                            path.display()
                        );
                    }
                    continue;
                }
                // Nested identity packages can re-export through a bounded
                // composition child; the nearest ancestor family owns the
                // one registration slice, not another copy in each child.
                let (family_module_path, family_module) = directory
                    .ancestors()
                    .take_while(|directory| {
                        directory.starts_with(
                            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                                .join("src/catalog/entries"),
                        )
                    })
                    .filter_map(|directory| {
                        let (candidate, source) = match topology::module_source(directory) {
                            Ok(module) => module,
                            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                                return None
                            }
                            Err(error) => {
                                panic!("read module for {}: {error}", directory.display())
                            }
                        };
                        if source.contains("const ENTRIES") {
                            return Some((candidate, source));
                        }
                        // Generated composition can delegate its ordered
                        // registration to a dedicated declaration child.
                        if source.contains("declarations::ENTRIES") {
                            let declarations = directory.join("declarations.rs");
                            let source = std::fs::read_to_string(&declarations).ok()?;
                            if source.contains("const ENTRIES") {
                                return Some((declarations, source));
                            }
                        }
                        None
                    })
                    .next()
                    .unwrap_or_else(|| {
                        panic!(
                            "catalog family must own one entry slice for {}",
                            path.display()
                        )
                    });
                let registered = topology::registered_entry_names(&family_module);
                for name in topology::catalog_entry_names(&source) {
                    let declaration = format!("&{name}");
                    assert!(
                        registered.contains(&name),
                        "{} does not register {declaration} from {}",
                        family_module_path.display(),
                        path.display()
                    );
                }
                for alias in source.lines().filter_map(|line| {
                    line.trim()
                        .split_once(" as ")
                        .map(|(_, alias)| alias.trim_end_matches(','))
                        .filter(|alias| alias.ends_with("_CATALOG_ENTRY"))
                }) {
                    assert!(
                        family_module.contains(&format!("&{alias}")),
                        "{} does not register aliased entry {alias} from {}",
                        family_module_path.display(),
                        path.display()
                    );
                }
            }
        }
    }

    visit(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/catalog/entries"));
}

#[test]
fn catalog_entry_modules_remain_focused() {
    const MAX_LINES: usize = 500;
    const MAX_LINE_BYTES: usize = 1_000;
    const MAX_MODULE_BYTES: usize = 24_000;

    fn visit(directory: &std::path::Path) {
        for entry in std::fs::read_dir(directory)
            .unwrap_or_else(|error| panic!("read {}: {error}", directory.display()))
        {
            let path = entry.expect("catalog entry").path();
            if path.is_dir() {
                visit(&path);
                continue;
            }
            if path.extension().and_then(|extension| extension.to_str()) != Some("rs") {
                continue;
            }

            let source = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
            let line_count = source.lines().count();
            assert!(
                line_count <= MAX_LINES,
                "catalog contract module has {line_count} lines; split it by builtin domain before it exceeds {MAX_LINES}: {}",
                path.display()
            );
            assert!(
                source.len() <= MAX_MODULE_BYTES,
                "catalog contract module has {} bytes; split it by a meaningful local concern before it exceeds {MAX_MODULE_BYTES}: {}",
                source.len(),
                path.display()
            );
            let longest_line = source.lines().map(str::len).max().unwrap_or_default();
            assert!(
                longest_line <= MAX_LINE_BYTES,
                "catalog contract module has a {longest_line}-byte line; keep declarations reviewable instead of compressing them to evade the module-size guard: {}",
                path.display()
            );
        }
    }

    visit(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/catalog/entries"));
}

#[test]
fn distributed_execution_policy_is_declared_by_the_canonical_catalog() {
    assert_eq!(
        builtin_catalog_entry_by_name("abs")
            .expect("abs catalog entry")
            .placement
            .distributed,
        BuiltinDistributedPolicy::MapUnary
    );
    assert_eq!(
        builtin_catalog_entry_by_name("gather")
            .expect("gather catalog entry")
            .placement
            .distributed,
        BuiltinDistributedPolicy::MaterializeArguments
    );
    assert_eq!(
        builtin_catalog_entry_by_name("full")
            .expect("full catalog entry")
            .placement
            .distributed,
        BuiltinDistributedPolicy::Unsupported
    );
}

#[test]
fn gpu_array_catalog_owns_its_accelerator_contract() {
    let entry = builtin_catalog_entry_by_name("gpuArray").expect("gpuArray catalog entry");

    assert_eq!(
        entry.contract.capability_set().0,
        [CapabilityRequirement::Accelerator].into_iter().collect()
    );
    assert_eq!(
        entry.placement.accelerator,
        BuiltinAcceleratorPolicy::Required
    );
    assert_eq!(
        entry.placement.residency,
        BuiltinResidencyPolicy::ProduceResident
    );
    assert_eq!(entry.descriptor.signatures.len(), 5);
    assert_eq!(entry.descriptor.errors.len(), 15);
}

#[test]
fn acceleration_documentation_is_catalog_owned_and_executable() {
    for (name, example_count, faq_count) in [("gpuArray", 7, 7), ("gather", 7, 7)] {
        let entry = builtin_catalog_entry_by_name(name).expect("acceleration catalog entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), example_count, "{name}");
        assert_eq!(documentation.faqs.len(), faq_count, "{name}");
        assert!(
            documentation
                .sections
                .iter()
                .any(|section| section.heading == "GPU execution"),
            "{name}"
        );
        assert!(!documentation.evidence.implementation.is_empty(), "{name}");
        assert!(!documentation.evidence.verification.is_empty(), "{name}");
        assert!(documentation.examples.iter().all(|example| {
            !example.id.is_empty()
                && matches!(
                    example.verification,
                    BuiltinExampleVerification::Assertions { .. }
                )
        }));
    }
}

#[test]
fn array_creation_documentation_is_catalog_owned_and_executable() {
    for (name, example_count, faq_count) in [("full", 5, 6), ("zeros", 8, 10)] {
        let entry = builtin_catalog_entry_by_name(name).expect("array creation catalog entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), example_count, "{name}");
        assert_eq!(documentation.faqs.len(), faq_count, "{name}");
        assert!(
            documentation
                .sections
                .iter()
                .any(|section| section.heading == "GPU execution"),
            "{name}"
        );
        assert!(!documentation.evidence.implementation.is_empty(), "{name}");
        assert!(!documentation.evidence.verification.is_empty(), "{name}");
        assert!(documentation.examples.iter().all(|example| {
            !example.id.is_empty()
                && matches!(
                    example.verification,
                    BuiltinExampleVerification::Assertions { .. }
                )
        }));
    }
}

#[test]
fn aggregate_and_dynamic_dispatch_documentation_is_catalog_owned_and_executable() {
    for (name, example_count, faq_count) in [("struct", 6, 6), ("feval", 6, 6)] {
        let entry = builtin_catalog_entry_by_name(name).expect("catalog entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), example_count, "{name}");
        assert_eq!(documentation.faqs.len(), faq_count, "{name}");
        assert!(
            documentation
                .sections
                .iter()
                .any(|section| section.heading == "GPU execution"),
            "{name}"
        );
        assert!(!documentation.evidence.implementation.is_empty(), "{name}");
        assert!(!documentation.evidence.verification.is_empty(), "{name}");
        assert!(documentation.examples.iter().all(|example| {
            !example.id.is_empty()
                && matches!(
                    example.verification,
                    BuiltinExampleVerification::Assertions { .. }
                )
        }));
    }
}

#[test]
fn parallel_pool_and_future_documentation_is_catalog_owned_and_executable() {
    for (name, example_count, faq_count) in [
        ("parpool", 2, 4),
        ("gcp", 2, 4),
        ("parfeval", 2, 4),
        ("parfevalOnAll", 1, 4),
        ("fetchOutputs", 2, 4),
        ("fetchNext", 1, 4),
    ] {
        let entry = builtin_catalog_entry_by_name(name).expect("parallel catalog entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), example_count, "{name}");
        assert_eq!(documentation.faqs.len(), faq_count, "{name}");
        assert!(
            documentation
                .sections
                .iter()
                .any(|section| section.heading == "Execution placement"),
            "{name}"
        );
        assert!(!documentation.evidence.implementation.is_empty(), "{name}");
        assert!(!documentation.evidence.verification.is_empty(), "{name}");
        assert!(documentation.examples.iter().all(|example| {
            !example.id.is_empty()
                && example.harness == BuiltinExampleHarness::Native
                && matches!(
                    example.verification,
                    BuiltinExampleVerification::Assertions { .. }
                )
        }));
    }
}

#[test]
fn parallel_context_documentation_is_catalog_owned_and_executable() {
    for (name, example_count) in [
        ("spmdIndex", 2),
        ("spmdSize", 2),
        ("labindex", 1),
        ("numlabs", 1),
        ("getCurrentTask", 2),
        ("getCurrentWorker", 2),
        ("getCurrentJob", 1),
    ] {
        let entry = builtin_catalog_entry_by_name(name).expect("parallel context catalog entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), example_count, "{name}");
        assert_eq!(documentation.faqs.len(), 4, "{name}");
        assert!(
            documentation
                .sections
                .iter()
                .any(|section| section.heading == "Execution placement"),
            "{name}"
        );
        assert!(!documentation.evidence.implementation.is_empty(), "{name}");
        assert!(!documentation.evidence.verification.is_empty(), "{name}");
        assert!(documentation.examples.iter().all(|example| {
            !example.id.is_empty()
                && example.harness == BuiltinExampleHarness::Native
                && matches!(
                    example.verification,
                    BuiltinExampleVerification::Assertions { .. }
                )
        }));
    }
}

#[test]
fn codistributor_documentation_is_catalog_owned_and_executable() {
    for name in [
        "codistributor",
        "codistributor1d",
        "codistributor2dbc",
        "isComplete",
        "iscodistributed",
    ] {
        let entry = builtin_catalog_entry_by_name(name).expect("codistributor catalog entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), 2, "{name}");
        assert_eq!(documentation.faqs.len(), 4, "{name}");
        assert!(
            documentation
                .sections
                .iter()
                .any(|section| section.heading == "Execution placement"),
            "{name}"
        );
        assert!(!documentation.evidence.implementation.is_empty(), "{name}");
        assert!(!documentation.evidence.verification.is_empty(), "{name}");
        assert!(documentation.examples.iter().all(|example| {
            !example.id.is_empty()
                && example.harness == BuiltinExampleHarness::Native
                && matches!(
                    example.verification,
                    BuiltinExampleVerification::Assertions { .. }
                )
        }));
    }
}

#[test]
fn distributed_array_documentation_is_catalog_owned_and_executable() {
    for (name, example_count) in [
        ("distributed", 2),
        ("codistributed", 2),
        ("codistributed.build", 1),
        ("redistribute", 2),
        ("getCodistributor", 1),
        ("globalIndices", 2),
        ("getLocalPart", 2),
    ] {
        let entry = builtin_catalog_entry_by_name(name).expect("distributed array catalog entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), example_count, "{name}");
        assert_eq!(documentation.faqs.len(), 5, "{name}");
        assert!(
            documentation
                .sections
                .iter()
                .any(|section| section.heading == "Execution placement"),
            "{name}"
        );
        assert!(!documentation.evidence.implementation.is_empty(), "{name}");
        assert!(!documentation.evidence.verification.is_empty(), "{name}");
        assert!(documentation.examples.iter().all(|example| {
            !example.id.is_empty()
                && example.harness == BuiltinExampleHarness::Native
                && matches!(
                    example.verification,
                    BuiltinExampleVerification::Assertions { .. }
                )
        }));
    }
}

fn input_probe_limit(forms: &[BuiltinSignatureDescriptor]) -> usize {
    forms
        .iter()
        .map(|form| {
            // A bounded option tail occupies a single declaration slot.
            // Include its last complete pair, a dangling key and an extra pair.
            let width = match form.inputs.last().map(|p| p.ty) {
                Some(BuiltinParamType::BoundedNameValuePairs(limit)) => {
                    form.inputs.len() - 1 + 2 * usize::from(limit)
                }
                _ => form.inputs.len(),
            };
            width + 2
        })
        .max()
        .unwrap_or(0)
}

#[test]
fn positional_forms_check_input_and_output_counts_with_unknown_values() {
    use runmat_types::{
        CallRequest, DynamicReason, InferenceSeverity, LiteralContext, OutputSelection,
        RequestedOutputCount, ValueFact,
    };
    // Short variadic declarations can hide finite runtime limits. Exercise
    // longer tails as well as the boundaries of every declared signature.
    for entry in crate::builtin_catalog_entries() {
        let forms = entry.descriptor.signatures;
        let inputs = input_probe_limit(forms).max(20);
        let outputs = forms
            .iter()
            .map(|f| f.outputs.len() + 1)
            .max()
            .unwrap_or(0)
            .max(10);
        for n in 0..=inputs {
            let mut request = CallRequest {
                arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue); n],
                literals: LiteralContext::default(),
                outputs: OutputSelection::default(),
            };
            for m in 0..=outputs {
                request.outputs = OutputSelection::new(RequestedOutputCount::Exactly(m));
                let result = infer_catalog_call(entry, &request);
                let accepted = !result
                    .diagnostics
                    .iter()
                    .any(|d| matches!(d.severity, InferenceSeverity::Error));
                assert_eq!(
                    accepted,
                    entry.descriptor.accepts_counts(n, m),
                    "{}({n}) -> {m}",
                    entry.identity.name
                );
                if accepted {
                    assert_eq!(result.outputs.len(), m, "{}({n})", entry.identity.name);
                }
            }
        }
    }

    for name in [
        "datenum",
        "calendarDuration",
        "fixed.interp1",
        "fixed.interp2",
        "fixed.interp3",
        "fixed.interpn",
        "heatmap",
        "mle",
        "readall",
        "randperm",
        "matlab.unittest.constraints.Eventually",
        "matlab.unittest.diagnostics.FigureDiagnostic",
        "matlab.unittest.fixtures.PathFixture",
        "matlab.unittest.plugins.DiagnosticsRecordingPlugin",
        "matlab.unittest.plugins.XMLPlugin.producingJUnitFormat",
        "matlab.unittest.TestCase.onFailure",
        "pyenv",
        "pyargs",
        "pyrun",
        "pyrunfile",
        "polyfit",
        "polyval",
        "polyder",
        "spdiags",
        "pdist2",
        "find",
        "checkcode",
        "getfield",
        "ndgrid",
        "join",
        "imresize",
        "dlnetwork",
        "pivot",
        "optimproblem",
        "eqnproblem",
        "integerConstraint",
        "accept",
        "bayesopt",
        "linsolve",
        "geometry.union",
        "geometry.intersect",
        "geometry.subtract",
        "geometry.instance",
        "geometry.load",
        "meshing.generate",
        "xlsread",
        "setfield",
        "eraseBetween",
        "extractBetween",
        "erasePunctuation",
        "formattedDisplayText",
        "readstruct",
        "writestruct",
        "jsonencode",
        "timetable2table",
        "pagefun",
        "squeezenet",
        "sym",
        "strjust",
        "lime",
        "fit",
        "setSecret",
        "setSecretMetadata",
        "removeSecretMetadata",
        "renameSecret",
        "removeSecret",
        "importSecrets",
        "deal",
        "gather",
        "ctc",
        "mse",
        "l1loss",
        "l2loss",
        "huber",
        "grouptransform",
        "dist",
        "fmincon",
        "uigetfile",
        "importKerasNetwork",
        "importKerasLayers",
        "importCaffeNetwork",
        "importONNXNetwork",
        "importONNXLayers",
        "trainingOptions",
        "exportONNXNetwork",
        "padsequences",
        "fread",
        "parquetread",
        "parquetwrite",
        "spreadsheetImportOptions",
        "setvaropts",
        "which",
        "addGroup",
        "addSetting",
        "memmapfile",
        "varfun",
        "rowfun",
        "matlab.unittest.TestRunner.withDefaultPlugins",
        "matlab.unittest.TestRunner.withTextOutput",
        "mean",
        "median",
        "std",
        "var",
        "gauspuls",
        "fea.model",
        "fea.material",
        "bert",
        "findPlaceholderLayers",
        "export",
        "ss",
        "tf",
        "qr",
        "pade",
        "size",
        "importTensorFlowNetwork",
        "wblinv",
        "dropoutLayer",
        "inputLayer",
    ] {
        let entry = builtin_catalog_entry_by_name(name).unwrap();
        for inputs in 0usize..=11 {
            for outputs in 0..=8 {
                let expected = match name {
                    "fea.model" => inputs >= 4 && inputs.is_multiple_of(2) && outputs <= 1,
                    "fea.material" => inputs >= 3 && !inputs.is_multiple_of(2) && outputs <= 1,
                    "bert" => inputs.is_multiple_of(2) && outputs <= 2,
                    "findPlaceholderLayers" => inputs == 1 && outputs <= 2,
                    "export" => inputs >= 1 && outputs == 0,
                    "ss" => {
                        (inputs == 5 || (inputs >= 4 && inputs.is_multiple_of(2))) && outputs <= 1
                    }
                    "tf" => inputs >= 1 && outputs <= 1,
                    "qr" => match inputs {
                        1..=3 => outputs <= 3,
                        4 => (2..=3).contains(&outputs),
                        _ => false,
                    },
                    "pade" => inputs == 2 && outputs == 2,
                    "size" => inputs > 0 && (inputs <= 2 || outputs <= 1 || outputs == inputs - 1),
                    "importTensorFlowNetwork" => {
                        inputs >= 3 && !inputs.is_multiple_of(2) && outputs <= 1
                    }
                    "wblinv" => matches!(inputs, 1 | 3) && outputs <= 1,
                    "dropoutLayer" => inputs <= 3 && outputs <= 1,
                    "inputLayer" => (1..=4).contains(&inputs) && outputs <= 1,
                    "datenum" => inputs <= 6 && outputs <= 1,
                    "calendarDuration" => matches!(inputs, 0 | 1 | 3..=6) && outputs <= 1,
                    "fixed.interp1" => (2..=5).contains(&inputs) && outputs <= 1,
                    "fixed.interp2" => (3..=7).contains(&inputs) && outputs <= 1,
                    "fixed.interp3" => (4..=9).contains(&inputs) && outputs <= 1,
                    "fixed.interpn" => inputs > 0 && outputs <= 1,
                    "heatmap" | "readall" => inputs % 2 == 1 && outputs <= 1,
                    "mle" => inputs % 2 == 1 && outputs <= 2,
                    "randperm" => (1..=4).contains(&inputs) && outputs <= 1,
                    "matlab.unittest.constraints.Eventually"
                    | "matlab.unittest.plugins.XMLPlugin.producingJUnitFormat" => {
                        matches!(inputs, 1 | 3) && outputs <= 1
                    }
                    "matlab.unittest.diagnostics.FigureDiagnostic"
                    | "matlab.unittest.fixtures.PathFixture" => {
                        matches!(inputs, 1 | 3 | 5) && outputs <= 1
                    }
                    "matlab.unittest.plugins.DiagnosticsRecordingPlugin" => {
                        matches!(inputs, 0 | 2 | 4 | 6) && outputs <= 1
                    }
                    "matlab.unittest.TestCase.onFailure" => matches!(inputs, 2 | 4) && outputs == 0,
                    "pyargs" | "pyenv" => inputs.is_multiple_of(2) && outputs <= 1,
                    "pyrun" | "pyrunfile" => {
                        inputs > 0 && inputs.is_multiple_of(2) == (outputs > 0)
                    }
                    "polyfit" => (3..=4).contains(&inputs) && outputs <= 3,
                    "polyval" => {
                        (2..=4).contains(&inputs) && outputs <= if inputs == 2 { 1 } else { 2 }
                    }
                    "polyder" => (1..=2).contains(&inputs) && outputs <= inputs,
                    "spdiags" => {
                        (1..=4).contains(&inputs) && outputs <= if inputs == 1 { 2 } else { 1 }
                    }
                    "pdist2" => inputs >= 2 && outputs <= if inputs < 4 { 1 } else { 2 },
                    "find" => (1..=3).contains(&inputs) && outputs <= 3,
                    "checkcode" => inputs >= 1 && outputs <= 2,
                    "getfield" => inputs >= 2 && outputs <= 1,
                    "ndgrid" => inputs == 1 || (inputs >= 2 && outputs <= inputs),
                    "geometry.union" | "geometry.intersect" | "geometry.subtract"
                    | "geometry.instance" => inputs >= 2 && outputs <= 1,
                    "geometry.load" | "meshing.generate" => {
                        !inputs.is_multiple_of(2) && outputs <= 1
                    }
                    "join" => {
                        (matches!(inputs, 1..=3) && outputs <= 1)
                            || (inputs >= 2 && inputs.is_multiple_of(2) && outputs <= 2)
                    }
                    "pivot" => inputs >= 4 && inputs.is_multiple_of(2) && outputs <= 1,
                    "optimproblem" | "eqnproblem" | "integerConstraint" => {
                        inputs.is_multiple_of(2) && outputs <= 1
                    }
                    "accept" => !inputs.is_multiple_of(2) && outputs <= 1,
                    "bayesopt" => inputs >= 2 && inputs.is_multiple_of(2) && outputs <= 1,
                    "dlnetwork" => outputs <= 1,
                    "imresize" => inputs >= 2 && outputs <= 1,
                    "linsolve" => matches!(inputs, 2 | 3) && outputs <= 2,
                    "xlsread" => (1..=4).contains(&inputs) && outputs <= 3,
                    "setfield" => inputs >= 3 && outputs <= 1,
                    "eraseBetween" | "extractBetween" => {
                        inputs >= 3 && !inputs.is_multiple_of(2) && outputs <= 1
                    }
                    "formattedDisplayText" | "readstruct" => {
                        !inputs.is_multiple_of(2) && outputs <= 1
                    }
                    "writestruct" => inputs >= 2 && inputs.is_multiple_of(2) && outputs == 0,
                    "jsonencode" => (inputs == 2 || !inputs.is_multiple_of(2)) && outputs <= 1,
                    "erasePunctuation" | "timetable2table" => {
                        matches!(inputs, 1 | 3) && outputs <= 1
                    }
                    "pagefun" => inputs == 3 && outputs <= 1,
                    "squeezenet" => matches!(inputs, 0 | 2) && outputs <= 1,
                    "sym" => inputs == 1 && outputs <= 1,
                    "strjust" => matches!(inputs, 1 | 2) && outputs <= 1,
                    "lime" => inputs >= 1 && outputs <= 1,
                    "fit" => inputs >= 2 && outputs <= 1,
                    "setSecret" | "removeSecretMetadata" | "importSecrets" => {
                        !inputs.is_multiple_of(2) && outputs == 0
                    }
                    "setSecretMetadata" => inputs >= 2 && inputs.is_multiple_of(2) && outputs == 0,
                    "renameSecret" => inputs == 2 && outputs == 0,
                    "removeSecret" => inputs == 1 && outputs == 0,
                    "parquetread" | "memmapfile" => !inputs.is_multiple_of(2) && outputs <= 1,
                    "parquetwrite" => inputs >= 2 && inputs.is_multiple_of(2) && outputs == 0,
                    "which" => inputs >= 1 && outputs <= 1,
                    "setvaropts" => inputs >= 3 && outputs <= 1,
                    "addGroup" | "addSetting" | "varfun" | "rowfun" => {
                        inputs >= 2 && inputs.is_multiple_of(2) && outputs <= 1
                    }
                    "spreadsheetImportOptions"
                    | "matlab.unittest.TestRunner.withDefaultPlugins"
                    | "matlab.unittest.TestRunner.withTextOutput" => {
                        inputs.is_multiple_of(2) && outputs <= 1
                    }
                    "mean" => (1..=6).contains(&inputs) && outputs <= 1,
                    "median" => (1..=5).contains(&inputs) && outputs <= 1,
                    "std" | "var" => (1..=4).contains(&inputs) && outputs <= 2,
                    "importKerasNetwork" | "importKerasLayers" | "importONNXNetwork"
                    | "importONNXLayers" | "trainingOptions" => {
                        !inputs.is_multiple_of(2) && outputs <= 1
                    }
                    "importCaffeNetwork" => inputs >= 2 && inputs.is_multiple_of(2) && outputs <= 1,
                    "exportONNXNetwork" => inputs >= 2 && inputs.is_multiple_of(2) && outputs == 0,
                    "padsequences" => inputs >= 2 && inputs.is_multiple_of(2) && outputs <= 2,
                    "fread" => (1..=7).contains(&inputs) && outputs <= 2,
                    "uigetfile" => outputs <= 3,
                    "gauspuls" => match inputs {
                        1..=4 => outputs <= 3,
                        5 => outputs <= 1,
                        _ => false,
                    },
                    "fmincon" => matches!(inputs, 1 | 2 | 4 | 6 | 8 | 9 | 10) && outputs <= 7,
                    "ctc" => inputs >= 4 && inputs.is_multiple_of(2) && outputs <= 1,
                    "mse" => inputs >= 2 && inputs.is_multiple_of(2) && outputs <= 1,
                    "l1loss" | "l2loss" | "huber" => inputs >= 2 && outputs <= 1,
                    "grouptransform" => inputs >= 3 && outputs <= 2,
                    "dist" => matches!(inputs, 1 | 2 | 4 | 5) && outputs <= 1,
                    "deal" => inputs == 1 || inputs == outputs,
                    _ => inputs > 0 && (outputs == 0 || inputs == outputs),
                };
                let request = CallRequest {
                    arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue); inputs],
                    literals: LiteralContext::default(),
                    outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
                };
                let result = infer_catalog_call(entry, &request);
                assert_eq!(
                    entry.descriptor.accepts_counts(inputs, outputs),
                    expected,
                    "{name}({inputs}) -> {outputs}"
                );
                assert_eq!(
                    !result
                        .diagnostics
                        .iter()
                        .any(|d| d.severity == InferenceSeverity::Error),
                    expected,
                    "{name}({inputs}) -> {outputs}"
                );
            }
        }
    }
    for (name, min, max, outputs) in [
        ("fopen", 0, 4, 4),
        ("fclose", 0, 1, 2),
        ("mtree", 1, 2, 1),
        ("mtree.subsref", 2, 2, 1),
        ("corpusLanguage", 1, 1, 1),
        ("storedInteger", 1, 1, 1),
        ("slice", 4, 9, 1),
        ("OverIdx.subsref", 2, 2, 1),
        ("OverIdx.subsasgn", 3, 3, 1),
        ("optim.problemdef.OptimizationProblem.subsref", 2, 2, 1),
        ("optim.problemdef.OptimizationProblem.subsasgn", 3, 3, 1),
        ("optim.problemdef.EquationProblem.subsref", 2, 2, 1),
        ("optim.problemdef.EquationProblem.subsasgn", 3, 3, 1),
        ("QuadprogWarmStart.subsref", 2, 2, 1),
        ("QuadprogWarmStart.subsasgn", 3, 3, 1),
        ("LsqlinWarmStart.subsref", 2, 2, 1),
        ("LsqlinWarmStart.subsasgn", 3, 3, 1),
        ("codeIssues.fix", 2, 3, 2),
        ("saveobj", 1, 1, 1),
        ("loadobj", 1, 1, 1),
        ("MemoizedFunction.subsref", 2, 2, 3),
        ("matlab.buildtool.Plan.subsref", 2, 2, 1),
        ("matlab.buildtool.Plan.subsasgn", 3, 3, 1),
        ("matlab.buildtool.Plan.load", 0, 1, 1),
        ("matlab.buildtool.Plan.files", 2, 2, 1),
        ("matlab.buildtool.Plan.plot", 1, 3, 0),
        ("matlab.buildtool.io.FileCollection.replace", 3, 3, 1),
        ("getGroupRatio", 1, 1, 4),
        ("setAssetMoments", 2, 4, 1),
        ("estimatePortMoments", 2, 2, 2),
        ("estimateFrontier", 1, 2, 3),
        ("setCosts", 2, 5, 1),
        ("mad", 1, 4, 1),
        ("skewness", 1, 4, 1),
        ("kurtosis", 1, 4, 1),
        ("geomean", 1, 3, 1),
        ("harmmean", 1, 3, 1),
        ("rms", 1, 3, 1),
        ("rmse", 2, 6, 1),
        ("view", 0, 3, 2),
        ("peaks", 0, 2, 3),
        ("range", 1, 3, 1),
        ("nonzeros", 1, 1, 1),
        ("spones", 1, 1, 1),
        ("speye", 0, 3, 1),
        ("sprand", 1, 5, 1),
        ("sprandn", 1, 5, 1),
        ("distributed", 1, 1, 1),
        ("codistributed", 1, 3, 1),
        ("codistributed.build", 1, 3, 1),
        ("codistributor1d", 0, 3, 1),
        ("codistributor2dbc", 0, 4, 1),
        ("getLocalPart", 1, 1, 1),
        ("getCodistributor", 1, 1, 1),
        ("globalIndices", 2, 3, 2),
        ("redistribute", 2, 2, 1),
        ("datastore.readimage", 2, 2, 2),
        ("datastore.partition", 3, 3, 1),
        ("datastore.reset", 1, 1, 0),
        ("matlab.unittest.TestCase.verifyFail", 1, 2, 0),
        ("labReceive", 0, 2, 3),
        ("spmdReceive", 0, 2, 3),
        ("labSend", 2, 3, 0),
        ("spmdSend", 2, 3, 0),
        ("labSendReceive", 3, 4, 1),
        ("createTask", 4, 4, 1),
        ("submit", 1, 1, 0),
        ("awgn", 2, 5, 2),
        ("hasdata", 1, 1, 1),
        ("partition", 3, 3, 1),
        ("reset", 1, 1, 0),
        ("shuffle", 1, 1, 0),
        ("next", 1, 1, 3),
        ("tf2ss", 2, 2, 4),
        ("tf2zp", 2, 2, 3),
        ("zp2tf", 3, 3, 2),
        ("ldl", 1, 4, 4),
        ("fma", 3, 3, 1),
        ("addLayers", 2, 2, 1),
        ("connectLayers", 3, 3, 1),
        ("uistyle", 0, 4, 1),
        ("addStyle", 2, 4, 0),
        ("trainingProgressMonitor", 0, 6, 1),
        ("recordMetrics", 2, 6, 0),
        ("updateInfo", 1, 5, 0),
        ("groupSubPlot", 3, 3, 0),
        ("__trainingProgressMonitor_yscale", 3, 3, 0),
        ("__trainingProgressMonitor_stop", 2, 2, 0),
        ("exportPlotAsImage", 2, 2, 0),
        ("digitTrain4DArrayData", 0, 0, 3),
        ("__deep_learning_square_grad", 1, 1, 2),
        ("__deep_learning_network_grad", 2, 2, 1),
        ("__trainingProgressMonitor_set_Metrics", 2, 2, 1),
        ("__trainingProgressMonitor_set_Info", 2, 2, 1),
        ("__trainingProgressMonitor_set_Visible", 2, 2, 1),
        ("__trainingProgressMonitor_set_Progress", 2, 2, 1),
        ("__trainingProgressMonitor_set_Status", 2, 2, 1),
        ("__trainingProgressMonitor_set_XLabel", 2, 2, 1),
        ("plotmatrix", 1, 4, 5),
        ("removeStyle", 1, 2, 0),
        ("fea.Frequency.hertz", 1, 1, 1),
        ("fea.FluidDomain.newtonian", 3, 3, 1),
        ("fea.ContactInterface.frictionless", 3, 3, 1),
        ("fea.ContactInterface.coulomb", 4, 4, 1),
        ("fea.ConjugateHeatTransferInterface.resistance", 4, 4, 1),
        ("allchild", 1, 1, 1),
        ("parquetDatastore.read", 1, 1, 1),
        ("parquetDatastore.reset", 1, 1, 0),
        ("matlab.io.RowFilter.not", 1, 1, 1),
        ("matlab.io.RowFilter.eq", 2, 2, 1),
        ("optim.problemdef.OptimizationExitflag.double", 1, 1, 1),
        ("getSecret", 1, 1, 1),
        ("getSecretMetadata", 1, 1, 1),
        ("isSecret", 1, 1, 1),
        ("listSecrets", 0, 0, 1),
        ("pattern.plus", 2, 2, 1),
        ("pattern.or", 2, 2, 1),
        ("optim.problemdef.OptimizationExpression.uminus", 1, 1, 1),
        ("optim.problemdef.OptimizationExpression.times", 2, 2, 1),
        ("optim.problemdef.OptimizationExpression.subsasgn", 3, 3, 1),
        ("parallel.defaultProfile", 0, 1, 1),
        ("saveProfile", 1, 1, 0),
        ("saveAsProfile", 2, 2, 0),
        ("__runmat_cluster_get_jobs", 1, 1, 1),
        ("__runmat_cluster_set_num_threads", 2, 2, 1),
        ("__runmat_gpudevice_set_cache_policy", 2, 2, 1),
    ] {
        let entry = builtin_catalog_entry_by_name(name).unwrap();
        for inputs in 0..=max + 1 {
            for requested in 0..=outputs + 1 {
                let call = infer_catalog_call(
                    entry,
                    &CallRequest {
                        arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue); inputs],
                        literals: LiteralContext::default(),
                        outputs: OutputSelection::new(RequestedOutputCount::Exactly(requested)),
                    },
                );
                let rejected = call
                    .diagnostics
                    .iter()
                    .any(|d| matches!(d.severity, InferenceSeverity::Error));
                if matches!(name, "fopen" | "fclose") {
                    assert_eq!(
                        entry.descriptor.accepts_counts(inputs, requested),
                        !rejected,
                        "{name}({inputs}) -> {requested}"
                    );
                }
                assert_eq!(
                    rejected,
                    inputs < min
                        || inputs > max
                        || (requested > outputs
                            && !matches!(name, "MemoizedFunction.subsref" | "next"))
                        || (name == "matlab.buildtool.Plan.plot" && inputs == 2)
                        || (matches!(
                            name,
                            "uistyle"
                                | "addStyle"
                                | "trainingProgressMonitor"
                                | "recordMetrics"
                                | "updateInfo"
                        ) && (inputs - min) % 2 == 1),
                    "{name}({inputs}) -> {requested}"
                );
            }
        }
    }
    for (name, max) in [("lab2rgb", 3), ("rgb2lab", 5), ("optimwarmstart", 6)] {
        let entry = builtin_catalog_entry_by_name(name).unwrap();
        for inputs in 0..=max + 2 {
            let valid = match name {
                "optimwarmstart" => matches!(inputs, 2 | 6),
                _ => inputs <= max && inputs % 2 == 1,
            };
            assert_eq!(entry.descriptor.accepts_input_count(inputs), valid);
            let call = infer_catalog_call(
                entry,
                &CallRequest {
                    arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue); inputs],
                    literals: LiteralContext::default(),
                    outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
                },
            );
            assert_eq!(
                call.diagnostics
                    .iter()
                    .any(|d| matches!(d.severity, InferenceSeverity::Error)),
                !valid,
                "{name}({inputs})"
            );
        }
    }
    for (name, prefix) in [
        ("lasso", 2),
        ("lassoglm", 3),
        ("loadlibrary", 2),
        ("clibgen.buildInterface", 3),
        ("matfile", 3),
        ("h5create", 3),
        ("arrayDatastore", 1),
        ("datastore", 1),
        ("tabularTextDatastore", 1),
        ("fileDatastore", 1),
        ("parquetDatastore", 1),
        ("mnrfit", 2),
        ("tsne", 1),
        ("tcpclient", 2),
        ("tcpserver", 2),
        ("writematrix", 2),
        ("writecell", 2),
    ] {
        let entry = builtin_catalog_entry_by_name(name).unwrap();
        for tail in 0..=4 {
            let count = prefix + tail;
            let paired = tail % 2 == 0;
            let requested = usize::from(name != "h5create");
            assert_eq!(
                entry.descriptor.option_names(prefix, count).is_some(),
                paired,
                "{name}({count})"
            );
            assert_eq!(
                entry.descriptor.accepts_input_count(count),
                paired,
                "{name}({count})"
            );
            let result = infer_catalog_call(
                entry,
                &CallRequest {
                    arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue); count],
                    literals: LiteralContext::default(),
                    outputs: OutputSelection::new(RequestedOutputCount::Exactly(requested)),
                },
            );
            assert_eq!(
                result
                    .diagnostics
                    .iter()
                    .any(|d| matches!(d.severity, InferenceSeverity::Error)),
                !paired,
                "{name}({count})"
            );
        }
    }
}

#[test]
fn parallel_collective_documentation_is_catalog_owned_and_executable() {
    for name in [
        "labBarrier",
        "labBroadcast",
        "labSend",
        "labReceive",
        "labProbe",
        "labSendReceive",
        "gplus",
        "gcat",
        "gop",
        "spmdBarrier",
        "spmdBroadcast",
        "spmdSend",
        "spmdReceive",
        "spmdProbe",
        "spmdSendReceive",
        "spmdPlus",
        "spmdCat",
        "spmdReduce",
    ] {
        let entry = builtin_catalog_entry_by_name(name).expect("parallel collective catalog entry");
        let documentation = &entry.documentation;
        assert_eq!(
            documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(documentation.examples.len(), 1, "{name}");
        assert_eq!(documentation.faqs.len(), 5, "{name}");
        assert!(
            documentation
                .sections
                .iter()
                .any(|section| section.heading == "Failures and cancellation"),
            "{name}"
        );
        assert!(!documentation.evidence.implementation.is_empty(), "{name}");
        assert!(!documentation.evidence.verification.is_empty(), "{name}");
        assert!(documentation.examples.iter().all(|example| {
            !example.id.is_empty()
                && example.harness == BuiltinExampleHarness::Native
                && matches!(
                    example.verification,
                    BuiltinExampleVerification::Assertions { .. }
                )
        }));
    }
}

#[test]
fn gpu_array_inference_preserves_or_converts_typed_facts_before_device_placement() {
    use runmat_types::{
        CallRequest, LiteralContext, LiteralValue, NumericClass, NumericDomain, NumericFact,
        OutputSelection, RequestedOutputCount, ShapeFact, StorageFact, ValueFact, ValueKindFact,
    };

    let entry = builtin_catalog_entry_by_name("gpuArray").expect("gpuArray catalog entry");
    let mut source = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::UInt16,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(4), Some(1)]),
        StorageFact::Dense,
    );
    source.residency = runmat_types::ResidencyFact::Host;

    let preserve = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![source.clone()],
            literals: LiteralContext::new(vec![LiteralValue::Unknown]),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert_eq!(preserve.outputs[0].kind, source.kind);
    assert_eq!(preserve.outputs[0].shape, source.shape);
    assert_eq!(
        preserve.outputs[0].residency,
        runmat_types::ResidencyFact::Device { provider: None }
    );

    let convert = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![source.clone(), ValueFact::scalar(ValueKindFact::String)],
            literals: LiteralContext::new(vec![
                LiteralValue::Unknown,
                LiteralValue::String("int32".into()),
            ]),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert_eq!(
        convert.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Int32,
            domain: NumericDomain::Real,
        })
    );

    let reshape = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![
                source,
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
            ],
            literals: LiteralContext::new(vec![
                LiteralValue::Unknown,
                LiteralValue::Number(2.0),
                LiteralValue::Number(2.0),
            ]),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert_eq!(
        reshape.outputs[0].shape,
        ShapeFact::from(vec![Some(2), Some(2)])
    );
}

#[test]
fn distributed_call_inference_preserves_the_execution_owned_value_contract() {
    use runmat_types::{
        CallRequest, DistributedFact, DistributedOwner, DistributedValueId, DistributionScheme,
        LiteralContext, NumericClass, NumericDomain, NumericFact, OutputSelection,
        ProgramFunctionId, RequestedOutputCount, ValueFact, ValueKindFact,
    };

    let local = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Int16,
        domain: NumericDomain::Complex,
    }));
    let distributed = DistributedFact {
        id: DistributedValueId {
            function: ProgramFunctionId(7),
            ordinal: 3,
        },
        owner: DistributedOwner::Client(ProgramFunctionId(7)),
        scheme: Some(DistributionScheme::Replicated),
        value: Box::new(local),
        materializable: true,
    };
    let request = CallRequest {
        arguments: vec![ValueFact::scalar(ValueKindFact::Distributed(
            distributed.clone(),
        ))],
        literals: LiteralContext::default(),
        outputs: OutputSelection::new(RequestedOutputCount::One),
    };

    let mapped = infer_catalog_call(
        builtin_catalog_entry_by_name("abs").expect("abs entry"),
        &request,
    );
    assert!(mapped.diagnostics.is_empty(), "{:#?}", mapped.diagnostics);
    let ValueKindFact::Distributed(mapped) = &mapped.outputs[0].kind else {
        panic!("partition-local mapping must retain a distributed result fact");
    };
    assert_eq!(mapped.id, distributed.id);
    assert_eq!(mapped.owner, distributed.owner);
    assert_eq!(mapped.scheme, distributed.scheme);
    assert_eq!(mapped.materializable, distributed.materializable);
    assert_eq!(
        mapped.value.kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Int16,
            domain: NumericDomain::Real,
        })
    );

    let gathered = infer_catalog_call(
        builtin_catalog_entry_by_name("gather").expect("gather entry"),
        &request,
    );
    assert!(
        gathered.diagnostics.is_empty(),
        "{:#?}",
        gathered.diagnostics
    );
    assert!(matches!(
        gathered.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Int16,
            domain: NumericDomain::Complex,
        })
    ));
}

#[test]
fn current_parallel_context_contracts_are_typed_and_parallel_capable() {
    for name in ["getCurrentTask", "getCurrentWorker", "getCurrentJob"] {
        let entry = builtin_catalog_entry_by_name(name).expect("parallel context catalog entry");
        let effects = entry.contract.effect_set();
        let capabilities = entry.contract.capability_set();

        assert_eq!(
            effects.0,
            [EffectKind::MayThrow].into_iter().collect(),
            "{name} must not acquire an unknown effect"
        );
        assert_eq!(
            capabilities.0,
            [CapabilityRequirement::ParallelRuntime]
                .into_iter()
                .collect(),
            "{name} must retain its execution capability through analysis"
        );
        assert_eq!(
            entry.contract.maturity,
            BuiltinContractMaturity::DynamicByDesign
        );
    }
}

#[test]
fn parallel_surface_retains_pool_future_and_fetch_facts() {
    use runmat_types::{
        CallRequest, CallableFact, ExecutionFact, FutureStateFact, LiteralContext, LiteralValue,
        NumericClass, NumericDomain, NumericFact, OutputSelection, RequestedOutputCount, ValueFact,
        ValueKindFact,
    };

    let request = CallRequest {
        arguments: Vec::new(),
        literals: LiteralContext::default(),
        outputs: OutputSelection::new(RequestedOutputCount::One),
    };
    let pool = infer_catalog_call(
        builtin_catalog_entry_by_name("parpool").expect("parpool entry"),
        &request,
    );
    assert!(matches!(
        pool.outputs[0].kind,
        ValueKindFact::Execution(ExecutionFact::Pool)
    ));
    assert_eq!(
        pool.capabilities.0,
        [CapabilityRequirement::ParallelRuntime]
            .into_iter()
            .collect()
    );

    let callable_output = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::UInt16,
        domain: NumericDomain::Real,
    }));
    let callable = ValueFact::scalar(ValueKindFact::Callable(CallableFact {
        identity: None,
        capabilities: Default::default(),
        parameters: vec![ValueFact::unknown(
            runmat_types::DynamicReason::RuntimeValue,
        )],
        parameters_complete: true,
        outputs: vec![callable_output.clone()],
        outputs_complete: true,
        variadic_inputs: false,
        variadic_outputs: false,
        captures: Vec::new(),
        captures_complete: true,
    }));
    let future = infer_catalog_call(
        builtin_catalog_entry_by_name("parfeval").expect("parfeval entry"),
        &CallRequest {
            arguments: vec![
                callable,
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
                ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue),
            ],
            literals: LiteralContext::new(vec![
                LiteralValue::Unknown,
                LiteralValue::Number(1.0),
                LiteralValue::Unknown,
            ]),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert!(matches!(
        &future.outputs[0].kind,
        ValueKindFact::Execution(ExecutionFact::Future {
            output,
            state: FutureStateFact::Unknown,
        }) if output.outputs == vec![callable_output.clone()] && !output.variadic
    ));

    let fetched = infer_catalog_call(
        builtin_catalog_entry_by_name("fetchOutputs").expect("fetchOutputs entry"),
        &CallRequest {
            arguments: future.outputs,
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert_eq!(fetched.outputs, vec![callable_output]);
    assert!(fetched.effects.0.contains(&EffectKind::MaySuspend));
    assert!(fetched.effects.0.contains(&EffectKind::MayThrow));
}

#[test]
fn codistributor_constructors_have_static_value_class_facts() {
    use runmat_types::{
        CallRequest, LiteralContext, OutputSelection, RequestedOutputCount, ValueKindFact,
    };

    let request = CallRequest {
        arguments: Vec::new(),
        literals: LiteralContext::default(),
        outputs: OutputSelection::new(RequestedOutputCount::One),
    };
    for (builtin, expected_class) in [
        ("codistributor1d", "codistributor1d"),
        ("codistributor2dbc", "codistributor2dbc"),
    ] {
        let inference = infer_catalog_call(
            builtin_catalog_entry_by_name(builtin).expect("codistributor catalog entry"),
            &request,
        );
        assert!(inference.diagnostics.is_empty(), "{builtin}");
        let ValueKindFact::Object(object) = &inference.outputs[0].kind else {
            panic!("{builtin} must produce an object fact");
        };
        assert_eq!(
            object
                .runtime_class
                .as_ref()
                .map(ClassIdentity::display_name),
            Some(expected_class)
        );
        assert_eq!(object.handle_semantics, Some(false));
    }
}

#[test]
fn zeros_contract_uses_literal_dimensions_class_and_like_residency() {
    use runmat_types::{
        CallRequest, LiteralContext, LiteralValue, NumericClass, NumericDomain, NumericFact,
        OutputSelection, RequestedOutputCount, ResidencyFact, ShapeFact, StorageFact, ValueFact,
        ValueKindFact,
    };

    let dimension = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }));
    let request = CallRequest {
        arguments: vec![dimension.clone(), dimension],
        literals: LiteralContext::new(vec![LiteralValue::Number(2.0), LiteralValue::Number(3.0)]),
        outputs: OutputSelection::new(RequestedOutputCount::One),
    };
    let inference = infer_catalog_call(
        builtin_catalog_entry_by_name("zeros").expect("zeros entry"),
        &request,
    );
    assert!(inference.diagnostics.is_empty());
    assert_eq!(
        inference.outputs[0].shape,
        ShapeFact::from(vec![Some(2), Some(3)])
    );
    assert_eq!(inference.outputs[0].storage, StorageFact::Dense);

    let mut prototype = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::UInt64,
            domain: NumericDomain::Complex,
        }),
        ShapeFact::from(vec![Some(4), Some(5)]),
        StorageFact::Dense,
    );
    prototype.residency = ResidencyFact::Device {
        provider: Some("pilot".into()),
    };
    let like = ValueFact::scalar(ValueKindFact::String);
    let request = CallRequest {
        arguments: vec![like, prototype.clone()],
        literals: LiteralContext::new(vec![
            LiteralValue::Keyword("like".into()),
            LiteralValue::Unknown,
        ]),
        outputs: OutputSelection::new(RequestedOutputCount::One),
    };
    let inference = infer_catalog_call(
        builtin_catalog_entry_by_name("zeros").expect("zeros entry"),
        &request,
    );
    assert_eq!(inference.outputs[0].kind, prototype.kind);
    assert_eq!(inference.outputs[0].shape, prototype.shape);
    assert_eq!(inference.outputs[0].residency, prototype.residency);
}

#[test]
fn full_contract_densifies_sparse_facts_without_losing_class_shape_or_residency() {
    use runmat_types::{
        CallRequest, NumericClass, NumericDomain, NumericFact, OutputSelection,
        RequestedOutputCount, ShapeFact, StorageFact, ValueFact, ValueKindFact,
    };

    let mut input = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::UInt32,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(2), Some(3)]),
        StorageFact::Sparse,
    );
    input.residency = runmat_types::ResidencyFact::Host;
    let request = CallRequest {
        arguments: vec![input.clone()],
        literals: runmat_types::LiteralContext::default(),
        outputs: OutputSelection::new(RequestedOutputCount::One),
    };
    let inference = infer_catalog_call(
        builtin_catalog_entry_by_name("full").expect("full entry"),
        &request,
    );
    assert!(inference.diagnostics.is_empty());
    assert_eq!(inference.outputs[0].kind, input.kind);
    assert_eq!(inference.outputs[0].shape, input.shape);
    assert_eq!(inference.outputs[0].residency, input.residency);
    assert_eq!(inference.outputs[0].storage, StorageFact::Dense);
}

#[test]
fn radian_trigonometric_leaves_own_complete_contracts_documentation_and_examples() {
    for (name, function, example_count) in [
        ("sin", TrigonometricFunction::Sin, 5),
        ("cos", TrigonometricFunction::Cos, 6),
        ("tan", TrigonometricFunction::Tan, 8),
    ] {
        let entry = builtin_catalog_entry_by_name(name).expect("trigonometric catalog entry");
        assert_eq!(
            entry.contract.inference_rule,
            BuiltinInferenceRule::Math(MathInferenceRule::Trigonometric(function))
        );
        assert_eq!(
            entry.documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(entry.documentation.examples.len(), example_count);
        assert_eq!(entry.documentation.faqs.len(), 8);
        assert!(entry
            .documentation
            .examples
            .iter()
            .all(|example| !example.id.is_empty() && !example.program.is_empty()));
        assert_eq!(entry.bindings, REQUIRED_DEFAULT_BINDING.as_slice());
        assert_eq!(entry.extensions.len(), 4);
        assert_eq!(entry.integer_capabilities.len(), 1);
    }
}

#[test]
fn hyperbolic_sine_owns_a_complete_typed_contract_and_documentation() {
    let entry = builtin_catalog_entry_by_name("sinh").expect("sinh catalog entry");
    assert_eq!(
        entry.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::Hyperbolic(HyperbolicFunction::Sine))
    );
    assert_eq!(
        entry.documentation.authority,
        BuiltinDocumentationAuthority::Catalog
    );
    assert_eq!(entry.documentation.examples.len(), 6);
    assert_eq!(entry.documentation.faqs.len(), 9);
    assert_eq!(entry.bindings, REQUIRED_DEFAULT_BINDING.as_slice());
    assert_eq!(entry.extensions.len(), 3);
    assert_eq!(entry.integer_capabilities.len(), 1);
}

#[test]
fn hyperbolic_cosine_owns_a_complete_typed_contract_and_documentation() {
    let entry = builtin_catalog_entry_by_name("cosh").expect("cosh catalog entry");
    assert_eq!(
        entry.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::Hyperbolic(HyperbolicFunction::Cosine))
    );
    assert_eq!(
        entry.documentation.authority,
        BuiltinDocumentationAuthority::Catalog
    );
    assert_eq!(entry.documentation.examples.len(), 6);
    assert_eq!(entry.documentation.faqs.len(), 8);
    assert_eq!(entry.bindings, REQUIRED_DEFAULT_BINDING.as_slice());
    assert_eq!(entry.extensions.len(), 3);
    assert_eq!(entry.integer_capabilities.len(), 1);
}

#[test]
fn hyperbolic_tangent_owns_a_complete_typed_contract_and_documentation() {
    let entry = builtin_catalog_entry_by_name("tanh").expect("tanh catalog entry");
    assert_eq!(
        entry.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::Hyperbolic(HyperbolicFunction::Tangent))
    );
    assert_eq!(
        entry.documentation.authority,
        BuiltinDocumentationAuthority::Catalog
    );
    assert_eq!(entry.documentation.examples.len(), 7);
    assert_eq!(entry.documentation.faqs.len(), 8);
    assert_eq!(entry.bindings, REQUIRED_DEFAULT_BINDING.as_slice());
    assert_eq!(entry.extensions.len(), 3);
    assert_eq!(entry.integer_capabilities.len(), 1);
}

#[test]
fn unary_rounding_leaves_own_complete_contracts_documentation_and_examples() {
    for (name, function, faq_count) in [
        ("ceil", RoundingFunction::Ceil, 7),
        ("fix", RoundingFunction::Fix, 5),
        ("floor", RoundingFunction::Floor, 8),
    ] {
        let entry = builtin_catalog_entry_by_name(name).expect("rounding catalog entry");
        assert_eq!(
            entry.contract.inference_rule,
            BuiltinInferenceRule::Math(MathInferenceRule::Rounding(function))
        );
        assert_eq!(
            entry.documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(entry.documentation.examples.len(), 7);
        assert_eq!(entry.documentation.faqs.len(), faq_count);
        assert!(entry.documentation.example_exemption.is_none());
        assert!(entry
            .documentation
            .examples
            .iter()
            .all(|example| !example.id.is_empty() && !example.program.is_empty()));
        assert_eq!(entry.bindings, REQUIRED_DEFAULT_BINDING.as_slice());
        assert!(entry.extensions.is_empty());
        assert_eq!(entry.integer_capabilities.len(), 1);
    }
}

#[test]
fn unary_rounding_contracts_preserve_typed_facts_and_tabular_identity() {
    use runmat_types::{
        CallRequest, LiteralContext, NumericClass, NumericDomain, NumericFact, ObjectFact,
        OutputSelection, RequestedOutputCount, ResidencyFact, ShapeFact, StorageFact, ValueFact,
        ValueKindFact,
    };
    use std::collections::BTreeMap;

    for name in ["ceil", "fix", "floor"] {
        let entry = builtin_catalog_entry_by_name(name).expect("rounding catalog entry");
        let device = ResidencyFact::Device {
            provider: Some("rounding-provider".into()),
        };
        let mut single = ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Single,
                domain: NumericDomain::Complex,
            }),
            ShapeFact::from(vec![Some(2), Some(3)]),
            StorageFact::Dense,
        );
        single.residency = device.clone();
        let inferred = infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![single.clone()],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        );
        assert!(inferred.diagnostics.is_empty(), "{name}");
        assert_eq!(inferred.outputs[0].kind, single.kind, "{name}");
        assert_eq!(inferred.outputs[0].shape, single.shape, "{name}");
        // Floating rounding may execute on the device or use structured host
        // fallback; the static fact must not promise either placement.
        assert_eq!(
            inferred.outputs[0].residency,
            ResidencyFact::Unknown,
            "{name}"
        );

        let mut integer = ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::UInt64,
                domain: NumericDomain::Real,
            }),
            ShapeFact::from(vec![Some(1), Some(4)]),
            StorageFact::Dense,
        );
        integer.residency = device.clone();
        let exact = infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![integer.clone()],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        );
        assert!(exact.diagnostics.is_empty(), "{name}");
        assert_eq!(exact.outputs[0], integer, "{name}");

        let mut logical = ValueFact::proven(
            ValueKindFact::Logical,
            ShapeFact::from(vec![Some(2), Some(2)]),
            StorageFact::Dense,
        );
        logical.residency = device.clone();
        let promoted = infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![logical],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        );
        assert!(promoted.diagnostics.is_empty(), "{name}");
        assert_eq!(
            promoted.outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            }),
            "{name}"
        );
        assert_eq!(
            promoted.outputs[0].residency,
            ResidencyFact::Unknown,
            "{name}"
        );

        let table = ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(runmat_types::standard::TABLE.owned()),
                properties: BTreeMap::from([(
                    "Variables".into(),
                    ValueFact::scalar(ValueKindFact::Logical),
                )]),
                properties_complete: true,
                handle_semantics: Some(false),
            }),
            ShapeFact::Scalar,
            StorageFact::Opaque,
        );
        let table_output = infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![table],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        );
        let ValueKindFact::Object(table_output) = &table_output.outputs[0].kind else {
            panic!("expected {name} to preserve tabular identity");
        };
        assert_eq!(
            table_output.runtime_class,
            Some(runmat_types::standard::TABLE.owned()),
            "{name}"
        );
        assert!(table_output.properties.is_empty(), "{name}");
        assert!(!table_output.properties_complete, "{name}");
    }
}

#[test]
fn unary_rounding_contracts_reject_sparse_and_complex_integer_inputs() {
    use runmat_types::{
        CallRequest, LiteralContext, NumericClass, NumericDomain, NumericFact, OutputSelection,
        RequestedOutputCount, ShapeFact, StorageFact, ValueFact, ValueKindFact,
    };

    for name in ["ceil", "fix", "floor"] {
        let entry = builtin_catalog_entry_by_name(name).expect("rounding catalog entry");
        for input in [
            ValueFact::proven(
                ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                }),
                ShapeFact::from(vec![Some(3), Some(3)]),
                StorageFact::Sparse,
            ),
            ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Int32,
                domain: NumericDomain::Complex,
            })),
        ] {
            let inferred = infer_catalog_call(
                entry,
                &CallRequest {
                    arguments: vec![input],
                    literals: LiteralContext::default(),
                    outputs: OutputSelection::new(RequestedOutputCount::One),
                },
            );
            assert_eq!(inferred.diagnostics.len(), 1, "{name}");
            assert!(matches!(
                inferred.outputs[0].certainty,
                runmat_types::CertaintyFact::Dynamic(
                    runmat_types::DynamicReason::UnsupportedRepresentation
                )
            ));
        }
    }
}

#[test]
fn round_owns_complete_multi_form_contract_documentation_and_examples() {
    let entry = builtin_catalog_entry_by_name("round").expect("round catalog entry");
    assert_eq!(
        entry.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::Round)
    );
    assert_eq!(
        entry.documentation.authority,
        BuiltinDocumentationAuthority::Catalog
    );
    assert_eq!(entry.documentation.examples.len(), 9);
    assert_eq!(entry.documentation.faqs.len(), 9);
    assert!(entry.documentation.example_exemption.is_none());
    assert_eq!(entry.bindings, REQUIRED_DEFAULT_BINDING.as_slice());
    assert_eq!(entry.extensions.len(), 2);
    assert_eq!(entry.integer_capabilities.len(), 2);
}

#[test]
fn round_contract_preserves_typed_data_and_validates_controls() {
    use runmat_types::{
        CallRequest, LiteralContext, LiteralValue, NumericClass, NumericDomain, NumericFact,
        OutputSelection, RequestedOutputCount, ResidencyFact, ShapeFact, StorageFact, ValueFact,
        ValueKindFact,
    };

    let entry = builtin_catalog_entry_by_name("round").expect("round catalog entry");
    let outputs = OutputSelection::new(RequestedOutputCount::One);
    let mut single = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Complex,
        }),
        ShapeFact::from(vec![Some(2), Some(3)]),
        StorageFact::Dense,
    );
    single.residency = ResidencyFact::Device {
        provider: Some("round-provider".into()),
    };
    let significant = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![
                single.clone(),
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
                ValueFact::scalar(ValueKindFact::String),
            ],
            literals: LiteralContext::new(vec![
                LiteralValue::Unknown,
                LiteralValue::Number(3.0),
                LiteralValue::String("significant".into()),
            ]),
            outputs: outputs.clone(),
        },
    );
    assert!(significant.diagnostics.is_empty());
    assert_eq!(significant.outputs[0].kind, single.kind);
    assert_eq!(significant.outputs[0].shape, single.shape);
    assert_eq!(significant.outputs[0].residency, ResidencyFact::Unknown);

    let mut integer = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::UInt64,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(1), Some(2)]),
        StorageFact::Dense,
    );
    integer.residency = ResidencyFact::Device {
        provider: Some("round-provider".into()),
    };
    let exact = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![integer.clone()],
            literals: LiteralContext::default(),
            outputs: outputs.clone(),
        },
    );
    assert!(exact.diagnostics.is_empty());
    assert_eq!(exact.outputs[0], integer);

    for (arguments, literals) in [
        (
            vec![
                single.clone(),
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
            ],
            vec![LiteralValue::Unknown, LiteralValue::Number(1.5)],
        ),
        (
            vec![
                single.clone(),
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
                ValueFact::scalar(ValueKindFact::String),
            ],
            vec![
                LiteralValue::Unknown,
                LiteralValue::Number(0.0),
                LiteralValue::String("significant".into()),
            ],
        ),
    ] {
        let invalid = infer_catalog_call(
            entry,
            &CallRequest {
                arguments,
                literals: LiteralContext::new(literals),
                outputs: outputs.clone(),
            },
        );
        assert_eq!(invalid.diagnostics.len(), 1);
    }

    let integer_digits = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![
                integer,
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Int8,
                    domain: NumericDomain::Real,
                })),
            ],
            literals: LiteralContext::default(),
            outputs,
        },
    );
    assert_eq!(integer_digits.diagnostics.len(), 1);
    assert!(matches!(
        integer_digits.outputs[0].certainty,
        runmat_types::CertaintyFact::Dynamic(
            runmat_types::DynamicReason::UnsupportedRepresentation
        )
    ));
}

#[test]
fn direct_hyperbolic_contracts_preserve_floating_facts_and_type_conversion_boundaries() {
    use runmat_types::{
        CallRequest, LiteralContext, NumericClass, NumericDomain, NumericFact, OutputSelection,
        RequestedOutputCount, ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
    };

    for name in ["sinh", "cosh", "tanh"] {
        let entry = builtin_catalog_entry_by_name(name).expect("hyperbolic catalog entry");
        let mut complex_single = ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Single,
                domain: NumericDomain::Complex,
            }),
            ShapeFact::from(vec![Some(2), Some(3)]),
            StorageFact::Dense,
        );
        complex_single.residency = ResidencyFact::Device {
            provider: Some("source-provider".into()),
        };
        let inferred = infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![complex_single.clone()],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        );
        assert!(inferred.diagnostics.is_empty());
        assert_eq!(inferred.outputs[0].kind, complex_single.kind);
        assert_eq!(inferred.outputs[0].shape, complex_single.shape);
        assert_eq!(inferred.outputs[0].storage, StorageFact::Dense);
        assert_eq!(inferred.outputs[0].residency, complex_single.residency);

        let integer = infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![ValueFact::proven(
                    ValueKindFact::Numeric(NumericFact {
                        class: NumericClass::Int64,
                        domain: NumericDomain::Real,
                    }),
                    ShapeFact::from(vec![Some(4), Some(1)]),
                    StorageFact::Dense,
                )],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        );
        assert!(integer.diagnostics.is_empty());
        assert_eq!(
            integer.outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            })
        );
        assert_eq!(
            integer.outputs[0].shape,
            ShapeFact::from(vec![Some(4), Some(1)])
        );

        let sparse = infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![ValueFact::proven(
                    ValueKindFact::Numeric(NumericFact {
                        class: NumericClass::Double,
                        domain: NumericDomain::Real,
                    }),
                    ShapeFact::from(vec![Some(4), Some(4)]),
                    StorageFact::Sparse,
                )],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        );
        assert_eq!(sparse.diagnostics.len(), 1);
        assert_eq!(
            sparse.outputs[0].certainty,
            runmat_types::CertaintyFact::Dynamic(
                runmat_types::DynamicReason::UnsupportedRepresentation
            )
        );
    }
}

#[test]
fn radian_trigonometric_contracts_preserve_floating_class_and_apply_like_representation() {
    use runmat_types::{
        CallRequest, LiteralContext, LiteralValue, NumericClass, NumericDomain, NumericFact,
        OutputSelection, RequestedOutputCount, ResidencyFact, ShapeFact, StorageFact, ValueFact,
        ValueKindFact,
    };

    for name in ["sin", "cos", "tan"] {
        let entry = builtin_catalog_entry_by_name(name).expect("trigonometric catalog entry");
        let mut input = ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Single,
                domain: NumericDomain::Real,
            }),
            ShapeFact::from(vec![Some(2), Some(3)]),
            StorageFact::Dense,
        );
        input.residency = ResidencyFact::Device {
            provider: Some("source-provider".into()),
        };
        let inferred = infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![input.clone()],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        );
        assert!(inferred.diagnostics.is_empty());
        assert_eq!(inferred.outputs[0].kind, input.kind);
        assert_eq!(inferred.outputs[0].shape, input.shape);
        assert_eq!(inferred.outputs[0].storage, StorageFact::Dense);
        assert_eq!(inferred.outputs[0].residency, ResidencyFact::Unknown);

        let mut prototype = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Complex,
        }));
        prototype.residency = ResidencyFact::Device {
            provider: Some("prototype-provider".into()),
        };
        let like = infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![
                    input,
                    ValueFact::scalar(ValueKindFact::String),
                    prototype.clone(),
                ],
                literals: LiteralContext::new(vec![
                    LiteralValue::Unknown,
                    LiteralValue::String("like".into()),
                    LiteralValue::Unknown,
                ]),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        );
        assert!(like.diagnostics.is_empty());
        assert_eq!(
            like.outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Single,
                domain: NumericDomain::Complex,
            })
        );
        assert_eq!(like.outputs[0].residency, prototype.residency);
    }
}

#[test]
fn radian_trigonometric_contracts_promote_extensions_and_reject_unsupported_representations() {
    use runmat_types::{
        CallRequest, LiteralContext, NumericClass, NumericDomain, NumericFact, OutputSelection,
        RequestedOutputCount, ShapeFact, StorageFact, ValueFact, ValueKindFact,
    };

    for name in ["sin", "cos", "tan"] {
        let entry = builtin_catalog_entry_by_name(name).expect("trigonometric catalog entry");
        let infer = |input| {
            infer_catalog_call(
                entry,
                &CallRequest {
                    arguments: vec![input],
                    literals: LiteralContext::default(),
                    outputs: OutputSelection::new(RequestedOutputCount::One),
                },
            )
        };
        let integer = infer(ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::UInt16,
                domain: NumericDomain::Real,
            }),
            ShapeFact::from(vec![Some(4), Some(1)]),
            StorageFact::Dense,
        ));
        assert_eq!(
            integer.outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            })
        );
        assert_eq!(
            integer.outputs[0].shape,
            ShapeFact::from(vec![Some(4), Some(1)])
        );

        for kind in [ValueKindFact::Logical, ValueKindFact::Character] {
            let extension = infer(ValueFact::scalar(kind));
            assert!(extension.diagnostics.is_empty());
            assert_eq!(
                extension.outputs[0].kind,
                ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })
            );
        }

        let sparse = infer(ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            }),
            ShapeFact::from(vec![Some(3), Some(3)]),
            StorageFact::Sparse,
        ));
        assert!(sparse
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RM-CATALOG-TRIGONOMETRIC-SPARSE"));

        let complex_integer = infer(ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Int32,
            domain: NumericDomain::Complex,
        })));
        assert!(complex_integer
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RM-CATALOG-TRIGONOMETRIC-COMPLEX-INTEGER"));
    }
}

#[test]
fn pi_scaled_sine_owns_exact_typed_host_contract_and_documentation() {
    use runmat_types::{
        CallRequest, LiteralContext, NumericClass, NumericDomain, NumericFact, OutputSelection,
        RequestedOutputCount, ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
    };

    let entry = builtin_catalog_entry_by_name("sinpi").expect("sinpi catalog entry");
    assert_eq!(
        entry.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::PiScaledTrigonometric(
            PiScaledTrigonometricFunction::Sin,
        ))
    );
    assert_eq!(
        entry.documentation.authority,
        BuiltinDocumentationAuthority::Catalog
    );
    assert_eq!(entry.documentation.examples.len(), 5);
    assert_eq!(entry.documentation.faqs.len(), 6);
    assert_eq!(entry.bindings, REQUIRED_DEFAULT_BINDING.as_slice());
    assert_eq!(entry.extensions.len(), 3);
    assert_eq!(entry.integer_capabilities.len(), 1);

    let mut input = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Complex,
        }),
        ShapeFact::from(vec![Some(2), Some(3)]),
        StorageFact::Dense,
    );
    input.residency = ResidencyFact::Device {
        provider: Some("source-provider".into()),
    };
    let infer = |input| {
        infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![input],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        )
    };
    let floating = infer(input.clone());
    assert!(floating.diagnostics.is_empty());
    assert_eq!(floating.outputs[0].kind, input.kind);
    assert_eq!(floating.outputs[0].shape, input.shape);
    assert_eq!(floating.outputs[0].residency, ResidencyFact::Host);

    let integer = infer(ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::UInt64,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(1), Some(2)]),
        StorageFact::Dense,
    ));
    assert!(integer.diagnostics.is_empty());
    assert_eq!(
        integer.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })
    );
    assert_eq!(integer.outputs[0].residency, ResidencyFact::Host);

    let sparse = infer(ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(2), Some(2)]),
        StorageFact::Sparse,
    ));
    assert!(sparse
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-PI-TRIGONOMETRIC-SPARSE"));
}

#[test]
fn pi_scaled_cosine_owns_exact_typed_resident_contract_and_documentation() {
    use runmat_types::{
        CallRequest, LiteralContext, NumericClass, NumericDomain, NumericFact, OutputSelection,
        RequestedOutputCount, ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
    };

    let entry = builtin_catalog_entry_by_name("cospi").expect("cospi catalog entry");
    assert_eq!(
        entry.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::PiScaledTrigonometric(
            PiScaledTrigonometricFunction::Cos,
        ))
    );
    assert_eq!(
        entry.documentation.authority,
        BuiltinDocumentationAuthority::Catalog
    );
    assert_eq!(entry.documentation.examples.len(), 5);
    assert_eq!(entry.documentation.faqs.len(), 6);
    assert_eq!(entry.bindings, REQUIRED_DEFAULT_BINDING.as_slice());
    assert_eq!(entry.extensions.len(), 3);
    assert_eq!(entry.integer_capabilities.len(), 1);
    assert_eq!(
        entry.placement.residency,
        BuiltinResidencyPolicy::PreserveInputs
    );
    let mut input = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Complex,
        }),
        ShapeFact::from(vec![Some(2), Some(3)]),
        StorageFact::Dense,
    );
    input.residency = ResidencyFact::Device {
        provider: Some("source-provider".into()),
    };
    let infer = |input| {
        infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![input],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        )
    };
    let floating = infer(input.clone());
    assert!(floating.diagnostics.is_empty());
    assert_eq!(floating.outputs[0].kind, input.kind);
    assert_eq!(floating.outputs[0].shape, input.shape);
    assert_eq!(floating.outputs[0].residency, input.residency);

    let integer = infer(ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::UInt64,
        domain: NumericDomain::Real,
    })));
    assert_eq!(
        integer.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })
    );

    let sparse = infer(ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(3), Some(3)]),
        StorageFact::Sparse,
    ));
    assert!(sparse
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-PI-TRIGONOMETRIC-SPARSE"));
}

#[test]
fn degree_sine_owns_typed_host_contract_and_documentation() {
    use runmat_types::{
        CallRequest, LiteralContext, NumericClass, NumericDomain, NumericFact, OutputSelection,
        RequestedOutputCount, ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
    };

    let entry = builtin_catalog_entry_by_name("sind").expect("sind catalog entry");
    assert_eq!(
        entry.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::DegreeTrigonometric(
            DegreeTrigonometricFunction::Sin,
        ))
    );
    assert_eq!(
        entry.documentation.authority,
        BuiltinDocumentationAuthority::Catalog
    );
    assert_eq!(entry.documentation.examples.len(), 5);
    assert_eq!(entry.bindings, REQUIRED_DEFAULT_BINDING.as_slice());

    let mut input = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Complex,
        }),
        ShapeFact::from(vec![Some(2), Some(3)]),
        StorageFact::Dense,
    );
    input.residency = ResidencyFact::Device {
        provider: Some("source-provider".into()),
    };
    let infer = |input| {
        infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![input],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        )
    };
    let floating = infer(input.clone());
    assert!(floating.diagnostics.is_empty());
    assert_eq!(floating.outputs[0].kind, input.kind);
    assert_eq!(floating.outputs[0].shape, input.shape);
    assert_eq!(floating.outputs[0].residency, ResidencyFact::Host);

    let integer = infer(ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::UInt64,
        domain: NumericDomain::Real,
    })));
    assert_eq!(
        integer.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real
        })
    );
    let character = infer(ValueFact::scalar(ValueKindFact::Character));
    assert!(character
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-DEGREE-TRIGONOMETRIC-INPUT"));
}

#[test]
fn degree_cosine_owns_typed_resident_contract_and_character_extension() {
    use runmat_types::{
        CallRequest, LiteralContext, NumericClass, NumericDomain, NumericFact, OutputSelection,
        RequestedOutputCount, ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
    };

    let entry = builtin_catalog_entry_by_name("cosd").expect("cosd catalog entry");
    assert_eq!(
        entry.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::DegreeTrigonometric(
            DegreeTrigonometricFunction::Cos,
        ))
    );
    assert_eq!(
        entry.documentation.authority,
        BuiltinDocumentationAuthority::Catalog
    );
    assert_eq!(entry.documentation.examples.len(), 5);
    assert_eq!(entry.extensions.len(), 3);
    assert_eq!(
        entry.placement.residency,
        BuiltinResidencyPolicy::PreserveInputs
    );

    let mut input = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Complex,
        }),
        ShapeFact::from(vec![Some(2), Some(3)]),
        StorageFact::Dense,
    );
    input.residency = ResidencyFact::Device {
        provider: Some("source-provider".into()),
    };
    let infer = |input| {
        infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![input],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        )
    };
    let floating = infer(input.clone());
    assert!(floating.diagnostics.is_empty());
    assert_eq!(floating.outputs[0].kind, input.kind);
    assert_eq!(floating.outputs[0].shape, input.shape);
    assert_eq!(floating.outputs[0].residency, input.residency);

    let character = infer(ValueFact::scalar(ValueKindFact::Character));
    assert!(character.diagnostics.is_empty());
    assert_eq!(
        character.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real
        })
    );
}

#[test]
fn degree_tangent_owns_typed_resident_contract_and_character_extension() {
    use runmat_types::{
        CallRequest, LiteralContext, NumericClass, NumericDomain, NumericFact, OutputSelection,
        RequestedOutputCount, ResidencyFact, ValueFact, ValueKindFact,
    };

    let entry = builtin_catalog_entry_by_name("tand").expect("tand catalog entry");
    assert_eq!(
        entry.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::DegreeTrigonometric(
            DegreeTrigonometricFunction::Tan
        ))
    );
    assert_eq!(
        entry.documentation.authority,
        BuiltinDocumentationAuthority::Catalog
    );
    assert_eq!(entry.documentation.examples.len(), 5);
    assert_eq!(
        entry.placement.residency,
        BuiltinResidencyPolicy::PreserveInputs
    );
    let infer = |input| {
        infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![input],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        )
    };

    let mut single = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Single,
        domain: NumericDomain::Real,
    }));
    single.residency = ResidencyFact::Device {
        provider: Some("source-provider".into()),
    };
    let floating = infer(single.clone());
    assert!(floating.diagnostics.is_empty());
    assert_eq!(floating.outputs[0].kind, single.kind);
    assert_eq!(floating.outputs[0].residency, single.residency);
    let character = infer(ValueFact::scalar(ValueKindFact::Character));
    assert!(character.diagnostics.is_empty());
    assert_eq!(
        character.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real
        })
    );
}

#[test]
fn inverse_sine_and_cosine_track_value_dependent_domain_and_preserve_residency() {
    use runmat_types::{
        CallRequest, CertaintyFact, DimensionFact, DynamicReason, LiteralContext, LiteralValue,
        NumericClass, NumericDomain, NumericFact, OutputSelection, RequestedOutputCount,
        ResidencyFact, ShapeFact, ValueFact, ValueKindFact,
    };

    for (name, function) in [
        ("asin", InverseTrigonometricFunction::Sine),
        ("acos", InverseTrigonometricFunction::Cosine),
    ] {
        let entry = builtin_catalog_entry_by_name(name).expect("inverse trig catalog entry");
        assert_eq!(
            entry.contract.inference_rule,
            BuiltinInferenceRule::Math(MathInferenceRule::InverseTrigonometric(function))
        );
        assert_eq!(
            entry.documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(entry.documentation.examples.len(), 6);
        assert_eq!(
            entry.placement.residency,
            BuiltinResidencyPolicy::PreserveInputs
        );
        assert_eq!(entry.placement.fusion, BuiltinFusionPolicy::Never);

        let input = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }));
        let infer_literal = |value| {
            infer_catalog_call(
                entry,
                &CallRequest {
                    arguments: vec![input.clone()],
                    literals: LiteralContext::new(vec![LiteralValue::Number(value)]),
                    outputs: OutputSelection::new(RequestedOutputCount::One),
                },
            )
        };
        let in_domain = infer_literal(0.5);
        assert!(in_domain.diagnostics.is_empty());
        assert_eq!(
            in_domain.outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real
            })
        );
        let promoted = infer_literal(1.2);
        assert!(promoted.diagnostics.is_empty());
        assert_eq!(
            promoted.outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Complex
            })
        );

        let mut dynamic_input = input;
        let matrix_shape = ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(2), DimensionFact::Known(3)],
        };
        dynamic_input.shape = matrix_shape.clone();
        dynamic_input.residency = ResidencyFact::Device {
            provider: Some("source-provider".into()),
        };
        let dynamic = infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![dynamic_input],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        );
        assert!(dynamic.diagnostics.is_empty());
        assert_eq!(dynamic.outputs[0].kind, ValueKindFact::Unknown);
        assert_eq!(dynamic.outputs[0].shape, matrix_shape);
        // A value-dependent real/complex result may require host fallback,
        // even when its input starts on a device.
        assert_eq!(dynamic.outputs[0].residency, ResidencyFact::Unknown);
        assert_eq!(
            dynamic.outputs[0].certainty,
            CertaintyFact::Dynamic(DynamicReason::RuntimeValue)
        );

        let character = infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![ValueFact::scalar(ValueKindFact::Character)],
                literals: LiteralContext::new(vec![LiteralValue::Character("A".into())]),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        );
        assert!(character.diagnostics.is_empty());
        assert_eq!(
            character.outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Complex
            })
        );
    }
}

#[test]
fn inverse_hyperbolic_cosine_tracks_exact_domain_shape_and_residency() {
    use runmat_types::{
        CallRequest, CertaintyFact, DimensionFact, DynamicReason, LiteralContext, LiteralValue,
        NumericClass, NumericDomain, NumericFact, OutputSelection, RequestedOutputCount,
        ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
    };

    let entry = builtin_catalog_entry_by_name("acosh").expect("acosh catalog entry");
    assert_eq!(
        entry.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::InverseHyperbolic(
            InverseHyperbolicFunction::Cosine
        ))
    );
    assert_eq!(
        entry.documentation.authority,
        BuiltinDocumentationAuthority::Catalog
    );
    assert_eq!(entry.documentation.examples.len(), 6);
    assert_eq!(
        entry.placement.residency,
        BuiltinResidencyPolicy::PreserveInputs
    );
    assert_eq!(entry.placement.fusion, BuiltinFusionPolicy::Candidate);

    let input = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }));
    let infer_literal = |literal| {
        infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![input.clone()],
                literals: LiteralContext::new(vec![literal]),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        )
    };
    for literal in [
        LiteralValue::Number(1.0),
        LiteralValue::Number(f64::INFINITY),
        LiteralValue::Number(f64::NAN),
    ] {
        let inferred = infer_literal(literal);
        assert!(inferred.diagnostics.is_empty());
        assert_eq!(
            inferred.outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            })
        );
    }
    for literal in [
        LiteralValue::Number(0.5),
        LiteralValue::Number(f64::NEG_INFINITY),
    ] {
        let inferred = infer_literal(literal);
        assert!(inferred.diagnostics.is_empty());
        assert_eq!(
            inferred.outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Complex,
            })
        );
    }

    let mut unknown_real = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Real,
        }),
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(2), DimensionFact::Known(3)],
        },
        StorageFact::Dense,
    );
    unknown_real.residency = ResidencyFact::Device {
        provider: Some("source-provider".into()),
    };
    let dynamic = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![unknown_real.clone()],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert!(dynamic.diagnostics.is_empty());
    assert_eq!(dynamic.outputs[0].kind, ValueKindFact::Unknown);
    assert_eq!(dynamic.outputs[0].shape, unknown_real.shape);
    assert_eq!(dynamic.outputs[0].residency, ResidencyFact::Unknown);
    assert_eq!(
        dynamic.outputs[0].certainty,
        CertaintyFact::Dynamic(DynamicReason::RuntimeValue)
    );

    let logical = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![ValueFact::scalar(ValueKindFact::Logical)],
            literals: LiteralContext::new(vec![LiteralValue::Bool(false)]),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert_eq!(
        logical.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Complex,
        })
    );

    let character = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![ValueFact::proven(
                ValueKindFact::Character,
                ShapeFact::from(vec![Some(1), Some(2)]),
                StorageFact::Dense,
            )],
            literals: LiteralContext::new(vec![LiteralValue::Character("\0A".into())]),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert_eq!(
        character.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Complex,
        })
    );
    assert_eq!(
        character.outputs[0].shape,
        ShapeFact::from(vec![Some(1), Some(2)])
    );

    let sparse = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![ValueFact::proven(
                input.kind,
                ShapeFact::from(vec![Some(2), Some(2)]),
                StorageFact::Sparse,
            )],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert!(sparse
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-INVERSE-HYPERBOLIC-SPARSE"));
}

#[test]
fn inverse_hyperbolic_sine_proves_real_outputs_for_real_inputs() {
    use runmat_types::{
        CallRequest, LiteralContext, NumericClass, NumericDomain, NumericFact, OutputSelection,
        RequestedOutputCount, ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
    };

    let entry = builtin_catalog_entry_by_name("asinh").expect("asinh catalog entry");
    assert_eq!(
        entry.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::InverseHyperbolic(
            InverseHyperbolicFunction::Sine
        ))
    );
    assert_eq!(entry.documentation.examples.len(), 6);
    assert_eq!(entry.placement.fusion, BuiltinFusionPolicy::Candidate);

    for kind in [
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Real,
        }),
        ValueKindFact::Logical,
        ValueKindFact::Character,
    ] {
        let expected_class = if matches!(&kind, ValueKindFact::Numeric(_)) {
            NumericClass::Single
        } else {
            NumericClass::Double
        };
        let mut input = ValueFact::proven(
            kind,
            ShapeFact::from(vec![Some(2), Some(3)]),
            StorageFact::Dense,
        );
        input.residency = ResidencyFact::Device {
            provider: Some("asinh-provider".into()),
        };
        let inferred = infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![input],
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        );
        assert!(inferred.diagnostics.is_empty());
        assert_eq!(
            inferred.outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class: expected_class,
                domain: NumericDomain::Real,
            })
        );
        let expected_residency = if matches!(expected_class, NumericClass::Single) {
            // Floating operands may take a structured host fallback.
            ResidencyFact::Unknown
        } else {
            ResidencyFact::Device {
                provider: Some("asinh-provider".into()),
            }
        };
        assert_eq!(inferred.outputs[0].residency, expected_residency);
    }
}

#[test]
fn inverse_hyperbolic_tangent_tracks_the_exact_closed_unit_interval() {
    use runmat_types::{
        CallRequest, CertaintyFact, DimensionFact, DynamicReason, LiteralContext, LiteralValue,
        NumericClass, NumericDomain, NumericFact, OutputSelection, RequestedOutputCount,
        ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
    };

    let entry = builtin_catalog_entry_by_name("atanh").expect("atanh catalog entry");
    assert_eq!(
        entry.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::InverseHyperbolic(
            InverseHyperbolicFunction::Tangent
        ))
    );
    assert_eq!(entry.documentation.examples.len(), 6);
    assert_eq!(entry.placement.fusion, BuiltinFusionPolicy::Candidate);

    let input = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }));
    let infer_literal = |value| {
        infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![input.clone()],
                literals: LiteralContext::new(vec![LiteralValue::Number(value)]),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        )
    };
    for value in [-1.0, 0.0, 1.0, f64::NAN] {
        assert_eq!(
            infer_literal(value).outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            })
        );
    }
    for value in [
        f64::from_bits(1.0f64.to_bits() + 1),
        f64::from_bits((-1.0f64).to_bits() + 1),
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert_eq!(
            infer_literal(value).outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Complex,
            })
        );
    }

    let mut unknown_real = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Real,
        }),
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(2), DimensionFact::Known(3)],
        },
        StorageFact::Dense,
    );
    unknown_real.residency = ResidencyFact::Device {
        provider: Some("atanh-provider".into()),
    };
    let dynamic = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![unknown_real.clone()],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert_eq!(dynamic.outputs[0].kind, ValueKindFact::Unknown);
    assert_eq!(dynamic.outputs[0].shape, unknown_real.shape);
    assert_eq!(dynamic.outputs[0].residency, ResidencyFact::Unknown);
    assert_eq!(
        dynamic.outputs[0].certainty,
        CertaintyFact::Dynamic(DynamicReason::RuntimeValue)
    );
}

#[test]
fn inverse_tangent_tracks_real_domain_and_typed_like_placement() {
    use runmat_types::{
        CallRequest, LiteralContext, LiteralValue, NumericClass, NumericDomain, NumericFact,
        OutputSelection, RequestedOutputCount, ResidencyFact, ValueFact, ValueKindFact,
    };

    let entry = builtin_catalog_entry_by_name("atan").expect("atan catalog entry");
    assert_eq!(
        entry.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::InverseTrigonometric(
            InverseTrigonometricFunction::Tangent
        ))
    );
    assert_eq!(entry.documentation.examples.len(), 7);
    assert_eq!(entry.placement.fusion, BuiltinFusionPolicy::Candidate);

    let mut real_input = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Single,
        domain: NumericDomain::Real,
    }));
    real_input.residency = ResidencyFact::Device {
        provider: Some("input-provider".into()),
    };
    let real = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![real_input],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert!(real.diagnostics.is_empty());
    assert_eq!(
        real.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Real,
        })
    );
    assert_eq!(real.outputs[0].residency, ResidencyFact::Unknown);

    let mut prototype = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Complex,
    }));
    prototype.residency = ResidencyFact::Host;
    let like = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
                ValueFact::scalar(ValueKindFact::String),
                prototype,
            ],
            literals: LiteralContext::new(vec![
                LiteralValue::Unknown,
                LiteralValue::Keyword("like".into()),
                LiteralValue::Unknown,
            ]),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert!(like.diagnostics.is_empty());
    assert_eq!(
        like.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Complex,
        })
    );
    assert_eq!(like.outputs[0].residency, ResidencyFact::Host);

    let bad_arity = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
                ValueFact::scalar(ValueKindFact::String),
            ],
            literals: LiteralContext::new(vec![
                LiteralValue::Unknown,
                LiteralValue::Keyword("like".into()),
            ]),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert_eq!(bad_arity.diagnostics.len(), 1);
}

#[test]
fn integer_conversion_contracts_preserve_shape_domain_storage_and_residency_with_typed_output() {
    use runmat_types::{
        AliasFact, CallRequest, NumericClass, NumericDomain, NumericFact, OutputSelection,
        RequestedOutputCount, ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
        ViewFact,
    };

    let mut source = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Complex,
        }),
        ShapeFact::from(vec![Some(2), Some(3)]),
        StorageFact::Dense,
    );
    source.residency = ResidencyFact::Device {
        provider: Some("integer-provider".into()),
    };
    for (name, class) in [
        ("int8", NumericClass::Int8),
        ("int16", NumericClass::Int16),
        ("int32", NumericClass::Int32),
        ("int64", NumericClass::Int64),
        ("uint8", NumericClass::UInt8),
        ("uint16", NumericClass::UInt16),
        ("uint32", NumericClass::UInt32),
        ("uint64", NumericClass::UInt64),
    ] {
        let entry = builtin_catalog_entry_by_name(name).expect("integer conversion catalog entry");
        assert_eq!(
            entry.contract.inference_rule,
            BuiltinInferenceRule::Math(MathInferenceRule::NumericConversion(class))
        );
        let converted = infer_catalog_call(
            entry,
            &CallRequest {
                arguments: vec![source.clone()],
                literals: runmat_types::LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::One),
            },
        );

        assert!(converted.diagnostics.is_empty(), "{name}");
        assert_eq!(
            converted.outputs[0].kind,
            ValueKindFact::Numeric(NumericFact {
                class,
                domain: NumericDomain::Complex,
            }),
            "{name}"
        );
        assert_eq!(converted.outputs[0].shape, source.shape, "{name}");
        assert_eq!(converted.outputs[0].storage, StorageFact::Dense, "{name}");
        assert_eq!(converted.outputs[0].residency, source.residency, "{name}");
        assert_eq!(converted.outputs[0].view, ViewFact::Materialized, "{name}");
        assert_eq!(converted.outputs[0].alias, AliasFact::Unique, "{name}");
    }

    let entry = builtin_catalog_entry_by_name("uint16").expect("uint16 catalog entry");
    let real_sparse = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Real,
        }),
        source.shape.clone(),
        StorageFact::Sparse,
    );
    let sparse_conversion = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![real_sparse.clone()],
            literals: runmat_types::LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert!(sparse_conversion.diagnostics.is_empty());
    assert_eq!(sparse_conversion.outputs[0].shape, real_sparse.shape);
    assert_eq!(sparse_conversion.outputs[0].storage, StorageFact::Sparse);

    let complex_sparse = ValueFact::proven(
        source.kind.clone(),
        source.shape.clone(),
        StorageFact::Sparse,
    );
    let unsupported = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![complex_sparse],
            literals: runmat_types::LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert!(unsupported
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-INTEGER-CONVERSION-COMPLEX-SPARSE"));

    let invalid = infer_catalog_call(
        entry,
        &CallRequest {
            arguments: vec![ValueFact::scalar(ValueKindFact::String)],
            literals: runmat_types::LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert_eq!(
        invalid.outputs[0].kind,
        ValueKindFact::Unknown,
        "unsupported input must not be assigned a numeric class"
    );
    assert!(invalid
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-TYPE-NUMERIC-CONVERSION"));
}

#[test]
fn gather_contract_maps_corresponding_outputs_to_host_and_checks_output_count() {
    use runmat_types::{
        CallRequest, OutputSelection, RequestedOutputCount, ResidencyFact, ValueFact, ValueKindFact,
    };
    let mut first = ValueFact::scalar(ValueKindFact::Logical);
    first.residency = ResidencyFact::Device {
        provider: Some("gpu-a".into()),
    };
    let mut second = ValueFact::scalar(ValueKindFact::String);
    second.residency = ResidencyFact::Device {
        provider: Some("gpu-b".into()),
    };
    let request = CallRequest {
        arguments: vec![first.clone(), second.clone()],
        literals: runmat_types::LiteralContext::default(),
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(2)),
    };
    let inference = infer_catalog_call(
        builtin_catalog_entry_by_name("gather").expect("gather entry"),
        &request,
    );
    assert!(inference.diagnostics.is_empty());
    assert_eq!(inference.outputs.len(), 2);
    assert_eq!(inference.outputs[0].kind, first.kind);
    assert_eq!(inference.outputs[1].kind, second.kind);
    assert!(inference
        .outputs
        .iter()
        .all(|fact| fact.residency == ResidencyFact::Host));

    let bad_request = CallRequest {
        outputs: OutputSelection::new(RequestedOutputCount::One),
        ..request
    };
    let bad = infer_catalog_call(
        builtin_catalog_entry_by_name("gather").expect("gather entry"),
        &bad_request,
    );
    assert!(bad
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-GATHER-OUTPUTS"));
}

#[test]
fn struct_contract_tracks_literal_field_names_and_value_facts() {
    use runmat_types::{
        CallRequest, LiteralContext, LiteralValue, OutputSelection, RequestedOutputCount,
        ValueFact, ValueKindFact,
    };
    let field_name = ValueFact::scalar(ValueKindFact::String);
    let value = ValueFact::scalar(ValueKindFact::Logical);
    let request = CallRequest {
        arguments: vec![field_name, value.clone()],
        literals: LiteralContext::new(vec![
            LiteralValue::String("Flag".into()),
            LiteralValue::Unknown,
        ]),
        outputs: OutputSelection::new(RequestedOutputCount::One),
    };
    let inference = infer_catalog_call(
        builtin_catalog_entry_by_name("struct").expect("struct entry"),
        &request,
    );
    assert!(inference.diagnostics.is_empty());
    let ValueKindFact::Struct(fact) = &inference.outputs[0].kind else {
        panic!("expected struct fact")
    };
    assert!(fact.fields_complete);
    assert_eq!(fact.fields.get("Flag"), Some(&value));
}

#[test]
fn feval_contract_preserves_known_callable_outputs_and_dynamic_effects() {
    use runmat_types::{
        CallRequest, CallableFact, EffectKind, LiteralContext, OutputSelection,
        RequestedOutputCount, ValueFact, ValueKindFact,
    };
    assert_eq!(
        builtin_catalog_entry_by_name("feval")
            .expect("feval entry")
            .link
            .execution_stack,
        runmat_types::ExecutionStackRequirement::Process
    );
    let first_output = ValueFact::scalar(ValueKindFact::Logical);
    let second_output = ValueFact::scalar(ValueKindFact::String);
    let callable = ValueFact::scalar(ValueKindFact::Callable(CallableFact {
        identity: None,
        capabilities: Default::default(),
        parameters: Vec::new(),
        parameters_complete: false,
        outputs: vec![first_output.clone(), second_output.clone()],
        outputs_complete: true,
        variadic_inputs: true,
        variadic_outputs: false,
        captures: Vec::new(),
        captures_complete: true,
    }));
    let request = CallRequest {
        arguments: vec![callable],
        literals: LiteralContext::default(),
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(2)),
    };
    let inference = infer_catalog_call(
        builtin_catalog_entry_by_name("feval").expect("feval entry"),
        &request,
    );
    assert!(inference.diagnostics.is_empty());
    assert_eq!(inference.outputs, vec![first_output, second_output]);
    assert!(inference.effects.0.contains(&EffectKind::HostCallback));
    assert!(inference.effects.0.contains(&EffectKind::MaySuspend));
    assert!(inference.effects.0.contains(&EffectKind::MayThrow));
    assert!(inference.effects.0.contains(&EffectKind::Unknown));
    assert!(inference.capabilities.0.is_empty());

    let partially_known_callable = ValueFact::scalar(ValueKindFact::Callable(CallableFact {
        identity: None,
        capabilities: Default::default(),
        parameters: Vec::new(),
        parameters_complete: false,
        outputs: vec![ValueFact::scalar(ValueKindFact::Character)],
        outputs_complete: false,
        variadic_inputs: true,
        variadic_outputs: false,
        captures: Vec::new(),
        captures_complete: false,
    }));
    let dynamic = infer_catalog_call(
        builtin_catalog_entry_by_name("feval").expect("feval entry"),
        &CallRequest {
            arguments: vec![partially_known_callable],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(3)),
        },
    );
    assert!(dynamic.diagnostics.is_empty());
    assert_eq!(dynamic.outputs[0].kind, ValueKindFact::Character);
    assert!(dynamic.outputs[1..]
        .iter()
        .all(|output| output.kind == ValueKindFact::Unknown));

    let missing_target = infer_catalog_call(
        builtin_catalog_entry_by_name("feval").expect("feval entry"),
        &CallRequest {
            arguments: Vec::new(),
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert!(missing_target
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-FEVAL-ARITY"));
}

#[test]
fn root_contracts_distinguish_principal_promotion_from_real_domain_validation() {
    use runmat_types::{
        CallRequest, CertaintyFact, DynamicReason, LiteralContext, LiteralValue, NumericClass,
        NumericDomain, NumericFact, OutputSelection, RequestedOutputCount, ShapeFact, StorageFact,
        ValueFact, ValueKindFact,
    };

    let request = |input, literal| CallRequest {
        arguments: vec![input],
        literals: LiteralContext::new(vec![literal]),
        outputs: OutputSelection::new(RequestedOutputCount::One),
    };
    let sqrt = builtin_catalog_entry_by_name("sqrt").expect("sqrt entry");
    let realsqrt = builtin_catalog_entry_by_name("realsqrt").expect("realsqrt entry");
    assert_eq!(
        sqrt.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::Root(RootKind::Principal))
    );
    assert_eq!(
        realsqrt.contract.inference_rule,
        BuiltinInferenceRule::Math(MathInferenceRule::Root(RootKind::RealOnly))
    );
    assert_eq!(sqrt.placement.fusion, BuiltinFusionPolicy::Never);
    assert_eq!(realsqrt.placement.fusion, BuiltinFusionPolicy::Never);

    let single = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(2), Some(3)]),
        StorageFact::Dense,
    );
    let promoted = infer_catalog_call(sqrt, &request(single.clone(), LiteralValue::Number(-4.0)));
    assert!(promoted.diagnostics.is_empty());
    assert_eq!(
        promoted.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Complex,
        })
    );
    assert_eq!(promoted.outputs[0].shape, single.shape);

    let dynamic = infer_catalog_call(sqrt, &request(single.clone(), LiteralValue::Unknown));
    assert_eq!(dynamic.outputs[0].kind, ValueKindFact::Unknown);
    assert_eq!(dynamic.outputs[0].shape, single.shape);
    assert_eq!(
        dynamic.outputs[0].certainty,
        CertaintyFact::Dynamic(DynamicReason::RuntimeValue)
    );

    let invalid_domain = infer_catalog_call(realsqrt, &request(single, LiteralValue::Number(-4.0)));
    assert!(invalid_domain
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-REALSQRT-DOMAIN"));

    let symbolic = ValueFact::scalar(ValueKindFact::Symbolic);
    let symbolic_root = infer_catalog_call(sqrt, &request(symbolic.clone(), LiteralValue::Unknown));
    assert!(symbolic_root.diagnostics.is_empty());
    assert_eq!(symbolic_root.outputs[0], symbolic);
}

#[test]
fn root_contracts_preserve_only_supported_storage_and_classes() {
    use runmat_types::{
        CallRequest, LiteralContext, LiteralValue, NumericClass, NumericDomain, NumericFact,
        OutputSelection, RequestedOutputCount, ResidencyFact, ShapeFact, StorageFact, ValueFact,
        ValueKindFact,
    };

    let request = |input| CallRequest {
        arguments: vec![input],
        literals: LiteralContext::new(vec![LiteralValue::Unknown]),
        outputs: OutputSelection::new(RequestedOutputCount::One),
    };
    let sqrt = builtin_catalog_entry_by_name("sqrt").expect("sqrt entry");
    let realsqrt = builtin_catalog_entry_by_name("realsqrt").expect("realsqrt entry");
    let mut sparse_single = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(4), Some(2)]),
        StorageFact::Sparse,
    );
    sparse_single.residency = ResidencyFact::Device {
        provider: Some("sparse-provider".into()),
    };
    let preserved = infer_catalog_call(realsqrt, &request(sparse_single.clone()));
    assert!(preserved.diagnostics.is_empty());
    assert_eq!(preserved.outputs[0].kind, sparse_single.kind);
    assert_eq!(preserved.outputs[0].shape, sparse_single.shape);
    assert_eq!(preserved.outputs[0].storage, StorageFact::Sparse);
    assert_eq!(preserved.outputs[0].residency, ResidencyFact::Host);

    let sparse_principal = infer_catalog_call(sqrt, &request(sparse_single));
    assert!(sparse_principal.diagnostics.is_empty());
    assert_eq!(sparse_principal.outputs[0].storage, StorageFact::Sparse);
    assert_eq!(sparse_principal.outputs[0].residency, ResidencyFact::Host);

    let integer_real = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::UInt16,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(1), Some(4)]),
        StorageFact::Dense,
    );
    let integer_sqrt = infer_catalog_call(sqrt, &request(integer_real.clone()));
    assert_eq!(
        integer_sqrt.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })
    );
    let integer_realsqrt = infer_catalog_call(realsqrt, &request(integer_real));
    assert!(integer_realsqrt
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "RM-CATALOG-REALSQRT-INPUT"));

    let mut resident = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }));
    resident.residency = ResidencyFact::Device {
        provider: Some("root-provider".into()),
    };
    let resident_result = infer_catalog_call(
        realsqrt,
        &CallRequest {
            arguments: vec![resident],
            literals: LiteralContext::new(vec![LiteralValue::Number(4.0)]),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    );
    assert_eq!(resident_result.outputs[0].residency, ResidencyFact::Unknown);
}

#[path = "tests/partial_dimensions.rs"]
mod partial_dimensions;
