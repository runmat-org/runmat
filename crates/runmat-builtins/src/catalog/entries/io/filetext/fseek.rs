use crate::catalog::inference::argument_error;
use crate::*;
use runmat_types::*;

pub const FSEEK_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "fseek" },
    category: "io/filetext",
    documentation: DOCUMENTATION,
    descriptor: &FSEEK_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::Filesystem,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::EnvironmentWrite,
            EffectKind::FilesystemRead,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[CapabilityRequirement::Filesystem],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::GatherToHost,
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
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};

const FSEEK_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "status = fseek(fileID, offset, origin)",
        inputs: &[
            BuiltinParamDescriptor {
                name: "fileID",
                ty: BuiltinParamType::NumericScalar,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Open file identifier.",
            },
            BuiltinParamDescriptor {
                name: "offset",
                ty: BuiltinParamType::NumericScalar,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Signed integer byte offset.",
            },
            BuiltinParamDescriptor {
                name: "origin",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Beginning, current position or end.",
            },
        ],
        outputs: &[BuiltinParamDescriptor {
            name: "status",
            ty: BuiltinParamType::NumericScalar,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Zero for success and -1 for failure.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.FSEEK.INVALID_INPUT",
        identifier: Some("RunMat:fseek:InvalidInput"),
        when: "Invalid identifier, offset or origin.",
        message: "fseek: invalid input",
    }],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut contract = CallContract::fixed(vec![ValueFact::scalar(ValueKindFact::Numeric(
        NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        },
    ))]);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);

    let tell = entry.identity.name == "ftell";
    let expected = if tell { 1 } else { 3 };
    if tell && request.arguments.len() != 1 {
        result.diagnostics.push(argument_error(
            "RM-CATALOG-FTELL-ARITY",
            "ftell requires one file identifier",
            0,
        ));
    } else if !tell && request.arguments.len() != 3 {
        result.diagnostics.push(argument_error(
            "RM-CATALOG-FSEEK-ARITY",
            "fseek requires a file identifier, offset and origin",
            0,
        ));
    }
    for (pos, arg) in request.arguments.iter().take(expected).enumerate() {
        let invalid = match &arg.kind {
            ValueKindFact::Unknown => false,
            ValueKindFact::Character if pos == 2 => false,
            ValueKindFact::String if pos == 2 => arg.shape.is_definitely_nonscalar(),
            ValueKindFact::Numeric(n) => {
                arg.shape.is_definitely_nonscalar()
                    || n.class != NumericClass::Double
                    || n.domain == NumericDomain::Complex
            }
            _ => true,
        };
        if invalid {
            result.diagnostics.push(argument_error(
                if tell {
                    "RM-CATALOG-FTELL-INPUT"
                } else {
                    "RM-CATALOG-FSEEK-INPUT"
                },
                if tell {
                    "Expected a scalar double file identifier"
                } else {
                    "Expected a real scalar or a text origin"
                },
                pos,
            ));
        }
    }
    result
}

const DOCUMENTATION:BuiltinDocumentation=BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("fseek"),slug:Some("fseek"),summary:"Move an open file cursor by a signed number of bytes.",
 description:"Use fseek(fileID, offset, origin) before the next read or write. A successful seek clears the end-of-file flag and returns 0. A failed seek returns -1.",
 keywords:&["file","seek","offset"],related:&["fopen","frewind","feof","fread"],
 sections:&[BuiltinDocumentationSection{heading:"Origins",paragraphs:&["Use 'bof' or -1 for the beginning, 'cof' or 0 for the current position and 'eof' or 1 for the end. Negative offsets move toward the beginning."]}],
 examples:&[
        BuiltinExample {
            id: "binary-seek", title: "Move back four bytes from the current position",
            program: "fid = fopen('payload.bin', 'rb');\nassert(fid >= 3);\nfirst = fread(fid, 4, 'uint8');\nassert(fseek(fid,-4,'cof') == 0);\nsecond = fread(fid, 4, 'uint8');\nfclose(fid);\nfirst\nsecond",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::NativeFilesystem,
            fixture: BuiltinExampleFixture::Filesystem(BuiltinFilesystemFixture {
                id: BuiltinExampleFixtureId { local_name: "binary" },
                root: BuiltinFilesystemRoot::IsolatedWorkspace,
                entries: &[BuiltinFilesystemEntry::File { relative_path: "payload.bin", content: BuiltinFixtureContent::Bytes(&[1, 2, 3, 4, 5, 6]) }],
            }),
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(first, second)); assert(isequal(first(:), [1;2;3;4]));" },
        },
 ],
 example_exemption:None, faqs:&[],links:&[BuiltinDocumentationLink{label:"frewind",target:BuiltinDocumentationLinkTarget::Builtin("frewind")}],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Seek implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/filetext/fseek.rs") }, BuiltinDocumentationLink { label: "Shared handle registry", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/filetext/registry.rs") }],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Seek and EOF reset", location: "builtins::io::filetext::frewind::tests::frewind_rewinds_to_beginning" }],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Stable),
};

pub const FTELL_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "ftell" },
    contract: BuiltinContractDeclaration {
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::FilesystemRead,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        ..FSEEK_CATALOG_ENTRY.contract
    },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "position = ftell(fileID)",
            inputs: &[BuiltinParamDescriptor {
                name: "fileID",
                ty: BuiltinParamType::NumericScalar,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Open file identifier.",
            }],
            outputs: &[BuiltinParamDescriptor {
                name: "position",
                ty: BuiltinParamType::NumericScalar,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Byte offset from the beginning, or -1 if unavailable.",
            }],
        }],
        errors: &[BuiltinErrorDescriptor {
            code: "RM.FTELL.INVALID_INPUT",
            identifier: Some("RunMat:ftell:InvalidInput"),
            when: "Invalid or closed file identifier.",
            message: "ftell: expected an open file identifier",
        }],
        ..FSEEK_DESCRIPTOR
    },
    documentation: BuiltinDocumentation {
        title: Some("ftell"),
        slug: Some("ftell"),
        summary: "Read the byte position of an open file.",
        description: "Offsets start at zero. A stream without a position returns -1.",
        sections: &[BuiltinDocumentationSection {
            heading: "Position",
            paragraphs: &["Use fseek with 'bof' to return to this position."],
        }],
        keywords: &["file", "position", "offset"],
        related: &["fopen", "fseek", "frewind", "feof", "fread"],
        examples: &[BuiltinExample {
            id: "binary-position",
            title: "Read four bytes and check the position",
            program: concat!(
                "fid = fopen('payload.bin','rb');\n",
                "first = fread(fid,4,'uint8');\n",
                "position = ftell(fid);\nfclose(fid);"
            ),
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(position == 4);",
            },
            ..DOCUMENTATION.examples[0]
        }],
        ..DOCUMENTATION
    },
    ..FSEEK_CATALOG_ENTRY
};
