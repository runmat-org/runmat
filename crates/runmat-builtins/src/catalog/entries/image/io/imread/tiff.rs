use super::*;
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use runmat_types::*;

const HANDLE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "t",
    description: "Open TIFF image handle.",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
};
const ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TIFF.INVALID",
    identifier: Some("RunMat:Tiff:InvalidArgument"),
    when: "The mode, image or handle is invalid.",
    message: "Expected a readable TIFF image or open handle.",
};
const EXAMPLES: &[crate::BuiltinExample] = &[crate::BuiltinExample::checked(
    "Read a grayscale image",
    "x = uint8([1 3;2 4]); imwrite(x,'example.tif'); t = Tiff('example.tif','r'); y = read(t); close(t);",
    "assert(isequal(y,x));",
    crate::BuiltinExampleHarness::NativeFilesystem,
)];

const fn entry(
    name: &'static str,
    descriptor: &'static BuiltinDescriptor,
    summary: &'static str,
    open: bool,
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        identity: BuiltinCatalogIdentity { name },
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        descriptor,
        contract: BuiltinContractDeclaration {
            purity: BuiltinPurity::Impure,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
            capabilities: if open {
                &[CapabilityRequirement::Filesystem]
            } else {
                &[]
            },
            async_behavior: if open {
                BuiltinAsyncBehavior::MaySuspend
            } else {
                BuiltinAsyncBehavior::NeverSuspends
            },
            effects: if open {
                &[
                    EffectKind::FilesystemRead,
                    EffectKind::MaySuspend,
                    EffectKind::MayThrow,
                ]
            } else {
                &[EffectKind::MayThrow]
            },
            ..IMREAD_CATALOG_ENTRY.contract
        },
        documentation: BuiltinDocumentation {
            authority: BuiltinDocumentationAuthority::Catalog,
            title: Some(name),
            keywords: &["TIFF", "image", "pixels"],
            examples: EXAMPLES,
            summary,
            description: concat!(
"Tiff(filename,'r') loads the first grayscale or RGB image from a local TIFF file. ",
"Call read(t) to get its pixels and close(t) to release them for all copies of the handle. ",
"Writing, extra channels and directory navigation are unavailable."
),
            status: Some(BuiltinDocumentationStatus::Partial),
            ..BuiltinDocumentation::EMPTY
        },
        ..IMREAD_CATALOG_ENTRY
    }
}
pub(super) const OPEN: BuiltinCatalogEntry = entry(
    "Tiff",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "t = Tiff(filename,mode)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "filename",
                    description: "Local TIFF file.",
                    ty: BuiltinParamType::StringScalar,
                    ..HANDLE
                },
                BuiltinParamDescriptor {
                    name: "mode",
                    description: "Read mode ('r').",
                    ty: BuiltinParamType::StringScalar,
                    arity: BuiltinParamArity::Optional,
                    ..HANDLE
                },
            ],
            outputs: &[HANDLE],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[ERROR],
    },
    "Open a local TIFF image for reading.",
    true,
);
pub(super) const READ: BuiltinCatalogEntry = entry(
    "Tiff.read",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "pixels = read(t)",
            inputs: &[HANDLE],
            outputs: &[BuiltinParamDescriptor {
                name: "pixels",
                description: "Image samples in row, column, channel order.",
                ..HANDLE
            }],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::MethodOnly,
        errors: &[ERROR],
    },
    "Read the image samples.",
    false,
);
pub(super) const CLOSE: BuiltinCatalogEntry = entry(
    "Tiff.close",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "close(t)",
            inputs: &[HANDLE],
            outputs: &[],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::MethodOnly,
        errors: &[ERROR],
    },
    "Release the image.",
    false,
);
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let open = entry.identity.name == "Tiff";
    if !(1..=if open { 2 } else { 1 }).contains(&request.arguments.len()) {
        diagnostics.push(argument_error(
            "RM-TIFF-ARITY",
            "Supply a filename and optional mode, or one image handle for a method.",
            0,
        ));
    }
    if open
        && request
            .literals
            .literal_string_at(1)
            .is_some_and(|s| s != "r")
    {
        diagnostics.push(argument_error(
            "RM-TIFF-MODE",
            "Only read mode is supported.",
            1,
        ));
    }
    let outputs = match entry.identity.name {
        "Tiff" => vec![ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(StaticClassIdentity::new("Tiff").owned()),
                properties: Default::default(),
                properties_complete: true,
                handle_semantics: Some(true),
            }),
            ShapeFact::Scalar,
            StorageFact::Opaque,
        )],
        "Tiff.read" => vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
        _ => vec![],
    };
    finish_fixed_outputs(entry, request, outputs, diagnostics)
}
