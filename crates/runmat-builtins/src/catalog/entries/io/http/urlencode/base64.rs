use super::*;
use crate::catalog::inference::{argument_error, finish_fixed, known_invalid_text_scalar};
use runmat_types::*;

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let encode = entry.identity.name == "matlab.net.base64encode";
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1 {
        diagnostics.push(argument_error(
            "RM-CATALOG-BASE64-ARITY",
            "Base64 conversion requires one input",
            0,
        ));
    }
    if let Some(arg) = request.arguments.first() {
        let valid = match arg.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::Character | ValueKindFact::String => !known_invalid_text_scalar(arg),
            ValueKindFact::Numeric(_) => encode,
            _ => false,
        };
        if !valid
            || matches!(
                arg.residency,
                ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
            )
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-BASE64-INPUT",
                if encode {
                    "Expected host text or a numeric byte vector"
                } else {
                    "Expected host text"
                },
                0,
            ));
        }
    }
    let output = if encode {
        ValueFact::scalar(ValueKindFact::String)
    } else {
        ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::UInt8,
                domain: NumericDomain::Real,
            }),
            ShapeFact::from(vec![Some(1), None]),
            StorageFact::Dense,
        )
    };
    finish_fixed(entry, request, output, diagnostics)
}

const fn signature(
    label: &'static str,
    inputs: &'static [BuiltinParamDescriptor],
    outputs: &'static [BuiltinParamDescriptor],
) -> BuiltinSignatureDescriptor {
    BuiltinSignatureDescriptor {
        label,
        inputs,
        outputs,
    }
}
const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
    }
}
const INPUT: BuiltinParamDescriptor = param(
    "data",
    "A real numeric vector of byte values, a string scalar or a character vector.",
);
const TEXT: BuiltinParamDescriptor = param(
    "text",
    "Base64 text as a string scalar or character vector.",
);
const ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor {
        code: "RM.BASE64.INPUT",
        identifier: Some("RunMat:base64:InvalidInput"),
        when: "The input has an invalid shape, type or byte value.",
        message: "Invalid Base64 conversion input",
    },
    BuiltinErrorDescriptor {
        code: "RM.BASE64.OUTPUTS",
        identifier: Some("RunMat:base64:TooManyOutputs"),
        when: "More than one output was requested.",
        message: "Expected at most one output",
    },
];
const fn entry(
    name: &'static str,
    slug: &'static str,
    summary: &'static str,
    description: &'static str,
    descriptor: &'static BuiltinDescriptor,
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry{
        identity:BuiltinCatalogIdentity{name},
        descriptor,
        contract:BuiltinContractDeclaration{
            compatibility:BuiltinCompatibility::Matlab,
            inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
            ..URLENCODE_CATALOG_ENTRY.contract
        },
        integer_audit:Some(&BuiltinIntegerAuditDescriptor{kind:BuiltinIntegerAuditKind::NotApplicable,canonical_builtin:None,notes:"Base64 converts bytes and text without integer arithmetic. Decoding produces a uint8 row."}),
        documentation:BuiltinDocumentation{
            authority:BuiltinDocumentationAuthority::Catalog,title:Some(name),slug:Some(slug),summary,description,
            keywords:&["base64","bytes","encoding"],related:&["unicode2native","native2unicode"],
            examples:&[BuiltinExample{
                id:"binary-round-trip",title:"Round-trip binary data",
                program:"bytes = uint8([0 1 255]);\nencoded = matlab.net.base64encode(bytes);\nresult = matlab.net.base64decode(encoded);",
                display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,
                harness:BuiltinExampleHarness::Portable,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,
                verification:BuiltinExampleVerification::Assertions{source:"assert(encoded == \"AAH/\"); assert(isequal(result,bytes));"},
            }],
            evidence:BuiltinDocumentationEvidence{
                implementation:&[BuiltinDocumentationLink{label:"Base64 conversion",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/http/compat.rs")}],
                verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::UnitTest,label:"Binary and text conversion",location:"builtins::io::http::compat::tests::base64_byte_and_text_conversion"}],notes:&[]
            },
            status:Some(BuiltinDocumentationStatus::Partial),
            ..BuiltinDocumentation::EMPTY
        },
        ..URLENCODE_CATALOG_ENTRY
    }
}
pub const BASE64ENCODE_CATALOG_ENTRY:BuiltinCatalogEntry=entry("matlab.net.base64encode","matlab-net-base64encode","Encode bytes or text as a Base64 string.","RunMat encodes text as UTF-8. Use unicode2native first to select a different encoding. Numeric input must contain whole byte values from 0 through 255.", &BuiltinDescriptor{
    signatures:&[signature("encoded = matlab.net.base64encode(data)",&[INPUT],&[param("encoded","A padded Base64 string scalar.")])],
    errors:ERRORS,output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public
});
pub const BASE64DECODE_CATALOG_ENTRY:BuiltinCatalogEntry=entry("matlab.net.base64decode","matlab-net-base64decode","Decode Base64 text into a uint8 row.","RunMat skips characters outside the Base64 alphabet and stops at the first padding sign. Use native2unicode to interpret decoded bytes as text.", &BuiltinDescriptor{
    signatures:&[signature("bytes = matlab.net.base64decode(text)",&[TEXT],&[param("bytes","A row of decoded uint8 values.")])],
    errors:ERRORS,output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public
});
