use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::*;
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let signature = &entry.descriptor.signatures[0];
    let minimum = signature
        .inputs
        .iter()
        .filter(|p| matches!(p.arity, BuiltinParamArity::Required))
        .count();
    let variadic = signature
        .inputs
        .last()
        .is_some_and(|p| matches!(p.arity, BuiltinParamArity::Variadic));
    if request.arguments.len() < minimum
        || (!variadic && request.arguments.len() > signature.inputs.len())
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-HTTP-MESSAGE",
            "Incorrect number of HTTP message arguments",
            0,
        ));
    }
    let class = if entry.identity.name == "matlab.net.http.RequestMessage.send" {
        "matlab.net.http.ResponseMessage"
    } else {
        entry.identity.name
    };
    let output = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(StaticClassIdentity::new(class).owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, output, diagnostics)
}
const fn param(
    name: &'static str,
    description: &'static str,
    arity: BuiltinParamArity,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::Any,
        arity,
        default: None,
    }
}
const ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor {
        code: "RM.HTTP.MESSAGE",
        identifier: Some("RunMat:http:InvalidMessage"),
        when: "An HTTP method, header, body or URI is invalid.",
        message: "Invalid HTTP message",
    },
    BuiltinErrorDescriptor {
        code: "RM.HTTP.OUTPUTS",
        identifier: Some("RunMat:http:TooManyOutputs"),
        when: "More than one result was requested.",
        message: "Expected at most one output",
    },
];
use BuiltinParamArity::{Optional, Required};
const HTTP_DESCRIPTION:&str="Use a text HTTP method, an optional scalar HeaderField and a text or byte-vector MessageBody. Pass an absolute HTTP or HTTPS URL to send. RunMat returns a numeric StatusCode and converts JSON, text and binary response bodies into Body.Data. Multiple headers, streaming providers and additional send outputs are unavailable.";
macro_rules! message {
    ($id:ident,$name:literal,$examples:expr,$summary:literal,$description:expr,$base:ident,$label:literal,[$($arg:expr),*])=>{
        pub const $id:BuiltinCatalogEntry=BuiltinCatalogEntry{
            identity:BuiltinCatalogIdentity{name:$name},
            provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
            descriptor:&BuiltinDescriptor{signatures:&[BuiltinSignatureDescriptor{label:$label,inputs:&[$($arg),*],outputs:&[param("result","An HTTP value object.",Required)]}],errors:ERRORS,output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public},
            contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),compatibility:BuiltinCompatibility::Matlab,..$base.contract},
            integer_audit:Some(&BuiltinIntegerAuditDescriptor{kind:BuiltinIntegerAuditKind::NotApplicable,canonical_builtin:None,notes:"HTTP objects exchange text and byte payloads."}),
            extensions:&[],integer_capabilities:&[],
            documentation:BuiltinDocumentation{
                authority:BuiltinDocumentationAuthority::Catalog,title:Some($name),keywords: &["HTTP","request"],examples: $examples,summary:$summary,
                description:$description,
                status:Some(BuiltinDocumentationStatus::Partial),
                ..BuiltinDocumentation::EMPTY},
            ..$base
        };
    }
}
message!(
    HTTP_REQUEST_CATALOG_ENTRY,
    "matlab.net.http.RequestMessage",
    &[crate::BuiltinExample::checked(
        "Create a GET request",
        "r = matlab.net.http.RequestMessage('GET');",
        "assert(isa(r,'matlab.net.http.RequestMessage'));",
        crate::BuiltinExampleHarness::Native
    )],
    "Construct an HTTP request without sending it.",
    HTTP_DESCRIPTION,
    URLENCODE_CATALOG_ENTRY,
    "request = matlab.net.http.RequestMessage(method,header,body)",
    [
        param(
            "method",
            "GET by default, POST, PUT, DELETE or PATCH.",
            Optional
        ),
        param("header", "A HeaderField or [].", Optional),
        param("body", "A MessageBody or its data.", Optional)
    ]
);
message!(
    HTTP_FIELD_CATALOG_ENTRY,
    "matlab.net.http.HeaderField",
    &[crate::BuiltinExample::checked(
        "Set the accepted media type",
        "h = matlab.net.http.HeaderField('Accept','application/json');",
        "assert(isa(h,'matlab.net.http.HeaderField'));",
        crate::BuiltinExampleHarness::Native
    )],
    "Create a single HTTP header.",
    HTTP_DESCRIPTION,
    URLENCODE_CATALOG_ENTRY,
    "header = matlab.net.http.HeaderField(name,value)",
    [
        param("name", "Header name.", Required),
        param("value", "Header value.", Required)
    ]
);
message!(
    HTTP_BODY_CATALOG_ENTRY,
    "matlab.net.http.MessageBody",
    &[crate::BuiltinExample::checked(
        "Wrap text in a message body",
        "b = matlab.net.http.MessageBody('hello');",
        "assert(isa(b,'matlab.net.http.MessageBody'));",
        crate::BuiltinExampleHarness::Native
    )],
    "Wrap the payload of an HTTP message.",
    HTTP_DESCRIPTION,
    URLENCODE_CATALOG_ENTRY,
    "body = matlab.net.http.MessageBody(data)",
    [param("data", "Text or byte values.", Optional)]
);
message!(
    HTTP_SEND_CATALOG_ENTRY,
    "matlab.net.http.RequestMessage.send",
    &[crate::BuiltinExample::checked("Reject an invalid destination","r = matlab.net.http.RequestMessage('GET'); rejected = false; try; send(r,'://'); catch; rejected = true; end","assert(rejected);",crate::BuiltinExampleHarness::Native)],
    "Send a request and return a response message.",
    HTTP_DESCRIPTION,
    WEBWRITE_CATALOG_ENTRY,
    "response = send(request,uri)",
    [
        param("request", "The HTTP request.", Required),
        param("uri", "An absolute HTTP or HTTPS URL.", Required)
    ]
);

message!(
    HTTP_URI_CATALOG_ENTRY,
    "matlab.net.URI",
    &[crate::BuiltinExample::checked("Read an encoded URI","u = matlab.net.URI('https://example.org/items');","assert(strcmp(u.EncodedURI,'https://example.org/items'));",crate::BuiltinExampleHarness::Native)],
    "Build a URI and encode query values for an HTTP request.",
    "Construct a URI from a destination, optional scalar name and value pairs, and an optional trailing literal flag for pre-encoded text. Read EncodedURI or pass the object to send. Property assignment and QueryParameter objects are unavailable.",
    URLENCODE_CATALOG_ENTRY,
    "uri = matlab.net.URI(destination,Name,Value,...)",
    [param("destination","URI text or another URI.",Optional),param("options","Query pairs and optional literal flag.",BuiltinParamArity::Variadic)]
);
