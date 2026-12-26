//! HTTP value objects. Construction is local. Only send enters the host HTTP service.
use super::*;
use crate::class_registry::{ClassRegistration, RuntimeClass, RuntimeMethod, RuntimeProperty};
use runmat_types::{MemberAccess, StaticClassIdentity as Class, StaticMethodName};
use runmat_value::{ObjectInstance, Tensor, UnboundedObjectBuilder};

const URI: Class = Class::new("matlab.net.URI");
static URI_REG: ClassRegistration = ClassRegistration::new(URI);
const REQUEST: Class = Class::new("matlab.net.http.RequestMessage");
const RESPONSE: Class = Class::new("matlab.net.http.ResponseMessage");
const BODY: Class = Class::new("matlab.net.http.MessageBody");
const FIELD: Class = Class::new("matlab.net.http.HeaderField");
static REQUEST_REG: ClassRegistration = ClassRegistration::new(REQUEST);
static RESPONSE_REG: ClassRegistration = ClassRegistration::new(RESPONSE);
static BODY_REG: ClassRegistration = ClassRegistration::new(BODY);
static FIELD_REG: ClassRegistration = ClassRegistration::new(FIELD);

fn object<const N: usize>(
    class: Class,
    registration: &ClassRegistration,
    fields: [(&'static str, Value); N],
) -> Value {
    registration.ensure(|| {
        let mut properties = std::collections::HashMap::new();
        for &(name, _) in &fields {
            properties.insert(
                name.into(),
                RuntimeProperty {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_constant: false,
                    is_dependent: false,
                    get_access: MemberAccess::Public,
                    set_access: if class == URI || class == RESPONSE || name == "Completed" {
                        MemberAccess::Private
                    } else {
                        MemberAccess::Public
                    },
                    default_value: None,
                },
            );
        }
        let mut methods = std::collections::HashMap::new();
        if class == REQUEST {
            let name = StaticMethodName::new("send");
            methods.insert(
                name.into(),
                RuntimeMethod {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_abstract: false,
                    is_sealed: true,
                    access: MemberAccess::Public,
                    function_name: "matlab.net.http.RequestMessage.send".into(),
                    implicit_class_argument: None,
                    role: runmat_types::ClassMethodRole::Ordinary,
                },
            );
        }
        crate::class_registry::register_builtin_class(
            class,
            RuntimeClass {
                display: None,
                events: Default::default(),
                name: class.into(),
                parent: None,
                properties,
                methods,
            },
        );
    });
    let mut builder = UnboundedObjectBuilder::new(class);
    for (name, value) in fields {
        builder.insert(name.into(), value);
    }
    Value::Object(builder.finish())
}

fn invalid(message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:http:InvalidMessage")
        .build()
}

fn validate(entry: &'static runmat_builtins::BuiltinCatalogEntry) -> BuiltinResult<()> {
    crate::output_count::validate_fixed_outputs(
        entry.descriptor,
        &entry.descriptor.errors[1],
        entry.identity.name,
    )?;
    crate::context::host_allocation::require_unbounded_workspace(
        crate::context::legacy::active().as_ref(),
        entry.identity.name,
        "HTTP message objects require unbounded host storage",
    )
}

fn empty() -> BuiltinResult<Value> {
    Tensor::new(Vec::new(), vec![0, 0])
        .map(Value::Tensor)
        .map_err(invalid)
}
fn omitted(value: &Value) -> bool {
    matches!(value,Value::Tensor(t) if t.is_empty())
}
fn text(value: &Value, field: &str) -> BuiltinResult<String> {
    scalar_text(value, "matlab.net.http", field)
}
fn property<'a>(o: &'a ObjectInstance, name: &str) -> BuiltinResult<&'a Value> {
    o.property(name)
        .ok_or_else(|| invalid(format!("Missing message property {name}")))
}
fn method(value: &Value) -> BuiltinResult<HttpMethod> {
    if omitted(value) {
        return Ok(HttpMethod::Get);
    }
    match text(value, "Method")?.to_ascii_uppercase().as_str() {
        "GET" => Ok(HttpMethod::Get),
        "POST" => Ok(HttpMethod::Post),
        "DELETE" => Ok(HttpMethod::Delete),
        "PUT" => Ok(HttpMethod::Put),
        "PATCH" => Ok(HttpMethod::Patch),
        _ => Err(invalid("Unsupported HTTP method")),
    }
}
fn headers(value: &Value) -> BuiltinResult<Vec<(String, String)>> {
    if omitted(value) {
        return Ok(vec![]);
    }
    let Value::Object(o) = value else {
        return Err(invalid("Expected an HTTP HeaderField"));
    };
    if !o.is_class(FIELD) {
        return Err(invalid("Expected an HTTP HeaderField"));
    }
    let name = text(property(o, "Name")?, "Name")?;
    let value = text(property(o, "Value")?, "Value")?;
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_~|".contains(&b) || b == 96)
        || value.bytes().any(|b| b == 127 || b < 32 && b != 9)
    {
        return Err(invalid("Invalid HTTP header name or value"));
    }
    Ok(vec![(name, value)])
}

#[runtime_builtin(
    name = "matlab.net.URI",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::http::compat::message"
)]
async fn uri_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    validate(&runmat_builtins::HTTP_URI_CATALOG_ENTRY)?;
    if let Some(Value::Object(o)) = args.first() {
        if args.len() == 1 && o.is_class(URI) {
            return Ok(Value::Object(o.clone()));
        }
        return Err(invalid("A URI copy requires exactly one URI"));
    }
    let raw = args
        .first()
        .map(|v| text(v, "destination"))
        .transpose()?
        .unwrap_or_default();
    let literal = args.len() > 1 && args.len().is_multiple_of(2);
    let end = args.len() - usize::from(literal);
    if literal && !text(&args[end], "format")?.eq_ignore_ascii_case("literal") {
        return Err(invalid(
            "Expected query name/value pairs or a trailing literal flag",
        ));
    }
    let destination = if literal {
        raw
    } else {
        raw.replace('%', "%25")
    };
    let (head, fragment) = destination
        .split_once('#')
        .map_or((destination.as_str(), None), |(a, b)| (a, Some(b)));
    let (head, query) = head
        .split_once('?')
        .map_or((head, None), |(a, b)| (a, Some(b)));
    let (scheme, rest) = match head.split_once(':') {
        Some((prefix, path)) if !prefix.contains('/') => {
            if !prefix.starts_with(|c: char| c.is_ascii_alphabetic())
                || !prefix
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
            {
                return Err(invalid("Invalid URI scheme"));
            }
            (prefix, path)
        }
        _ => ("", head),
    };
    let mut encoded = String::new();
    if !scheme.is_empty() {
        encoded.push_str(scheme);
        encoded.push(':');
    }
    let mut host = String::new();
    let mut port = empty()?;
    let path = if let Some(authority) = rest.strip_prefix("//") {
        let (authority, path) = authority.split_at(authority.find('/').unwrap_or(authority.len()));
        let parsed = Url::parse(&format!("http://{authority}"))
            .map_err(|_| invalid("Invalid URI authority"))?;
        if authority.contains('\\') || authority.is_empty() {
            return Err(invalid("Invalid URI authority"));
        }
        host = parsed.host_str().unwrap_or_default().to_owned();
        if let Some(n) = authority
            .rsplit('@')
            .next()
            .and_then(|s| s.rsplit_once(':'))
            .and_then(|(_, s)| s.parse::<u16>().ok())
        {
            port = Value::Int(runmat_value::IntValue::U16(n));
        }
        encoded.push_str("//");
        encoded.push_str(authority);
        path
    } else {
        rest
    };
    let encode = |v: &str| {
        use std::fmt::Write;
        let mut output = String::with_capacity(v.len());
        for b in v.bytes() {
            if b.is_ascii_alphanumeric() || b"-._~!$&'()*+,;=:@/?%".contains(&b) {
                output.push(char::from(b));
            } else {
                write!(output, "%{b:02X}").expect("string write");
            }
        }
        output
    };
    let path = encode(path);
    let parts = path
        .split('/')
        .map(|v| percent_decode(&v.replace('+', "%2B")))
        .collect::<BuiltinResult<Vec<_>>>()?;
    let count = parts.len();
    let segments = runmat_value::StringArray::new(parts, vec![1, count]).map_err(invalid)?;
    encoded.push_str(&path);
    let mut q = query.map(encode).unwrap_or_default();
    for i in (1..end).step_by(2) {
        let key = text(&args[i], "query name")?;
        let value = super::super::webread::query_text(&args[i + 1], &key)?;
        if !q.is_empty() {
            q.push('&');
        }
        q.push_str(&percent_encode(&key));
        q.push('=');
        q.push_str(&percent_encode(&value));
    }
    if query.is_some() || !q.is_empty() {
        encoded.push('?');
        encoded.push_str(&q);
    }
    if let Some(f) = fragment {
        encoded.push('#');
        encoded.push_str(&encode(f));
    }
    Ok(object(
        URI,
        &URI_REG,
        [
            ("Scheme", Value::String(scheme.into())),
            ("Host", Value::String(host.into())),
            ("Port", port),
            ("Path", Value::StringArray(segments)),
            ("EncodedPath", Value::String(path.into())),
            ("EncodedQuery", Value::String(q.into())),
            (
                "Fragment",
                Value::String(
                    percent_decode(&fragment.unwrap_or_default().replace('+', "%2B"))?.into(),
                ),
            ),
            ("EncodedURI", Value::String(encoded.into())),
        ],
    ))
}

#[runtime_builtin(
    name = "matlab.net.http.HeaderField",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::http::compat::message"
)]
async fn header_field_builtin(name: Value, value: Value) -> BuiltinResult<Value> {
    validate(&runmat_builtins::HTTP_FIELD_CATALOG_ENTRY)?;
    let field = object(FIELD, &FIELD_REG, [("Name", name), ("Value", value)]);
    headers(&field)?;
    Ok(field)
}
fn body(data: Value) -> Value {
    object(BODY, &BODY_REG, [("Data", data)])
}
#[runtime_builtin(
    name = "matlab.net.http.MessageBody",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::http::compat::message"
)]
async fn message_body_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    validate(&runmat_builtins::HTTP_BODY_CATALOG_ENTRY)?;
    if args.len() > 1 {
        return Err(invalid("Expected at most one body value"));
    }
    Ok(body(args.first().cloned().unwrap_or(empty()?)))
}
#[runtime_builtin(
    name = "matlab.net.http.RequestMessage",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::http::compat::message"
)]
async fn request_message_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    validate(&runmat_builtins::HTTP_REQUEST_CATALOG_ENTRY)?;
    if args.len() > 3 {
        return Err(invalid("Expected optional method, header and body"));
    }
    let default = empty()?;
    let verb = args.first().unwrap_or(&default);
    let header = args.get(1).unwrap_or(&default);
    method(verb)?;
    headers(header)?;
    let data = match args.get(2) {
        Some(Value::Object(o)) if o.is_class(BODY) => Value::Object(o.clone()),
        Some(v) if !omitted(v) => body(v.clone()),
        _ => default.clone(),
    };
    Ok(object(
        REQUEST,
        &REQUEST_REG,
        [
            ("Method", verb.clone()),
            ("Header", header.clone()),
            ("Body", data),
            ("Completed", Value::Bool(false)),
        ],
    ))
}
#[runtime_builtin(
    name = "matlab.net.http.RequestMessage.send",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::http::compat::message"
)]
async fn message_send_builtin(
    context: Option<crate::context::RuntimeContext>,
    message: Value,
    uri: Value,
) -> BuiltinResult<Value> {
    validate(&runmat_builtins::HTTP_SEND_CATALOG_ENTRY)?;
    let Value::Object(o) = message else {
        return Err(invalid("Expected a RequestMessage"));
    };
    if !o.is_class(REQUEST) {
        return Err(invalid("Expected a RequestMessage"));
    }
    let destination = match &uri {
        Value::Object(u) if u.is_class(URI) => property(u, "EncodedURI")?,
        value => value,
    };
    let url = Url::parse(&text(destination, "URI")?)
        .map_err(|_| invalid("Expected an absolute HTTP or HTTPS URL"))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(invalid("Expected an HTTP or HTTPS URL"));
    }
    let method = method(property(&o, "Method")?)?;
    let headers = headers(property(&o, "Header")?)?;
    let payload = match property(&o, "Body")? {
        v if omitted(v) => None,
        Value::Object(b) if b.is_class(BODY) => {
            let data = property(b, "Data")?;
            if omitted(data) {
                None
            } else {
                Some(byte_or_text_input(
                    data,
                    "matlab.net.http.RequestMessage.send",
                    true,
                )?)
            }
        }
        _ => return Err(invalid("Expected a MessageBody")),
    };
    let request = HttpRequest {
        url,
        method,
        headers,
        body: payload,
        return_error_response: true,
        timeout: DEFAULT_TIMEOUT,
        user_agent: "RunMat".into(),
    };
    let response = transport::send_request(request, context.as_ref())
        .await
        .map_err(|error| match error {
            transport::TransportCallError::Runtime(e) => e,
            transport::TransportCallError::Transport(e) => compat_error_with_source(
                "matlab.net.http.RequestMessage.send",
                e.message_with_prefix("send"),
                e,
            ),
        })?;
    let content = transport::header_value(&response.headers, transport::HEADER_CONTENT_TYPE);
    let media = content
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let data = if response.body.is_empty() {
        empty()?
    } else if media.starts_with("text/") || media == "application/json" || media.ends_with("+json")
    {
        let s = transport::decode_body_as_text(&response.body, content);
        if media == "application/json" || media.ends_with("+json") {
            crate::builtins::io::json::jsondecode::decode_json_text(&s)?
        } else {
            char_value(&s)
        }
    } else {
        let n = response.body.len();
        Value::Tensor(
            Tensor::new_integer(runmat_value::IntegerStorage::U8(response.body), vec![1, n])
                .map_err(invalid)?,
        )
    };
    Ok(object(
        RESPONSE,
        &RESPONSE_REG,
        [
            ("StatusCode", Value::Num(response.status as f64)),
            ("Body", body(data)),
            ("Completed", Value::Bool(true)),
        ],
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn construct_and_validate_message_before_dispatch() {
        let args = crate::execution::RootedValues::new(vec![
            Value::from("https://example.invalid:8000/a%20b?q=x#frag"),
            Value::from("k"),
            Value::from("a&b +"),
            Value::from("literal"),
        ])
        .unwrap();
        let Value::Object(uri) = futures::executor::block_on(uri_builtin(args.into())).unwrap()
        else {
            panic!("missing URI")
        };
        assert_eq!(
            text(property(&uri, "EncodedURI").unwrap(), "URI").unwrap(),
            "https://example.invalid:8000/a%20b?q=x&k=a%26b%20%2B#frag"
        );
        let field = futures::executor::block_on(header_field_builtin(
            Value::from("X-Test"),
            Value::from("one"),
        ))
        .unwrap();
        let args = crate::execution::RootedValues::new(vec![
            Value::from("POST"),
            field,
            Value::from("data"),
        ])
        .unwrap();
        let Value::Object(o) =
            futures::executor::block_on(request_message_builtin(args.into())).unwrap()
        else {
            panic!("missing request")
        };
        assert!(o.is_class(REQUEST));
        assert!(matches!(
            method(property(&o, "Method").unwrap()),
            Ok(HttpMethod::Post)
        ));
        assert_eq!(
            headers(property(&o, "Header").unwrap()).unwrap(),
            vec![("X-Test".to_owned(), "one".to_owned())]
        );
        assert!(futures::executor::block_on(header_field_builtin(
            Value::from("X-Test"),
            Value::from("one\r\nBad: two")
        ))
        .is_err());
    }
}
