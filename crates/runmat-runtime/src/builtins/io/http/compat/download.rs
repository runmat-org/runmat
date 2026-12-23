//! Character-oriented and file-oriented legacy HTTP downloads.
use super::*;
use crate::context::RuntimeContext;
use base64::{engine::general_purpose::STANDARD, Engine};

fn result(value: Value, status: bool, requested: usize) -> Value {
    if requested == 2 {
        Value::output_list(vec![value, Value::Bool(status)])
    } else {
        value
    }
}

pub(super) async fn run(
    name: &'static str,
    context: Option<&RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let count = crate::output_count::current_output_count().unwrap_or(1);
    let start = if name == "urlread" { 1 } else { 2 };
    let bad = |s: &str| compat_error(name, format!("{name}: {s}"));
    let descriptor = runmat_builtins::builtin_catalog_entry_by_name(name)
        .ok_or_else(|| bad("missing download contract"))?
        .descriptor;
    let Some(names) = descriptor.option_names(start, args.len()).filter(|_| {
        descriptor
            .output_limit(Some(args.len()))
            .is_some_and(|limit| count <= limit)
    }) else {
        return Err(bad(
            "expected URL, required file argument for urlwrite and optional name-value pairs",
        ));
    };
    let mut url = runmat_builtins::parse_http_url(&scalar_text(&args[0], name, "URL")?)
        .map_err(|_| bad("expected an HTTP or HTTPS URL"))?;
    let file = if start == 2 {
        let path = path_from_value(&args[1], name)?;
        if path.as_os_str().is_empty() {
            return Err(bad("empty filename"));
        }
        Some(if path.is_absolute() {
            path
        } else {
            vfs::current_dir()
                .map_err(|_| bad("no working directory"))?
                .join(path)
        })
    } else {
        None
    };
    let mut req = HttpRequest {
        return_error_response: false,
        url: url.clone(),
        method: HttpMethod::Get,
        headers: vec![],
        body: None,
        timeout: DEFAULT_TIMEOUT,
        user_agent: format!("RunMat {name}"),
    };
    let mut encoding = None;
    let mut user = None;
    let mut password = None;
    let mut basic = false;
    let mut form = false;
    for i in names {
        let key = scalar_text(&args[i], name, "option")?.to_ascii_lowercase();
        let v = &args[i + 1];
        let text = || scalar_text(v, name, &key);
        match key.as_str() {
            "timeout" => {
                req.timeout = duration_from_seconds(
                    numeric_seconds(v, "Timeout").map_err(|_| bad("invalid timeout"))?,
                )
            }
            "charset" => {
                encoding = Some(
                    encoding_rs::Encoding::for_label(text()?.as_bytes())
                        .ok_or_else(|| bad("unknown charset"))?,
                )
            }
            "useragent" => req.user_agent = text()?,
            "authentication" if text()?.eq_ignore_ascii_case("basic") => basic = true,
            "username" => user = Some(text()?),
            "password" => password = Some(text()?),
            "get" | "post" => {
                if form {
                    return Err(bad("specify only one form method"));
                }
                form = true;
                let Value::Cell(fields) = v else {
                    return Err(bad("expected a cell array of form pairs"));
                };
                let data = fields.data();
                if data.len() % 2 != 0 {
                    return Err(bad("unpaired form field"));
                }
                let mut pairs = vec![];
                for pair in data.chunks_exact(2) {
                    let label = scalar_text(&pair[0], name, "field name")?;
                    let value = query_value_to_string(&pair[1], name)
                        .map_err(|_| bad("invalid form value"))?;
                    pairs.push((label, value));
                }
                if key == "get" {
                    url.query_pairs_mut().extend_pairs(pairs);
                } else {
                    req.method = HttpMethod::Post;
                    req.headers.push((
                        "Content-Type".into(),
                        "application/x-www-form-urlencoded".into(),
                    ));
                    req.body = Some(
                        url::form_urlencoded::Serializer::new(String::new())
                            .extend_pairs(pairs)
                            .finish()
                            .into_bytes(),
                    );
                }
            }
            _ => return Err(bad("unsupported download option")),
        }
    }
    req.url = url;
    if basic || user.is_some() || password.is_some() {
        let (Some(u), Some(p)) = (user, password) else {
            return Err(bad("authentication requires username and password"));
        };
        if u.contains(':') {
            return Err(bad("invalid username"));
        }
        req.headers.push((
            "Authorization".into(),
            format!("Basic {}", STANDARD.encode(format!("{u}:{p}"))),
        ));
    }
    let response = match transport::send_request(req, context).await {
        Ok(r) => r,
        Err(transport::TransportCallError::Runtime(e)) => return Err(e),
        Err(transport::TransportCallError::Transport(_)) if count == 2 => {
            return Ok(result(char_value(""), false, count))
        }
        Err(transport::TransportCallError::Transport(e)) => {
            return Err(bad(&format!("download failed ({:?})", e.kind)))
        }
    };
    let value = if let Some(file) = file {
        if let Err(e) = vfs::write_async(&file, response.body).await {
            if count == 2 {
                return Ok(result(char_value(""), false, count));
            }
            return Err(bad(&format!("file write failed ({e})")));
        }
        char_value(&path_to_string(&file))
    } else if let Some(codec) = encoding {
        char_value(&codec.decode(&response.body).0)
    } else {
        char_value(&transport::decode_body_as_text(
            &response.body,
            transport::header_value(&response.headers, transport::HEADER_CONTENT_TYPE),
        ))
    };
    Ok(result(value, true, count))
}
