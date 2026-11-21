//! Local design names mapped through a file's imports, after lowering and before
//! `crate::modules::bind`:
//!
//! - an instance's type (`instance left : bracket`) → its occurrence's `definition`, and a
//!   pinned import's revision onto the occurrence;
//! - a drawing view's `model = arm` → `{ part = arm, from = "<path>" }`;
//! - a fastener family (`family = hi_lok`) → `{ kind = part, name = hi_lok, from = "<path>" }`;
//! - an interface frame's design (`{ frame = interface, part = skeleton, … }`) gains its `from`.

use super::occurrence::imported;
use runmat_language::document::UseItem;
use runmat_language::json::Json;

/// Resolves every local design name in `json` through `imports`. Each failure is
/// `(json path, message)`; a failed name stays as written.
pub fn resolve(json: &mut Json, imports: &[UseItem]) -> Vec<(String, String)> {
    let mut errors = Vec::new();
    walk(json, "", "", imports, &mut errors);
    errors
}

fn get<'a>(entries: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
    entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn walk(
    json: &mut Json,
    key: &str,
    at: &str,
    imports: &[UseItem],
    errors: &mut Vec<(String, String)>,
) {
    let child = |k: &str| {
        if at.is_empty() {
            k.to_string()
        } else {
            format!("{at}.{k}")
        }
    };
    match json {
        Json::String(local) if key == "model" || key == "family" => {
            match imported(local, imports) {
                Ok((kind, name, from, _)) => {
                    // From a folder the kind is the declaration's: `design` until bound.
                    let model_key = if kind.is_empty() {
                        "design".to_string()
                    } else {
                        kind.clone()
                    };
                    *json = if key == "model" {
                        Json::Object(vec![
                            (model_key, Json::String(name)),
                            ("from".into(), Json::String(from)),
                        ])
                    } else {
                        Json::Object(vec![
                            ("kind".into(), Json::String(kind)),
                            ("name".into(), Json::String(name)),
                            ("from".into(), Json::String(from)),
                        ])
                    };
                }
                Err(message) => errors.push((at.to_string(), message)),
            }
        }
        Json::Object(entries) => {
            // An occurrence's source: `{ definition = { kind = "", import = <local> } }`.
            let local = get(entries, "definition")
                .and_then(|d| d.get("import"))
                .and_then(Json::as_str)
                .map(str::to_string);
            if let Some(local) = local {
                match imported(&local, imports) {
                    Ok((kind, name, from, pin)) => {
                        entries.retain(|(k, _)| k != "definition" && k != "context");
                        entries.insert(
                            0,
                            (
                                "definition".into(),
                                Json::Object(vec![
                                    ("kind".into(), Json::String(kind)),
                                    ("name".into(), Json::String(name)),
                                    ("from".into(), Json::String(from)),
                                ]),
                            ),
                        );
                        if let Some(revision) = pin {
                            entries.insert(
                                1,
                                (
                                    "context".into(),
                                    Json::Object(vec![
                                        ("context".into(), Json::String("pinned".into())),
                                        ("revision".into(), Json::String(revision)),
                                    ]),
                                ),
                            );
                        }
                    }
                    Err(message) => errors.push((child("definition"), message)),
                }
            }
            // An interface frame names its part by a local name.
            let interface = get(entries, "frame").and_then(Json::as_str) == Some("interface")
                && get(entries, "from").is_none()
                && get(entries, "file").is_none();
            if interface {
                if let Some(local) = get(entries, "part")
                    .and_then(Json::as_str)
                    .map(str::to_string)
                {
                    match imported(&local, imports) {
                        Ok((_, name, from, _)) => {
                            for (k, v) in entries.iter_mut() {
                                if k == "part" {
                                    *v = Json::String(name.clone());
                                }
                            }
                            let at_part =
                                entries.iter().position(|(k, _)| k == "part").unwrap_or(0);
                            entries.insert(at_part + 1, ("from".into(), Json::String(from)));
                        }
                        Err(message) => errors.push((child("part"), message)),
                    }
                }
                return;
            }
            for (k, v) in entries.iter_mut() {
                let path = child(k);
                walk(v, k, &path, imports, errors);
            }
        }
        Json::Array(items) => {
            for (i, v) in items.iter_mut().enumerate() {
                walk(v, key, &format!("{at}[{i}]"), imports, errors);
            }
        }
        _ => {}
    }
}
