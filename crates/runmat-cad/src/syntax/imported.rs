//! The declarations a part or assembly imports from modules, held in its model JSON: inputs as
//! `lets`, feature definitions in `feature_defs` (each marked with its module) and profiles in
//! their member groups. Parsing adds them; printing takes them out again, since the import lines
//! are their source.

use runmat_language::json::Json;

/// Adds the inputs a part or assembly imports from modules to its `lets` (each marked with
/// the module it comes from), so the file reads them as `wall_t` or `let.wall_t` and its values
/// are checked against their declared kinds. A local input or let of the same name is an
/// error on the import, as `(index in uses, message)`.
pub(super) fn add_imported_lets(
    json: &mut Json,
    constants: Vec<(String, Json)>,
    uses: &[runmat_language::document::UseItem],
) -> Vec<(usize, String)> {
    let mut errors = Vec::new();
    let Json::Object(fields) = json else {
        return errors;
    };
    let declared = |fields: &[(String, Json)], key: &str, name: &str| {
        fields.iter().any(|(k, v)| {
            k == key
                && matches!(v, Json::Array(items) if items
                    .iter()
                    .any(|item| item.get("name").and_then(Json::as_str) == Some(name)))
        })
    };
    let mut added = Vec::new();
    for (local, record) in constants {
        if declared(fields, "lets", &local) || declared(fields, "inputs", &local) {
            let index = uses
                .iter()
                .position(|u| runmat_language::shared::local_name(u) == Some(local.as_str()))
                .unwrap_or(0);
            errors.push((
                index,
                format!("`{local}` is imported here and also declared in this file; rename one"),
            ));
            continue;
        }
        added.push(record);
    }
    if added.is_empty() {
        return errors;
    }
    match fields.iter_mut().find(|(k, _)| k == "lets") {
        Some((_, Json::Array(items))) => items.extend(added),
        _ => fields.push(("lets".into(), Json::Array(added))),
    }
    errors
}

/// Adds the feature definitions a part imports from modules to its `feature_defs` (each marked
/// with its module), so an instance finds an imported definition as it finds a local one. A
/// local definition of the same name is an error on the import, as `(index in uses, message)`.
pub(super) fn add_imported_feature_defs(
    json: &mut Json,
    defs: Vec<Json>,
    uses: &[runmat_language::document::UseItem],
) -> Vec<(usize, String)> {
    let mut errors = Vec::new();
    let Json::Object(fields) = json else {
        return errors;
    };
    let local: std::collections::BTreeSet<String> = match fields
        .iter()
        .find(|(k, _)| k == "feature_defs")
        .map(|(_, v)| v)
    {
        Some(Json::Array(items)) => items
            .iter()
            .filter_map(|d| d.get("name").and_then(Json::as_str).map(str::to_owned))
            .collect(),
        _ => Default::default(),
    };
    let mut added = Vec::new();
    for def in defs {
        let name = def.get("name").and_then(Json::as_str).unwrap_or_default();
        if local.contains(name) {
            let index = uses
                .iter()
                .position(|u| runmat_language::shared::local_name(u) == Some(name))
                .unwrap_or(0);
            errors.push((
                index,
                format!("`{name}` is imported here and also declared in this file; rename one"),
            ));
            continue;
        }
        added.push(def);
    }
    if added.is_empty() {
        return errors;
    }
    match fields.iter_mut().find(|(k, _)| k == "feature_defs") {
        Some((_, Json::Array(items))) => items.extend(added),
        _ => fields.push(("feature_defs".into(), Json::Array(added))),
    }
    errors
}

/// `json` without the definitions [`add_imported_feature_defs`] added: they print as their
/// imports.
pub(super) fn without_imported_feature_defs(json: &mut Json) {
    if let Json::Object(fields) = json {
        for (key, value) in fields.iter_mut() {
            if let (true, Json::Array(items)) = (key == "feature_defs", value) {
                items.retain(|item| item.get("import").is_none());
            }
        }
        fields.retain(|(key, value)| {
            key != "feature_defs" || !matches!(value, Json::Array(items) if items.is_empty())
        });
    }
}

/// Expands each member group's `profile = <name>` that names an imported profile into the
/// profile's record, and keeps the name in `profile_import` so the group prints it back.
pub(super) fn add_imported_profiles(
    json: &mut Json,
    profiles: &std::collections::BTreeMap<String, Json>,
) {
    match json {
        Json::Object(fields) => {
            let named = fields
                .iter()
                .any(|(k, _)| k == "segments")
                .then(|| {
                    fields
                        .iter()
                        .find_map(|(k, v)| (k == "profile").then(|| profile_word(v)).flatten())
                        .filter(|name| profiles.contains_key(name))
                })
                .flatten();
            if let Some(name) = named {
                for (key, value) in fields.iter_mut() {
                    if key == "profile" {
                        *value = profiles[&name].clone();
                    }
                }
                fields.push(("profile_import".into(), Json::String(name)));
            }
            for (_, value) in fields.iter_mut() {
                add_imported_profiles(value, profiles);
            }
        }
        Json::Array(items) => {
            for item in items {
                add_imported_profiles(item, profiles);
            }
        }
        _ => {}
    }
}

/// The word a member group's `profile = <word>` holds: the tagged record `{ profile = word }`
/// a bare word lowers to, or the word itself.
fn profile_word(value: &Json) -> Option<String> {
    match value {
        Json::String(name) => Some(name.clone()),
        Json::Object(fields) => match fields.as_slice() {
            [(key, Json::String(name))] if key == "profile" => Some(name.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// Each imported profile's record, by name, from the member groups that hold one.
pub(super) fn imported_profile_records(
    json: &Json,
    out: &mut std::collections::BTreeMap<String, Json>,
) {
    match json {
        Json::Object(fields) => {
            let name = fields.iter().find_map(|(k, v)| match v {
                Json::String(name) if k == "profile_import" => Some(name.clone()),
                _ => None,
            });
            if let (Some(name), Some(record)) = (name, json.get("profile")) {
                out.insert(name, record.clone());
            }
            for (_, value) in fields {
                imported_profile_records(value, out);
            }
        }
        Json::Array(items) => items
            .iter()
            .for_each(|item| imported_profile_records(item, out)),
        _ => {}
    }
}

/// `json` with each imported profile written back as its name.
pub(super) fn with_profile_names(json: &mut Json) {
    match json {
        Json::Object(fields) => {
            let name = fields.iter().find_map(|(k, v)| match v {
                Json::String(name) if k == "profile_import" => Some(name.clone()),
                _ => None,
            });
            if let Some(name) = name {
                fields.retain(|(k, _)| k != "profile_import");
                for (key, value) in fields.iter_mut() {
                    if key == "profile" {
                        // As the word lowers: the profile tag holding the name.
                        *value = Json::Object(vec![("profile".into(), Json::String(name.clone()))]);
                    }
                }
            }
            for (_, value) in fields.iter_mut() {
                with_profile_names(value);
            }
        }
        Json::Array(items) => items.iter_mut().for_each(with_profile_names),
        _ => {}
    }
}

/// The names of the document's `lets` that `keep` accepts.
pub(super) fn let_names(
    json: &Json,
    keep: impl Fn(&Json) -> bool,
) -> std::collections::BTreeSet<String> {
    match json.get("lets") {
        Some(Json::Array(items)) => items
            .iter()
            .filter(|item| keep(item))
            .filter_map(|item| item.get("name").and_then(Json::as_str).map(str::to_owned))
            .collect(),
        _ => Default::default(),
    }
}

/// `json` without the `lets` [`add_imported_lets`] added: they print as their imports.
pub(super) fn without_imported_lets(json: &mut Json) {
    if let Json::Object(fields) = json {
        for (key, value) in fields.iter_mut() {
            if let (true, Json::Array(items)) = (key == "lets", value) {
                items.retain(|item| item.get("import").is_none());
            }
        }
        fields.retain(|(key, value)| {
            key != "lets" || !matches!(value, Json::Array(items) if items.is_empty())
        });
    }
}
