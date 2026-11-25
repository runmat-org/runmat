//! A feature definition used in the call form: `feature boss1 = boss(h = 8 mm, mode = add)`.
//!
//! The name is a `feature_def` written in the part or one the part imports from a module
//! (`import { boss } from "./shop.module"`). Both lower to the same library instance,
//! `{ feature = library, def = "feature_def.boss", args = { h = 8 mm }, mode = add }`, and an
//! instance finds its definition among the part's `feature_defs` by that name, where the parse
//! put the imported ones ([`crate::modules::shared::imported_feature_defs`]). `mode`, `plane`
//! and `bindings` keep their meaning as the instance's own fields; every other argument is a
//! parameter.
//!
//! Printing reverses it: an instance of `feature_def.<name>` prints as `<name>(…)`. A library
//! file's definition (`library(def = "library/fixtures.part#feature_def.slot", …)`) keeps the
//! `library` call.

use runmat_language::json::Json;
use std::collections::BTreeSet;

/// The instance's own fields; the rest of a call's arguments are the definition's parameters.
const INSTANCE_FIELDS: &[&str] = &["mode", "plane", "bindings"];

const PREFIX: &str = "feature_def.";

/// The kinds of a document's features, mutably.
fn feature_kinds(json: &mut Json) -> Vec<&mut Json> {
    let mut out = Vec::new();
    if let Json::Object(fields) = json {
        for (key, value) in fields.iter_mut() {
            if let (true, Json::Array(items)) = (key == "features", value) {
                for item in items.iter_mut() {
                    if let Json::Object(entry) = item {
                        for (k, v) in entry.iter_mut() {
                            if k == "kind" {
                                out.push(v);
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// The names a document's features may call: its own `feature_def`s and the names it imports
/// from modules (an imported name that isn't a feature definition never reaches a call, and
/// the import check reports a missing one). A namespace import (`import * as shop from …`)
/// gives the names its module exports as `shop.<name>`, read through the one import resolution
/// ([`runmat_language::shared::resolve::named_imports`]); a namespace whose module this read
/// doesn't hold lets any `shop.<name>` call through, as a named import of such a module does.
pub fn callable(
    json: &Json,
    uses: &[runmat_language::document::UseItem],
    files: &dyn runmat_language::shared::resolve::ModuleFiles,
    path: &str,
) -> Callable {
    let mut names = defined(json);
    let mut expanded = BTreeSet::new();
    for (index, u) in runmat_language::shared::resolve::named_imports(files, path, uses) {
        if !u.from.ends_with(".module") {
            continue;
        }
        if let Some(local) = runmat_language::shared::local_name(&u) {
            names.insert(local.to_owned());
            expanded.insert(index);
        }
    }
    let namespaces = uses
        .iter()
        .enumerate()
        .filter(|(i, u)| u.from.ends_with(".module") && u.symbol.is_none() && !expanded.contains(i))
        .filter_map(|(_, u)| u.alias.clone())
        .collect();
    Callable { names, namespaces }
}

/// What [`callable`] found: names, and namespaces any member of which may be called.
#[derive(Debug, Default)]
pub struct Callable {
    names: BTreeSet<String>,
    namespaces: BTreeSet<String>,
}

impl Callable {
    fn contains(&self, name: &str) -> bool {
        self.names.contains(name)
            || name
                .split_once('.')
                .is_some_and(|(namespace, _)| self.namespaces.contains(namespace))
    }
}

impl From<BTreeSet<String>> for Callable {
    fn from(names: BTreeSet<String>) -> Self {
        Callable {
            names,
            namespaces: BTreeSet::new(),
        }
    }
}

/// Whether `word` is a built-in feature kind (`extrude`, or `plane` of `plane.offset`): such a
/// call is never a definition's, whatever the file imports.
fn is_feature_kind(word: &str) -> bool {
    super::arguments::operations().any(|o| {
        o.group == super::arguments::Group::Feature
            && (o.word == word
                || o.word
                    .strip_prefix(word)
                    .is_some_and(|rest| rest.starts_with('.')))
    }) || word == "library"
}

/// Rewrites each feature that calls one of `names` into its library instance.
pub fn lower(json: &mut Json, names: &Callable) {
    for kind in feature_kinds(json) {
        let Json::Object(fields) = kind else { continue };
        let Some(name) = fields
            .iter()
            .find(|(k, _)| k == "feature")
            .and_then(|(_, v)| v.as_str())
            .filter(|tag| names.contains(tag) && !is_feature_kind(tag))
            .map(str::to_owned)
        else {
            continue;
        };
        let mut instance = vec![
            ("feature".to_owned(), Json::String("library".into())),
            ("def".to_owned(), Json::String(format!("{PREFIX}{name}"))),
        ];
        let mut args = Vec::new();
        let mut own = Vec::new();
        for (key, value) in fields.drain(..) {
            if key == "feature" {
                continue;
            }
            if INSTANCE_FIELDS.contains(&key.as_str()) {
                own.push((key, value));
            } else {
                args.push((key, value));
            }
        }
        if !args.is_empty() {
            instance.push(("args".to_owned(), Json::Object(args)));
        }
        instance.extend(own);
        *fields = instance;
    }
}

/// The names of the definitions a document holds, its own and the imported ones.
pub fn defined(json: &Json) -> BTreeSet<String> {
    match json.get("feature_defs") {
        Some(Json::Array(items)) => items
            .iter()
            .filter_map(|d| d.get("name").and_then(Json::as_str).map(str::to_owned))
            .collect(),
        _ => BTreeSet::new(),
    }
}

/// Rewrites each instance of one of the `defined` definitions into its call, and returns the
/// names it called. An instance whose definition the document lacks keeps the `library` call,
/// so it still reads back.
pub fn raise(json: &mut Json, defined: &BTreeSet<String>) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for kind in feature_kinds(json) {
        let Json::Object(fields) = kind else { continue };
        let is_library = fields
            .iter()
            .any(|(k, v)| k == "feature" && v.as_str() == Some("library"));
        let Some(name) = fields
            .iter()
            .find(|(k, _)| k == "def")
            .and_then(|(_, v)| v.as_str())
            .and_then(|d| d.strip_prefix(PREFIX))
            .filter(|n| is_library && defined.contains(*n))
            .map(str::to_owned)
        else {
            continue;
        };
        // A parameter named like an instance field can't be written as an argument.
        let clash = fields.iter().any(|(k, v)| {
            k == "args"
                && matches!(v, Json::Object(args) if args
                    .iter()
                    .any(|(a, _)| INSTANCE_FIELDS.contains(&a.as_str()) || a == "feature"))
        });
        if clash {
            continue;
        }
        let mut call = vec![("feature".to_owned(), Json::String(name.clone()))];
        let mut own = Vec::new();
        for (key, value) in fields.drain(..) {
            match key.as_str() {
                "feature" | "def" => {}
                "args" => {
                    if let Json::Object(args) = value {
                        call.extend(args);
                    }
                }
                _ => own.push((key, value)),
            }
        }
        call.extend(own);
        *fields = call;
        names.insert(name);
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(json: &Json) -> Json {
        match json.get("features") {
            Some(Json::Array(items)) => items[0].get("kind").unwrap().clone(),
            _ => panic!("no features"),
        }
    }

    #[test]
    fn a_call_and_its_instance_are_one_rewrite_each_way() {
        let call = Json::from_serialize(&serde_json::json!({
            "features": [{ "id": "boss1", "kind": { "feature": "boss", "h": 8, "mode": { "mode": "add" } } }]
        }))
        .unwrap();
        let mut lowered = call.clone();
        let names: BTreeSet<String> = ["boss".to_owned()].into_iter().collect();
        lower(&mut lowered, &names.into());
        assert_eq!(
            kind(&lowered).to_value(),
            serde_json::json!({ "feature": "library", "def": "feature_def.boss", "args": { "h": 8 }, "mode": { "mode": "add" } })
        );
        let mut raised = lowered;
        let boss: BTreeSet<String> = ["boss".to_owned()].into_iter().collect();
        assert_eq!(raise(&mut raised, &boss), boss);
        assert_eq!(raised.to_value(), call.to_value());
    }

    #[test]
    fn a_library_file_instance_keeps_the_library_call() {
        let mut json = Json::from_serialize(&serde_json::json!({
            "features": [{ "id": "s1", "kind": { "feature": "library", "def": "library/fixtures.part#feature_def.slot" } }]
        }))
        .unwrap();
        let before = json.to_value();
        let slot = ["slot".to_owned()].into_iter().collect();
        assert!(raise(&mut json, &slot).is_empty());
        assert_eq!(json.to_value(), before);
    }
}
