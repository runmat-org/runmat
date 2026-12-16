//! Pure source qualification shared by project checking and execution composition.
//! Filesystem/revision admission and executable source tables remain adapter-owned.
use std::collections::HashMap;

/// Join only admitted entry points in the same physical @Class directory.
/// Keep both source statements so each file retains its own source identity.
pub fn class_folder_methods<'a>(
    statements: impl Iterator<Item = (usize, &'a std::path::Path, &'a runmat_parser::Stmt, bool)>,
) -> Vec<(usize, usize)> {
    let mut classes = HashMap::new();
    let mut functions = Vec::new();
    for (idx, path, stmt, entry) in statements {
        let Some(dir) = path.parent() else { continue };
        let Some(owner) = dir
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_prefix('@'))
        else {
            continue;
        };
        let leaf = path.file_stem().and_then(|s| s.to_str());
        match stmt {
            runmat_parser::Stmt::ClassDef { name, .. }
                if leaf == Some(owner) && function_leaf_name(name) == owner =>
            {
                classes.insert(dir, idx);
            }
            runmat_parser::Stmt::Function { name, .. }
                if entry && leaf == Some(function_leaf_name(name)) && leaf != Some(owner) =>
            {
                functions.push((dir, idx));
            }
            _ => {}
        }
    }
    functions
        .into_iter()
        .filter_map(|(dir, i)| Some((*classes.get(dir)?, i)))
        .collect()
}

pub fn is_class_source_body(stmts: &[runmat_parser::Stmt]) -> bool {
    let has_classdef = stmts
        .iter()
        .any(|stmt| matches!(stmt, runmat_parser::Stmt::ClassDef { .. }));
    if !has_classdef {
        return false;
    }
    stmts.iter().all(|stmt| {
        matches!(
            stmt,
            runmat_parser::Stmt::ClassDef { .. } | runmat_parser::Stmt::Function { .. }
        )
    })
}

pub fn is_function_source_body(stmts: &[runmat_parser::Stmt]) -> bool {
    !stmts.is_empty()
        && stmts
            .iter()
            .all(|stmt| matches!(stmt, runmat_parser::Stmt::Function { .. }))
}

pub fn qualify_companion_classdefs(stmts: &mut [runmat_parser::Stmt], qualified_name: &str) {
    for stmt in stmts {
        if let runmat_parser::Stmt::ClassDef { name, .. } = stmt {
            if !name.contains('.') {
                *name = qualified_name.to_string();
            }
        }
    }
}

pub fn qualify_companion_functions(stmts: &mut [runmat_parser::Stmt], qualified_name: &str) {
    // Only the entry function carries the file's public name. Trailing
    // declarations keep their spelling and are resolved by their module.
    if let Some(runmat_parser::Stmt::Function { name, .. }) = stmts.first_mut() {
        if !name.contains('.') {
            *name = qualified_name.to_string();
        }
    }
}

pub fn function_owner_scope_from_qualified_name(qualified_name: &str) -> String {
    qualified_name
        .rsplit_once('.')
        .map(|(owner, _)| owner.to_string())
        .unwrap_or_default()
}

pub fn function_leaf_name(name: &str) -> &str {
    name.rsplit_once('.').map(|(_, leaf)| leaf).unwrap_or(name)
}

pub fn synthetic_private_function_name(owner_scope: &str, leaf_name: &str) -> String {
    if owner_scope.is_empty() {
        format!("__private__.{leaf_name}")
    } else {
        format!("{owner_scope}.__private__.{leaf_name}")
    }
}

pub fn qualify_private_companion_functions(
    stmts: &mut [runmat_parser::Stmt],
    owner_scope: &str,
    primary_visible: bool,
) -> HashMap<String, String> {
    let mut aliases = HashMap::new();
    if let Some(runmat_parser::Stmt::Function { name, .. }) = stmts.first_mut() {
        let leaf = function_leaf_name(name).to_string();
        let display_name = if primary_visible {
            leaf.clone()
        } else {
            synthetic_private_function_name(owner_scope, &leaf)
        };
        *name = display_name.clone();
        aliases.insert(leaf, display_name);
    }
    aliases
}

pub fn project_symbol_aliases(
    catalog: Option<&runmat_package::DiscoveredSourceSymbols>,
) -> HashMap<String, String> {
    let Some(catalog) = catalog else {
        return HashMap::new();
    };
    catalog
        .definitions
        .iter()
        .filter_map(|definition| {
            let alias = definition.dependency_alias.as_deref()?;
            let original = definition.name.strip_prefix(&format!("{alias}."))?;
            let has_unique_bare_name = catalog.definitions.iter().any(|candidate| {
                candidate.name == original
                    && candidate.dependency_alias.as_deref() == Some(alias)
                    && candidate.source_id == definition.source_id
            });
            Some((
                definition.name.clone(),
                if has_unique_bare_name {
                    original.to_string()
                } else {
                    definition.name.clone()
                },
            ))
        })
        .collect()
}
