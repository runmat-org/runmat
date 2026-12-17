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

/// A selected MATLAB function file publishes its filename. A copied
/// declaration must not shadow the file that still owns the old name.
pub fn bind_function_filename(path: &std::path::Path, body: &mut [runmat_parser::Stmt]) {
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("m"))
        && is_function_source_body(body)
    {
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            qualify_companion_functions(body, stem);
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

/// Recognize the scalar, literal-field form of the legacy class constructor.
/// Only an @Name/Name.m entry can declare Name. Keep struct construction
/// intact so expressions are evaluated once, in their original order.
pub fn normalize_class_constructor(path: &std::path::Path, body: &mut [runmat_parser::Stmt]) {
    use runmat_parser::{Attr, ClassMember, ClassPropertyDecl, Expr, LValue, Stmt};

    fn call<'a>(expr: &'a Expr, name: &str) -> Option<&'a [Expr]> {
        match expr {
            Expr::FuncCall(f, args, _) if f == name => Some(args),
            Expr::Index(base, args, _) if matches!(base.as_ref(), Expr::Ident(f, _) if f == name) => {
                Some(args)
            }
            _ => None,
        }
    }
    fn literal(expr: &Expr) -> Option<&str> {
        let Expr::String(text, _) = expr else {
            return None;
        };
        text.strip_prefix('\'')
            .and_then(|s| s.strip_suffix('\''))
            .or_else(|| text.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
    }

    let Some(entry) = body.first_mut() else {
        return;
    };
    let Stmt::Function {
        name,
        outputs,
        body: statements,
        span,
        ..
    } = entry
    else {
        return;
    };
    if path.file_stem().and_then(|s| s.to_str()) != Some(name.as_str())
        || path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_prefix('@'))
            != Some(name.as_str())
    {
        return;
    }
    let [output] = outputs.as_slice() else { return };
    let Some(Stmt::Assign(receiver, rhs, _, site)) = statements.last() else {
        return;
    };
    if output != receiver {
        return;
    }
    let Some([record, class]) = call(rhs, "class") else {
        return;
    };
    if literal(class) != Some(name.as_str()) {
        return;
    }
    // A constructor may name its record in the preceding assignment.
    // Read that variable below rather than evaluating its initializer again.
    let initializer = match record {
        Expr::Ident(variable, _) => match statements.as_slice() {
            [.., Stmt::Assign(target, init, ..), _] if variable == target && variable != output => {
                init
            }
            _ => return,
        },
        _ => record,
    };
    let Some(args) = call(initializer, "struct") else {
        return;
    };
    if !args.len().is_multiple_of(2) {
        return;
    }
    let mut names = Vec::new();
    let mut init = Vec::new();
    let site = *site;
    // This identifier cannot be spelled by MATLAB source.
    let temp = "$legacy_record";
    init.push(Stmt::Assign(temp.into(), record.clone(), true, site));
    for pair in args.chunks_exact(2) {
        let Some(field) = literal(&pair[0]) else {
            return;
        };
        if field.is_empty()
            || !field.starts_with(char::is_alphabetic)
            || !field.chars().all(|c| c.is_alphanumeric() || c == '_')
        {
            return;
        }
        names.push(ClassPropertyDecl {
            name: field.into(),
            validation: None,
            default: None,
            span: pair[0].span(),
        });
        init.push(Stmt::AssignLValue(
            LValue::Member(Box::new(Expr::Ident(receiver.clone(), site)), field.into()),
            Expr::Member(Box::new(Expr::Ident(temp.into(), site)), field.into(), site),
            true,
            site,
        ));
    }
    statements.pop();
    statements.extend(init);
    let span = *span;
    let name = name.clone();
    let constructor = std::mem::replace(entry, Stmt::Return(span));
    *entry = Stmt::ClassDef {
        attributes: vec![],
        name,
        super_class: None,
        direct_superclasses: None,
        members: vec![
            ClassMember::Properties {
                attributes: vec![Attr {
                    name: "Access".into(),
                    value: Some("private".into()),
                    span,
                }],
                names,
                span,
            },
            ClassMember::Methods {
                attributes: vec![],
                body: vec![constructor],
                span,
            },
        ],
        span,
    };
}
