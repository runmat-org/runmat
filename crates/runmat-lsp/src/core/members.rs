//! Member completion after `x.`: struct fields, object properties and
//! methods, graphics and app handle properties, and namespace members.
//!
//! The receiver comes from the tokens of the current text, so completion
//! works while the line is still incomplete. Its type comes from the semantic
//! model the caller supplies: the current one, or the last good one with the
//! cursor offset mapped into that text.

use std::collections::BTreeMap;

use lsp_types::{CompletionItem, CompletionItemKind, Documentation, MarkupContent, MarkupKind};
use runmat_lexer::{SpannedToken, Token};
use runmat_types::{ValueFact, ValueKindFact};

use crate::core::semantic::model::AnalysisModel;
use crate::core::semantic::presentation::format_fact;

/// The member access the cursor is completing: `a.b.` or `a.b.par`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MemberAccess {
    /// Receiver path: the root name followed by any fields before the last dot.
    pub path: Vec<String>,
    /// Offset of the receiver's first character. The receiver's value facts
    /// are read here: the state before the statement being typed.
    pub start: usize,
}

/// The member access whose name the cursor is typing, if any. `tokens` are
/// the current text's tokens.
pub(crate) fn member_access_at(tokens: &[SpannedToken], offset: usize) -> Option<MemberAccess> {
    let last = tokens.iter().rposition(|token| token.end <= offset)?;
    let dot = match tokens[last].token {
        Token::Dot if tokens[last].end == offset => last,
        ref token
            if token.can_be_identifier()
                && tokens[last].end == offset
                && last > 0
                && tokens[last - 1].token == Token::Dot
                && tokens[last - 1].end == tokens[last].start =>
        {
            last - 1
        }
        _ => return None,
    };
    let mut path = Vec::new();
    let mut index = dot;
    loop {
        let name = index.checked_sub(1).map(|at| &tokens[at])?;
        if !name.token.can_be_identifier() || name.end != tokens[index].start {
            return None;
        }
        path.push(name.lexeme.clone());
        index -= 1;
        match index.checked_sub(1).map(|at| &tokens[at]) {
            Some(prior) if prior.token == Token::Dot && prior.end == tokens[index].start => {
                index -= 1;
            }
            _ => break,
        }
    }
    path.reverse();
    Some(MemberAccess {
        path,
        start: tokens[index].start,
    })
}

/// Completion items for the members of `access`. `tokens` and `offset` are
/// the current text's tokens and cursor; the constructor call that assigned a
/// graphics handle is read from them. `semantic` is the model the facts come
/// from and `fact_offset` the cursor in that model's text.
pub(crate) fn member_completions(
    access: &MemberAccess,
    semantic: Option<&AnalysisModel>,
    lowering: Option<&runmat_hir::LoweringResult>,
    tokens: &[SpannedToken],
    offset: usize,
    fact_offset: usize,
) -> Vec<CompletionItem> {
    let root = &access.path[0];
    // A graphics or app handle: the properties of the class its constructor
    // returns. Only the root carries a constructor.
    if access.path.len() == 1 {
        if let Some(constructor) = assigning_constructor(tokens, root, offset) {
            if let Some(items) = graphics_property_completions(&constructor) {
                return items;
            }
        }
    }
    let root_fact = semantic.and_then(|semantic| variable_fact(semantic, root, fact_offset));
    if root_fact.is_none() && !is_variable(semantic, root, fact_offset) {
        return namespace_completions(&access.path);
    }

    let mut fact = root_fact.cloned();
    for field in &access.path[1..] {
        fact = fact.as_ref().and_then(|fact| member_fact(fact, field));
    }
    match fact {
        Some(fact) => value_member_completions(&fact, lowering),
        None => Vec::new(),
    }
}

/// The variable `name` resolves to at `offset`: a variable of the enclosing
/// function, or a script variable outside every function.
fn variable_at<'a>(
    semantic: &'a AnalysisModel,
    name: &str,
    offset: usize,
) -> Option<&'a crate::core::semantic::model::VariableSymbol> {
    match semantic.function_at_offset(offset) {
        Some(function) => function.variables.get(name),
        None => semantic.globals.get(name),
    }
}

fn is_variable(semantic: Option<&AnalysisModel>, name: &str, offset: usize) -> bool {
    semantic.is_some_and(|semantic| variable_at(semantic, name, offset).is_some())
}

fn variable_fact<'a>(
    semantic: &'a AnalysisModel,
    name: &str,
    offset: usize,
) -> Option<&'a ValueFact> {
    let binding = variable_at(semantic, name, offset)?.binding;
    semantic
        .facts
        .as_ref()?
        .fact_at(binding, offset)?
        .fact
        .as_ref()
}

/// A hover on the member name of `a.b`. `hover` is `None` when the member is
/// not known; the caller then must not resolve the name as a variable.
pub(crate) struct MemberHover {
    pub hover: Option<String>,
}

/// The hover for `token` when it is the member name in `receiver.member`.
/// Returns `None` when `token` is not a member name.
pub(crate) fn member_hover(
    analysis: &crate::core::analysis::DocumentAnalysis,
    token: &SpannedToken,
) -> Option<MemberHover> {
    if !token.token.can_be_identifier() {
        return None;
    }
    let tokens = analysis.tokens.as_slice();
    let index = tokens
        .iter()
        .position(|candidate| candidate.start == token.start)?;
    let dot = index.checked_sub(1).map(|at| &tokens[at])?;
    if dot.token != Token::Dot || dot.end != token.start {
        return None;
    }
    let access = member_access_at(tokens, token.end)?;
    let semantic = analysis.semantic.as_ref();
    let root_is_variable = is_variable(semantic, &access.path[0], token.start);
    let items = member_completions(
        &access,
        semantic,
        analysis.lowering.as_ref(),
        tokens,
        token.start,
        token.start,
    );
    let owner = access.path.join(".");
    let hover = match items.iter().find(|item| item.label == token.lexeme) {
        Some(item) => {
            let detail = item.detail.as_deref().unwrap_or("member");
            let signature = match detail.split_once(": ") {
                Some((kind, ty)) => format!("{kind} {owner}.{}: {ty}", token.lexeme),
                None => format!("{detail} {owner}.{}", token.lexeme),
            };
            let mut value = format!("```runmat\n{signature}\n```\n");
            if let Some(Documentation::MarkupContent(docs)) = &item.documentation {
                value.push_str(&docs.value);
                value.push('\n');
            }
            Some(value)
        }
        // A member of a variable whose type is unknown here.
        None if root_is_variable => Some(format!(
            "```runmat\nmember {owner}.{}: unknown\n```\n",
            token.lexeme
        )),
        // A namespace or package path: builtin docs may still apply.
        None => None,
    };
    Some(MemberHover { hover })
}

fn member_fact(fact: &ValueFact, name: &str) -> Option<ValueFact> {
    match &fact.kind {
        ValueKindFact::Struct(structure) => structure.fields.get(name).cloned(),
        ValueKindFact::Object(object) => object.properties.get(name).cloned(),
        _ => None,
    }
}

fn value_member_completions(
    fact: &ValueFact,
    lowering: Option<&runmat_hir::LoweringResult>,
) -> Vec<CompletionItem> {
    match &fact.kind {
        ValueKindFact::Struct(structure) => structure
            .fields
            .iter()
            .map(|(name, field)| {
                member_item(
                    name,
                    CompletionItemKind::FIELD,
                    format!("field: {}", format_fact(Some(field))),
                    None,
                    0,
                )
            })
            .collect(),
        ValueKindFact::Object(object) => {
            let mut members: BTreeMap<String, CompletionItem> = object
                .properties
                .iter()
                .map(|(name, property)| {
                    (
                        name.clone(),
                        member_item(
                            name,
                            CompletionItemKind::PROPERTY,
                            format!("property: {}", format_fact(Some(property))),
                            None,
                            0,
                        ),
                    )
                })
                .collect();
            let declaration = object.class.as_ref().and_then(|class| {
                lowering?
                    .assembly
                    .classes
                    .iter()
                    .find(|candidate| candidate.declaration.id == *class)
                    .map(|candidate| &candidate.declaration)
            });
            if let Some(declaration) = declaration {
                add_class_members(&mut members, declaration);
            }
            let class_name = object
                .runtime_class
                .as_ref()
                .map(|class| class.display_name().to_string())
                .or_else(|| declaration.and_then(|declaration| declaration.name.display_name()));
            if let Some(class_name) = class_name {
                add_catalog_methods(&mut members, &class_name);
            }
            members.into_values().collect()
        }
        _ => Vec::new(),
    }
}

fn add_class_members(
    members: &mut BTreeMap<String, CompletionItem>,
    declaration: &runmat_types::ClassDeclaration,
) {
    use runmat_types::MemberAccess as Access;
    let class_name = declaration.name.display_name().unwrap_or_default();
    let short_name = class_name
        .rsplit('.')
        .next()
        .unwrap_or_default()
        .to_string();
    for property in &declaration.properties {
        if property.attributes.is_hidden || property.attributes.get_access != Access::Public {
            continue;
        }
        let name = property.name.to_string();
        members.entry(name.clone()).or_insert_with(|| {
            member_item(
                &name,
                CompletionItemKind::PROPERTY,
                format!("{class_name} property"),
                None,
                0,
            )
        });
    }
    for method in &declaration.methods {
        let name = method.name.to_string();
        if method.attributes.is_hidden
            || method.attributes.access != Access::Public
            || method.is_static
            || name.contains('.')
            || name == short_name
        {
            continue;
        }
        members.entry(name.clone()).or_insert_with(|| {
            member_item(
                &name,
                CompletionItemKind::METHOD,
                format!("{class_name} method"),
                None,
                1,
            )
        });
    }
}

/// Methods the builtin catalog registers as `Class.method`.
fn add_catalog_methods(members: &mut BTreeMap<String, CompletionItem>, class_name: &str) {
    let prefix = format!("{class_name}.");
    for entry in runmat_builtins::public_builtin_catalog_entries() {
        let Some(method) = entry.identity.name.strip_prefix(&prefix) else {
            continue;
        };
        if method.is_empty() || method.contains('.') || method.starts_with("subs") {
            continue;
        }
        members.entry(method.to_string()).or_insert_with(|| {
            member_item(
                method,
                CompletionItemKind::METHOD,
                crate::core::docs::catalog_completion_signature_label(entry)
                    .unwrap_or_else(|| format!("{class_name} method")),
                Some(entry.documentation.summary.to_string()),
                1,
            )
        });
    }
}

/// Members of a namespace such as `data.` or `containers.`: the catalog's
/// functions and nested namespaces under that prefix.
fn namespace_completions(path: &[String]) -> Vec<CompletionItem> {
    let prefix = format!("{}.", path.join("."));
    let mut members: BTreeMap<String, CompletionItem> = BTreeMap::new();
    for entry in runmat_builtins::public_builtin_catalog_entries() {
        if entry.descriptor.completion_policy
            == runmat_builtins::BuiltinCompletionPolicy::HiddenInternal
        {
            continue;
        }
        let Some(rest) = entry.identity.name.strip_prefix(&prefix) else {
            continue;
        };
        match rest.split_once('.') {
            Some((namespace, _)) => {
                members.entry(namespace.to_string()).or_insert_with(|| {
                    member_item(
                        namespace,
                        CompletionItemKind::MODULE,
                        format!("namespace {prefix}{namespace}"),
                        None,
                        1,
                    )
                });
            }
            None if !rest.is_empty() => {
                members.insert(
                    rest.to_string(),
                    member_item(
                        rest,
                        CompletionItemKind::FUNCTION,
                        crate::core::docs::catalog_completion_signature_label(entry)
                            .unwrap_or_else(|| entry.identity.name.to_string()),
                        Some(entry.documentation.summary.to_string()),
                        0,
                    ),
                );
            }
            None => {}
        }
    }
    members.into_values().collect()
}

/// The function whose call result was last assigned to `name` before
/// `offset`, as in `name = uigridlayout(...)` at the start of a statement.
fn assigning_constructor(tokens: &[SpannedToken], name: &str, offset: usize) -> Option<String> {
    let mut found = None;
    for (index, token) in tokens.iter().enumerate() {
        if token.start >= offset {
            break;
        }
        if token.token != Token::Ident || token.lexeme != name {
            continue;
        }
        let statement_start = index == 0
            || matches!(
                tokens[index - 1].token,
                Token::Newline | Token::Semicolon | Token::Comma
            );
        if !statement_start || tokens.get(index + 1).map(|t| &t.token) != Some(&Token::Assign) {
            continue;
        }
        // Any later assignment to the same name replaces what it holds.
        found = match (tokens.get(index + 2), tokens.get(index + 3)) {
            (Some(callee), next)
                if callee.token == Token::Ident
                    && next.is_none_or(|next| {
                        matches!(
                            next.token,
                            Token::LParen | Token::Newline | Token::Semicolon | Token::Comma
                        )
                    }) =>
            {
                Some(callee.lexeme.clone())
            }
            _ => None,
        };
    }
    found
}

/// Properties of the handle a graphics or app constructor returns, sorted by
/// name. App controls list the properties their catalog entry documents as
/// supported by `get`/`set`; figures, axes and lines list the properties the
/// runtime's `get` reports for them.
pub(crate) fn graphics_property_completions(constructor: &str) -> Option<Vec<CompletionItem>> {
    let (class_label, names) = graphics_properties(constructor)?;
    let mut names = names;
    names.sort_by_key(|name| name.to_ascii_lowercase());
    names.dedup();
    Some(
        names
            .iter()
            .map(|name| {
                member_item(
                    name,
                    CompletionItemKind::PROPERTY,
                    format!("{class_label} property"),
                    Some(format!(
                        "Get or set with `h.{name}`, `get(h, '{name}')` or `set(h, '{name}', value)`."
                    )),
                    0,
                )
            })
            .collect(),
    )
}

fn graphics_properties(constructor: &str) -> Option<(String, Vec<String>)> {
    const FIGURE: &[&str] = &[
        "Children",
        "Color",
        "CurrentAxes",
        "Name",
        "Number",
        "NumberTitle",
        "Parent",
        "Tag",
        "ThemeChangedFcn",
        "Type",
        "Units",
        "UserData",
        "Visible",
    ];
    const AXES: &[&str] = &[
        "Box",
        "CLim",
        "Children",
        "Colormap",
        "FontSize",
        "Grid",
        "InnerPosition",
        "Layout",
        "Legend",
        "MinorGrid",
        "NextPlot",
        "OuterPosition",
        "Parent",
        "Position",
        "Subtitle",
        "Title",
        "Type",
        "Units",
        "Visible",
        "XAxis",
        "XLabel",
        "XLim",
        "XScale",
        "XTick",
        "XTickMode",
        "YAxis",
        "YAxisLocation",
        "YDir",
        "YLabel",
        "YLim",
        "YScale",
        "YTick",
        "YTickMode",
        "ZLabel",
        "ZLim",
    ];
    const LINE: &[&str] = &[
        "Color",
        "DisplayName",
        "HandleVisibility",
        "LineStyle",
        "LineWidth",
        "Marker",
        "MarkerEdgeColor",
        "MarkerFaceColor",
        "MarkerSize",
        "Visible",
        "XData",
        "YData",
    ];
    let fixed = |label: &str, names: &[&str]| {
        Some((
            label.to_string(),
            names.iter().map(|name| name.to_string()).collect(),
        ))
    };
    match constructor {
        "figure" | "uifigure" | "gcf" => fixed("Figure", FIGURE),
        "axes" | "uiaxes" | "gca" | "subplot" | "nexttile" => fixed("Axes", AXES),
        "line" | "plot" | "plot3" => fixed("Line", LINE),
        _ => documented_properties(constructor).map(|names| (constructor.to_string(), names)),
    }
}

/// The property names in a catalog entry's "Supported properties: ..."
/// sentence, in order: the backticked names that start with a capital
/// letter. Quoted values such as `'fit'` are not names.
fn documented_properties(constructor: &str) -> Option<Vec<String>> {
    let entry = runmat_builtins::public_builtin_catalog_entry_by_name(constructor)?;
    let paragraph = entry
        .documentation
        .sections
        .iter()
        .flat_map(|section| section.paragraphs.iter())
        .find_map(|paragraph| {
            let start = paragraph.find("Supported properties:")?;
            Some(&paragraph[start..])
        })?;
    let sentence_end = paragraph.find(". ").unwrap_or(paragraph.len());
    let sentence = &paragraph[..sentence_end];
    let names: Vec<String> = sentence
        .split('`')
        .skip(1)
        .step_by(2)
        .filter(|name| {
            name.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                && name.chars().all(|c| c.is_ascii_alphanumeric())
        })
        .map(str::to_string)
        .collect();
    (!names.is_empty()).then_some(names)
}

fn member_item(
    name: &str,
    kind: CompletionItemKind,
    detail: String,
    documentation: Option<String>,
    group: u8,
) -> CompletionItem {
    CompletionItem {
        label: name.to_string(),
        kind: Some(kind),
        detail: Some(detail),
        documentation: documentation.map(|value| {
            Documentation::MarkupContent(MarkupContent {
                kind: MarkupKind::Markdown,
                value,
            })
        }),
        sort_text: Some(format!("{group}_{}", name.to_ascii_lowercase())),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_lexer::tokenize_detailed;

    fn access(text: &str) -> Option<MemberAccess> {
        member_access_at(&tokenize_detailed(text), text.len())
    }

    #[test]
    fn finds_the_receiver_after_a_dot_or_a_partial_name() {
        assert_eq!(access("plots.").unwrap().path, ["plots"]);
        assert_eq!(access("x = s.a.Ro").unwrap().path, ["s", "a"]);
        assert_eq!(access("x = s.a.Ro").unwrap().start, 4);
        assert_eq!(access("x = plots"), None);
        assert_eq!(access("x = (a)."), None);
        assert_eq!(access("x = 1 ."), None);
    }

    #[test]
    fn grid_layout_properties_come_from_its_catalog_entry() {
        let labels: Vec<String> = graphics_property_completions("uigridlayout")
            .expect("uigridlayout documents its properties")
            .into_iter()
            .map(|item| item.label)
            .collect();
        for expected in [
            "RowHeight",
            "ColumnWidth",
            "Padding",
            "RowSpacing",
            "ColumnSpacing",
            "Scrollable",
        ] {
            assert!(labels.iter().any(|label| label == expected), "{expected}");
        }
        assert!(!labels.iter().any(|label| label.contains('\'')));
    }

    #[test]
    fn every_app_constructor_documents_completable_properties() {
        for constructor in [
            "uibutton",
            "uilabel",
            "uicheckbox",
            "uieditfield",
            "uipanel",
            "uitab",
            "uitabgroup",
            "uibuttongroup",
            "uicontrol",
            "uimenu",
        ] {
            let items = graphics_property_completions(constructor)
                .unwrap_or_else(|| panic!("{constructor} lists no properties"));
            assert!(
                items.iter().any(|item| item.label == "Tag"),
                "{constructor}"
            );
        }
    }

    #[test]
    fn the_last_statement_assignment_names_the_constructor() {
        let text = "g = figure;\ng = uigridlayout(root, [2 2]);\ng.";
        let tokens = tokenize_detailed(text);
        assert_eq!(
            assigning_constructor(&tokens, "g", text.len()).as_deref(),
            Some("uigridlayout")
        );
        let text = "g = uigridlayout(root);\ng = g + 1;\ng.";
        let tokens = tokenize_detailed(text);
        assert_eq!(assigning_constructor(&tokens, "g", text.len()), None);
    }
}
