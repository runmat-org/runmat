//! Finding declarations by path in the lossless tree.

use super::{fail, FeaEditError, FeaStep};
use crate::edit::{block_statements, remove_statement, TextEdit};
use crate::lexical::FeaTokenKind;
use crate::tree::{NodeKind, SyntaxNode};

/// The words that head a statement and its name: `load pod_inertia` is `("load",
/// Some("pod_inertia"))`, `structural.fixed { … }` is `("structural.fixed", None)`, `assign m to
/// geometry.a.region.b` is `("assign", Some("geometry.a.region.b"))`, `order = linear` is
/// `("order", None)`.
pub(super) fn head_of(node: &SyntaxNode) -> Option<(String, Option<String>)> {
    match node.kind() {
        NodeKind::Declaration => {
            let word = node.significant_tokens().next()?.text().to_owned();
            let name = node
                .child(NodeKind::Name)
                .map(|n| n.text().trim().to_owned());
            Some((word, name))
        }
        NodeKind::ModelDefinition => {
            let header = node.child(NodeKind::Header)?;
            let word = header.significant_tokens().next()?.text().to_owned();
            let name = header
                .child(NodeKind::Name)
                .map(|n| n.text().trim().to_owned());
            Some((word, name))
        }
        NodeKind::BlockStatement => {
            let words = words(&node.child(NodeKind::Header)?);
            let mut words = words.into_iter();
            let word = words.next()?;
            Some((word, words.next()))
        }
        NodeKind::AppliedLoad => Some((node.child(NodeKind::Name)?.text().trim().to_owned(), None)),
        NodeKind::PropertyAssignment => {
            let mut references = node.children_of(NodeKind::Reference);
            references.next()?;
            let target = compact(&references.next()?);
            Some(("assign".to_owned(), Some(target)))
        }
        NodeKind::Include => Some((
            "include".to_owned(),
            node.child(NodeKind::Reference).map(|r| compact(&r)),
        )),
        NodeKind::Assignment => Some((compact(&node.child(NodeKind::Path)?), None)),
        _ => None,
    }
}

/// A node's significant tokens with no spaces (`geometry.arm.region.pod`).
pub(super) fn compact(node: &SyntaxNode) -> String {
    node.significant_tokens()
        .map(|t| t.text().to_owned())
        .collect()
}

/// A header's words, a dotted path counting as one (`structural.fixed`, `refine holes`).
fn words(header: &SyntaxNode) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut joining = false;
    for token in header.significant_tokens() {
        let text = token.text().to_owned();
        if token.kind() == FeaTokenKind::Dot {
            if let Some(last) = out.last_mut() {
                last.push('.');
            }
            joining = true;
            continue;
        }
        if matches!(
            token.kind(),
            FeaTokenKind::Identifier | FeaTokenKind::Keyword(_)
        ) {
            match (joining, out.last_mut()) {
                (true, Some(last)) => last.push_str(&text),
                _ => out.push(text),
            }
        } else {
            // `region body : solid`: the role after the colon is not the name.
            out.push(String::new());
        }
        joining = false;
    }
    out.into_iter().filter(|w| !w.is_empty()).take(2).collect()
}

fn matches(node: &SyntaxNode, step: &FeaStep) -> bool {
    head_of(node).is_some_and(|(word, name)| {
        word == step.word && (step.name.is_none() || name.as_deref() == step.name.as_deref())
    })
}

/// The statements directly in `container`: a file's declarations, a block's statements.
fn statements(container: &SyntaxNode) -> Vec<SyntaxNode> {
    if container.kind() == NodeKind::SourceFile {
        return container
            .children()
            .filter(|c| c.kind() == NodeKind::Declaration)
            .collect();
    }
    block_statements(container)
}

/// The statement in `block` (a block or the file) whose head is `head`.
pub(super) fn find_in(block: &SyntaxNode, head: &FeaStep) -> Option<SyntaxNode> {
    statements(block).into_iter().find(|s| matches(s, head))
}

/// The `{ … }` body of a statement or declaration: its block, or a module material's record.
pub(super) fn body_of(node: &SyntaxNode) -> Option<SyntaxNode> {
    node.child(NodeKind::Block)
        .or_else(|| node.child(NodeKind::Record))
}

fn describe(path: &[FeaStep]) -> String {
    path.iter()
        .map(|s| match &s.name {
            Some(name) => format!("{} {name}", s.word),
            None => s.word.clone(),
        })
        .collect::<Vec<_>>()
        .join(" > ")
}

/// The statement at `path`, from the file's top level.
pub(super) fn node_at(root: &SyntaxNode, path: &[FeaStep]) -> Result<SyntaxNode, FeaEditError> {
    let mut container = root.clone();
    let mut found = None;
    for (index, step) in path.iter().enumerate() {
        let Some(node) = find_in(&container, step) else {
            return fail(format!("the file has no {}", describe(&path[..=index])));
        };
        if index + 1 < path.len() {
            container = match node.child(NodeKind::Block) {
                Some(block) => block,
                None => return fail(format!("{} has no block", describe(&path[..=index]))),
            };
        }
        found = Some(node);
    }
    match found {
        Some(node) => Ok(node),
        None => fail("the edit names no declaration"),
    }
}

/// The block statements go in at `path` (the file itself for an empty path).
pub(super) fn block_at(root: &SyntaxNode, path: &[FeaStep]) -> Result<SyntaxNode, FeaEditError> {
    if path.is_empty() {
        return Ok(root.clone());
    }
    let node = node_at(root, path)?;
    match node.child(NodeKind::Block) {
        Some(block) => Ok(block),
        None => fail(format!("{} has no block", describe(path))),
    }
}

/// When a removed statement is a load or excitation of a model, the `include`s of it in that
/// model's load cases go too: a case may not name a load that is gone.
pub(super) fn includes_of(source: &str, removed: &SyntaxNode, path: &[FeaStep]) -> Vec<TextEdit> {
    let Some(step) = path.last() else {
        return Vec::new();
    };
    let Some(name) = step.name.as_deref() else {
        return Vec::new();
    };
    if removed.kind() != NodeKind::ModelDefinition
        || !matches!(step.word.as_str(), "load" | "excitation")
    {
        return Vec::new();
    }
    let reference = format!("{}.{name}", step.word);
    let Some(model_block) = removed.parent() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for case in block_statements(&model_block) {
        if head_of(&case).is_some_and(|(word, _)| word == "load_case") {
            if let Some(block) = case.child(NodeKind::Block) {
                for statement in block_statements(&block) {
                    if head_of(&statement).is_some_and(|(word, name)| {
                        word == "include" && name.as_deref() == Some(reference.as_str())
                    }) {
                        out.push(remove_statement(source, &statement));
                    }
                }
            }
        }
    }
    out
}
