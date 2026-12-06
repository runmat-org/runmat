//! Member completion after `x.` and editing an incomplete member access.

use lsp_types::{CompletionItemKind, Position};
use runmat_lsp::core::analysis::{
    analyze_document_with_compat, completion_at, completion_with_last_good,
    diagnostics_for_document, hover_at, hover_with_last_good, CompatMode, LastGoodAnalysis,
};

const INCOMPLETE: &str = "RunMat:IncompleteMemberAccess";

/// The position just after the last occurrence of `needle`: the line being typed.
fn end_of(text: &str, needle: &str) -> Position {
    let offset = text.rfind(needle).expect("needle") + needle.len();
    let line = text[..offset].matches('\n').count() as u32;
    let column = offset - text[..offset].rfind('\n').map_or(0, |at| at + 1);
    Position::new(line, column as u32)
}

fn labels_at(text: &str, needle: &str) -> Vec<String> {
    let analysis = analyze_document_with_compat(text, CompatMode::Matlab);
    completion_at(text, &analysis, &end_of(text, needle))
        .into_iter()
        .map(|item| item.label)
        .collect()
}

const GRID: &str =
    "root = uifigure;\nplots = uigridlayout(root, [2 2]);\nplots.RowHeight = {30, '1x'};\nplots.\n";

#[test]
fn completion_after_a_grid_layout_lists_its_properties() {
    let analysis = analyze_document_with_compat(GRID, CompatMode::Matlab);
    let items = completion_at(GRID, &analysis, &end_of(GRID, "\nplots."));
    let labels: Vec<&str> = items.iter().map(|item| item.label.as_str()).collect();
    for expected in [
        "RowHeight",
        "ColumnWidth",
        "Padding",
        "RowSpacing",
        "ColumnSpacing",
    ] {
        assert!(
            labels.contains(&expected),
            "{expected} missing from {labels:?}"
        );
    }
    assert!(!labels.contains(&"plot"), "builtins are not members");
    let row_height = items.iter().find(|item| item.label == "RowHeight").unwrap();
    assert_eq!(row_height.kind, Some(CompletionItemKind::PROPERTY));
    assert!(row_height.detail.as_deref().unwrap().contains("property"));
    let mut sorted = items.clone();
    sorted.sort_by(|a, b| a.sort_text.cmp(&b.sort_text));
    assert_eq!(
        sorted.iter().map(|i| &i.label).collect::<Vec<_>>(),
        items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );
}

#[test]
fn completion_after_a_partial_member_name_keeps_the_receiver() {
    let text = "root = uifigure;\nplots = uigridlayout(root);\nplots.Ro";
    let labels = labels_at(text, "plots.Ro");
    assert!(labels.iter().any(|label| label == "RowHeight"));
}

#[test]
fn completion_after_a_struct_lists_its_fields() {
    // Field facts start from a struct value; a field assigned to a name with
    // no prior value gives no static fields yet.
    let text = "s = struct();\ns.alpha = 1;\ns.beta = 'two';\ns.\n";
    let analysis = analyze_document_with_compat(text, CompatMode::Matlab);
    let items = completion_at(text, &analysis, &end_of(text, "\ns."));
    let labels: Vec<&str> = items.iter().map(|item| item.label.as_str()).collect();
    assert_eq!(labels, ["alpha", "beta"]);
    assert!(items
        .iter()
        .all(|item| item.kind == Some(CompletionItemKind::FIELD)));
}

#[test]
fn completion_after_a_namespace_lists_its_functions() {
    let labels = labels_at("x = data.", "data.");
    assert!(labels.iter().any(|label| label == "create"), "{labels:?}");
}

#[test]
fn an_incomplete_member_access_keeps_the_rest_of_the_file_checked() {
    let text = "s.alpha = 1;\ns.\ny = definitely_missing_function(2);\n";
    let analysis = analyze_document_with_compat(text, CompatMode::Matlab);
    assert!(analysis.semantic.is_some(), "the file still lowers");
    let diagnostics = diagnostics_for_document(text, &analysis);
    let incomplete: Vec<_> = diagnostics
        .iter()
        .filter(|diagnostic| {
            matches!(&diagnostic.code, Some(lsp_types::NumberOrString::String(code)) if code == INCOMPLETE)
        })
        .collect();
    assert_eq!(incomplete.len(), 1, "{diagnostics:?}");
    assert_eq!(incomplete[0].range.start, Position::new(1, 1));
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.message.contains("definitely_missing_function")),
        "the real error below is still reported: {diagnostics:?}"
    );
    assert!(!diagnostics
        .iter()
        .any(|diagnostic| diagnostic.source.as_deref() == Some("runmat-parser")));
}

#[test]
fn a_file_that_does_not_parse_completes_from_the_last_good_analysis() {
    let good_text = "s = struct();\ns.alpha = 1;\ns.beta = 2;\nz = 1;\n";
    let good = analyze_document_with_compat(good_text, CompatMode::Matlab);
    let last_good = LastGoodAnalysis::retain(None, good_text, &good).expect("semantic model");
    let broken = "s = struct();\ns.alpha = 1;\ns.beta = 2;\nw = (1 + \ns.\nz = 1;\n";
    let analysis = analyze_document_with_compat(broken, CompatMode::Matlab);
    assert!(analysis.semantic.is_none());
    let labels: Vec<String> = completion_with_last_good(
        broken,
        Some(&analysis),
        Some(&last_good),
        &end_of(broken, "\ns."),
    )
    .into_iter()
    .map(|item| item.label)
    .collect();
    assert_eq!(labels, ["alpha", "beta"]);
    // Before the first analysis of the new text lands, the same answer.
    let pending: Vec<String> =
        completion_with_last_good(broken, None, Some(&last_good), &end_of(broken, "\ns."))
            .into_iter()
            .map(|item| item.label)
            .collect();
    assert_eq!(pending, ["alpha", "beta"]);
    let hover = hover_with_last_good(
        broken,
        Some(&analysis),
        Some(&last_good),
        &start_of(broken, "z = 1"),
    );
    assert!(
        hover.is_some(),
        "variable hover answers from the last good analysis"
    );
}

#[test]
fn offsets_map_through_an_edit() {
    let good_text = "a = 1;\nb = 2;\n";
    let good = analyze_document_with_compat(good_text, CompatMode::Matlab);
    let last_good = LastGoodAnalysis::retain(None, good_text, &good).unwrap();
    let current = "a = 1;\nXXXXb = 2;\n";
    assert_eq!(last_good.map_offset(current, 2), 2);
    assert_eq!(last_good.map_offset(current, 9), 7);
    assert_eq!(last_good.map_offset(current, 11), 7);
    assert_eq!(
        last_good.map_offset(current, current.len()),
        good_text.len()
    );
}

fn start_of(text: &str, needle: &str) -> Position {
    let offset = text.find(needle).expect("needle");
    let line = text[..offset].matches('\n').count() as u32;
    let column = offset - text[..offset].rfind('\n').map_or(0, |at| at + 1);
    Position::new(line, column as u32)
}

fn hover_text(text: &str, needle: &str) -> String {
    let analysis = analyze_document_with_compat(text, CompatMode::Matlab);
    let hover = hover_at(text, &analysis, &start_of(text, needle)).expect("hover");
    match hover.contents {
        lsp_types::HoverContents::Markup(markup) => markup.value,
        other => panic!("unexpected hover {other:?}"),
    }
}

#[test]
fn a_member_name_inside_a_function_hovers_as_the_member() {
    // `ax3` in `ui.ax3` is a field of the parameter `ui`; the script variable
    // `ax3` is neither the member nor in scope inside the function.
    let text = "root = uifigure;\nax3 = uiaxes(root);\nui.ax3 = ax3;\nsolveBoard(ui);\n\
                function solveBoard(ui)\nshading(ui.ax3, 'interp');\nend\n";
    let hover = hover_text(text, "ax3, 'interp'");
    assert!(hover.contains("ui.ax3"), "{hover}");
    assert!(!hover.contains("global"), "{hover}");
    assert!(!hover.contains("Script variable"), "{hover}");
}

#[test]
fn a_struct_field_hovers_with_its_type() {
    let text = "s = struct();\ns.count = 3;\ny = s.count;\n";
    let hover = hover_text(text, "count;");
    assert!(hover.contains("field s.count: double"), "{hover}");
}

#[test]
fn script_variables_and_declared_globals_have_their_own_labels() {
    let text = "x = 1;\nglobal g\ng = 2;\ny = x + g;\n";
    let script = hover_text(text, "x + g");
    assert!(script.contains("variable x:"), "{script}");
    assert!(
        script.contains("Script variable in the base workspace."),
        "{script}"
    );
    assert!(!script.contains("global"), "{script}");
    let global = hover_text(text, "g;\n");
    assert!(global.contains("global g:"), "{global}");
}

#[test]
fn a_global_declared_in_a_function_hovers_as_global() {
    let text = "f();\nfunction f()\nglobal counter\ncounter = 1;\nend\n";
    let hover = hover_text(text, "counter = 1");
    assert!(hover.contains("global counter:"), "{hover}");
}

#[test]
fn a_script_variable_is_not_in_scope_inside_a_function() {
    let text = "limit = 4;\nf();\nfunction f()\ndisp(limit)\nend\n";
    let hover = {
        let analysis = analyze_document_with_compat(text, CompatMode::Matlab);
        hover_at(text, &analysis, &start_of(text, "limit)"))
    };
    let value = hover.map(|hover| match hover.contents {
        lsp_types::HoverContents::Markup(markup) => markup.value,
        _ => String::new(),
    });
    assert!(
        value
            .as_deref()
            .is_none_or(|value| !value.contains("Script variable")),
        "{value:?}"
    );
}

#[test]
fn a_grid_layout_variable_hovers_with_its_class_and_completes_its_properties() {
    let text = "root = uifigure;\nside = uigridlayout(root, [3 1]);\nside.\n";
    let shown = "root = uifigure;\nside = uigridlayout(root, [3 1]);\ndisp(side)\n";
    let hover = hover_text(shown, "side)");
    assert!(
        hover.contains("object<matlab.ui.container.GridLayout>"),
        "{hover}"
    );
    let labels = labels_at(text, "\nside.");
    assert!(
        labels.iter().any(|label| label == "RowHeight"),
        "{labels:?}"
    );
}
