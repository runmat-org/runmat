//! App constructors accept every container MATLAB admits as their parent, so
//! the editor must not underline `uiaxes(grid)` or `uilabel(tab)`, and must
//! still report a parent that is a plain component such as a button.
use runmat_lsp::core::analysis::{
    analyze_document_with_compat, diagnostics_for_document, CompatMode,
};

/// Builds each container class MATLAB accepts as a component parent.
const SETUP: &str = "root = uifigure;
grid = uigridlayout(root, [2 2]);
panel = uipanel(root);
group = uibuttongroup(root);
tabs = uitabgroup(root);
tab = uitab(tabs);
menu = uimenu(root);
cm = uicontextmenu(root);
button = uibutton(root);
";

const COMPONENTS: &[&str] = &[
    "uiaxes",
    "uipanel",
    "uibutton",
    "uilabel",
    "uicheckbox",
    "uieditfield",
    "uicontrol",
    "uitabgroup",
    "uibuttongroup",
    "uigridlayout",
];

fn parent_diagnostics(text: &str) -> Vec<String> {
    let analysis = analyze_document_with_compat(text, CompatMode::default());
    diagnostics_for_document(text, &analysis)
        .into_iter()
        .filter_map(|diagnostic| match diagnostic.code {
            Some(lsp_types::NumberOrString::String(code)) if code.ends_with("-PARENT") => {
                Some(format!("{code}: {}", diagnostic.message))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn app_constructors_accept_every_matlab_container_parent() {
    let mut calls = Vec::new();
    for component in COMPONENTS {
        for parent in ["root", "grid", "panel", "group", "tab"] {
            calls.push(format!("x = {component}({parent});"));
        }
    }
    calls.push("t = uitab(tabs);".into());
    calls.extend(["root", "menu", "cm"].map(|parent| format!("m = uimenu({parent});")));
    calls.push("c = uicontextmenu(root);".into());
    calls.push("a = axes(panel);".into());
    calls.push("a = axes(grid);".into());
    for call in calls {
        let text = format!("{SETUP}{call}\n");
        let diagnostics = parent_diagnostics(&text);
        assert!(diagnostics.is_empty(), "{call}: {diagnostics:?}");
    }
}

#[test]
fn app_constructors_report_a_component_parent() {
    let mut calls: Vec<_> = COMPONENTS
        .iter()
        .map(|component| (format!("x = {component}(button);"), component.to_string()))
        .collect();
    calls.push(("t = uitab(panel);".into(), "uitab".into()));
    calls.push(("m = uimenu(panel);".into(), "uimenu".into()));
    calls.push(("c = uicontextmenu(panel);".into(), "uicontextmenu".into()));
    for (call, name) in calls {
        let text = format!("{SETUP}{call}\n");
        let code = format!("RM-CATALOG-{}-PARENT", name.to_ascii_uppercase());
        let diagnostics = parent_diagnostics(&text);
        assert!(
            diagnostics.iter().any(|d| d.starts_with(&code)),
            "expected {code} for {call}, got {diagnostics:?}"
        );
    }
}
