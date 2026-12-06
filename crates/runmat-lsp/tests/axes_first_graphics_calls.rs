//! MATLAB graphics functions accept an axes (or uiaxes) handle as their first
//! argument. The editor's static checker must accept those calls and still
//! report a real arity error after the target.
use runmat_lsp::core::analysis::{
    analyze_document_with_compat, diagnostics_for_document, CompatMode,
};

const AXES_FIRST_CALLS: &[&str] = &[
    "shading(TARGET, 'interp');",
    "axis(TARGET, 'equal');",
    "axis(TARGET, [0 1 0 1]);",
    "axis(TARGET, 'off');",
    "lim = axis(TARGET);",
    "grid(TARGET, 'on');",
    "grid(TARGET, 'minor');",
    "grid(TARGET);",
    "box(TARGET, 'on');",
    "box(TARGET);",
    "colormap(TARGET, 'parula');",
    "cmap = colormap(TARGET);",
    "colorbar(TARGET);",
    "colorbar(TARGET, 'off');",
    "hold(TARGET, 'on');",
    "view(TARGET, 3);",
    "view(TARGET, 45, 30);",
    "xlim(TARGET, [0 1]);",
    "ylim(TARGET, [0 1]);",
    "zlim(TARGET, [0 1]);",
    "caxis(TARGET, [0 1]);",
    "clim(TARGET, [0 1]);",
    "daspect(TARGET, [1 1 1]);",
    "ratio = daspect(TARGET);",
    "title(TARGET, 'Response');",
    "subtitle(TARGET, 'Detail');",
    "xlabel(TARGET, 'Time');",
    "ylabel(TARGET, 'Value');",
    "zlabel(TARGET, 'Height');",
    "legend(TARGET, 'a');",
    "legend(TARGET, 'off');",
    "hidden(TARGET, 'on');",
    "xline(TARGET, 1);",
    "yline(TARGET, 0.5, '--');",
    "xticks(TARGET, [0 1]);",
    "xscale(TARGET, 'log');",
    "text(TARGET, 0, 0, 'origin');",
    "surf(TARGET, magic(3));",
    "plot(TARGET, 1:3, 4:6);",
    "cla(TARGET);",
];

/// A numeric axes from `gca`, a uiaxes object, a uiaxes in an app struct
/// field and a uiaxes in a grid layout: the ways an axes target reaches these calls in scripts.
const TARGETS: &[(&str, &str)] = &[
    ("ax = gca;\n", "ax"),
    ("fig = uifigure;\nax = uiaxes(fig);\n", "ax"),
    ("fig = uifigure;\nui.ax3 = uiaxes(fig);\n", "ui.ax3"),
    (
        "root = uifigure;\nplots = uigridlayout(root, [2 2]);\nax3 = uiaxes(plots);\n",
        "ax3",
    ),
];

fn catalog_diagnostics(text: &str) -> Vec<String> {
    let analysis = analyze_document_with_compat(text, CompatMode::default());
    diagnostics_for_document(text, &analysis)
        .into_iter()
        .filter_map(|diagnostic| match diagnostic.code {
            Some(lsp_types::NumberOrString::String(code)) if code.starts_with("RM-CATALOG-") => {
                Some(format!("{code}: {}", diagnostic.message))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn axes_first_graphics_calls_have_no_catalog_diagnostics() {
    for (setup, target) in TARGETS {
        for call in AXES_FIRST_CALLS {
            let text = format!("{setup}{}\n", call.replace("TARGET", target));
            let diagnostics = catalog_diagnostics(&text);
            assert!(
                diagnostics.is_empty(),
                "unexpected diagnostics for:\n{text}{diagnostics:?}"
            );
        }
    }
}

#[test]
fn arity_errors_after_an_axes_target_are_still_reported() {
    for (setup, target) in TARGETS {
        for (call, code) in [
            (
                "shading(TARGET, 'interp', 'flat');",
                "RM-CATALOG-SHADING-ARITY",
            ),
            ("shading(TARGET);", "RM-CATALOG-SHADING-ARITY"),
            ("grid(TARGET, 'on', 'off');", "RM-CATALOG-GRID-ARITY"),
            ("box(TARGET, 'on', 'off');", "RM-CATALOG-BOX-ARITY"),
            ("axis(TARGET, 'equal', 'tight');", "RM-CATALOG-AXIS-ARITY"),
            ("grid(TARGET, 'sideways');", "RM-CATALOG-GRID-ARGUMENT"),
        ] {
            // A struct field has no static kind, so a lone `shading(ui.ax3)`
            // may be `shading(mode)` with a text mode in the field. Only an
            // argument known to be a handle or axes object proves the mode is
            // missing.
            if call == "shading(TARGET);" && target.contains('.') {
                continue;
            }
            let text = format!("{setup}{}\n", call.replace("TARGET", target));
            let diagnostics = catalog_diagnostics(&text);
            assert!(
                diagnostics
                    .iter()
                    .any(|diagnostic| diagnostic.starts_with(code)),
                "expected {code} for:\n{text}got {diagnostics:?}"
            );
        }
    }
}
