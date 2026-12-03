use crate::*;

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("waitfor"),
    slug: Some("waitfor"),
    summary: "Pause the program until an object closes or one of its properties changes.",
    description: "Use `waitfor(fig)` to pause until a Figure closes, `waitfor(obj, 'Value')` to pause until a property changes, and `waitfor(obj, 'Value', 1)` to pause until it has a given value. Callbacks keep running while the program waits.",
    related: &["figure", "uifigure", "drawnow"],
    keywords: &["waitfor", "wait", "block", "pause", "figure", "callback", "app"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Calling forms",
            paragraphs: &[
                "`waitfor(obj)` returns when `obj` is deleted, for example when the user closes its Figure window.",
                "`waitfor(obj, propname)` returns when the value of `propname` changes, or when `obj` is deleted.",
                "`waitfor(obj, propname, propvalue)` returns when `propname` changes to `propvalue`, or when `obj` is deleted. If the property already equals `propvalue`, the call returns at once.",
                "If `obj` is already closed, deleted or not a valid handle, `waitfor` returns immediately. Property names ignore case and surrounding spaces.",
                "If the property name is invalid for `obj`, execution stays blocked with no error until `obj` is deleted. Press Ctrl-C, stop the run, or cancel it to end such a wait.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Objects and properties",
            paragraphs: &[
                "Figures: closing the window, and the `Name`, `NumberTitle`, `Visible`, `Tag` and `Position` properties.",
                "Axes and UIAxes: deletion and axis properties such as `XLim`, `YLim`, `ZLim`, `CLim`, `XTick`, `YTick`, `XTickLabel`, `YTickLabel` and `FontSize`.",
                "App controls: deletion and `Value` (check boxes, state buttons, text and numeric edit fields), `Text` (labels, buttons and check boxes), `Limits` (numeric edit fields), `Visible`, `Enable`, `Tag` and `HandleVisibility`.",
                "Classic `uicontrol` objects: deletion, `Value` of check boxes and toggle buttons (the `Min` or `Max` value that `get` reports), `String` (including the committed text of an edit box), `Visible`, `Enable`, `Tag` and `HandleVisibility`.",
                "Plot objects such as lines, surfaces, text, patches and images: deletion and any property that `get` reads. Each committed change is compared, so a value that matches only briefly still ends the wait.",
                "Tables created with `uitable`: deletion and `Data`.",
                "Handle objects of your own classes: deletion and any public property. For a `Dependent` property, `waitfor` runs its get method again after each change to the object and compares the result.",
                "Menus and grid layout options report `UnsupportedObject`; wait on their Figure instead.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Hosts",
            paragraphs: &[
                "RunMat Desktop and the CLI with a native window wait on the Figure window; the browser runtime waits on its canvas. While the program waits, the host keeps processing callbacks, so a button callback can set the property or close the Figure that ends the wait. A `waitfor` inside a callback pauses that callback in the same way, and callbacks from later clicks run while it waits.",
                "A session without a graphics host, such as a headless CLI run, cannot change a live Figure or app control, so `waitfor` on a live graphics object reports that the graphics presentation host is unavailable. A closed or invalid handle still returns immediately.",
                "Parallel workers have no wait owner for handle objects and report an error.",
            ],
        },
    ],
    examples: &[],
    example_exemption: Some("Each example waits for a person to click or close a window. Native and browser tests drive those events through test hosts."),
    faqs: &[],
    links: &[
        BuiltinDocumentationLink { label: "uifigure", target: BuiltinDocumentationLinkTarget::Builtin("uifigure") },
        BuiltinDocumentationLink { label: "MATLAB R2026a waitfor reference", target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/waitfor.html") },
    ],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "waitfor router", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/plotting/ops/waitfor_builtin.rs") }],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Public waitfor forms", location: "builtins::plotting::waitfor_builtin::tests" }],
        notes: &[],
    },
    introduced: Some("0.7.3"),
    status: Some(BuiltinDocumentationStatus::Partial),
};
