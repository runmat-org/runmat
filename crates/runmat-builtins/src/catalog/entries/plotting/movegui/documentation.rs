use crate::*;

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("movegui"),
    slug: Some("movegui"),
    summary: "Move a Figure window to a position on the screen.",
    description: "Use `movegui(fig, 'northwest')` to move a Figure to the upper-left corner of the usable screen area. Use `movegui(fig)` to bring an off-screen Figure back into view.",
    related: &["figure", "uifigure", "get"],
    keywords: &["figure", "window", "screen", "position"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Choose the window and location",
            paragraphs: &[
                "Pass the Figure explicitly to move it without changing the current Figure. If you omit it, RunMat uses the ordinary callback Figure during its callback or the current ordinary Figure. Outside a callback, RunMat opens an ordinary Figure when there is none.",
                "Use `north`, `south`, `east`, `west`, `northeast`, `northwest`, `southeast`, `southwest`, or `center`. The default, `onscreen`, moves the window as little as possible to bring it into view.",
                "Use a two-element vector for pixel offsets. For example, `movegui(fig, [120 -40])` places the left edge 120 pixels from the left and the top edge 40 pixels below the top. A nonnegative vertical offset starts at the bottom; a negative horizontal offset starts at the right.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Window hosts",
            paragraphs: &[
                "RunMat moves windows through its native graphics host on Windows, macOS, and X11. A browser canvas, headless session, or Wayland window does not offer this placement control.",
                "Use a visible, restored window. Placement currently refuses maximized windows. On Windows, a move can be confirmed before `Position` can be updated on a mixed-DPI desktop.",
                "The call returns after the host observes the move. If RunMat loses contact with the selected window while moving it, the returned error can report that the move may already have taken effect.",
            ],
        },
    ],
    examples: &[],
    example_exemption: Some("The native window-manager fixture checks observed placement. The general documentation harness does not supply a desktop work area."),
    faqs: &[],
    links: &[
        BuiltinDocumentationLink { label: "figure", target: BuiltinDocumentationLinkTarget::Builtin("figure") },
        BuiltinDocumentationLink { label: "MATLAB R2026a movegui reference", target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/releases/R2026a/matlab/ref/movegui.html") },
    ],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Native Figure placement", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/context/native_graphics/window_placement.rs") }],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Exact Figure selection and call forms", location: "context::native_graphics::window_placement::tests::explicit_placement_dispatches_only_the_selected_live_figure" }],
        notes: &[],
    },
    introduced: Some("0.7.3"),
    status: Some(BuiltinDocumentationStatus::Partial),
};
