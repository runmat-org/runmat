//! Right-click menus for part, assembly and drawing items (UI target decision 12), and the
//! commands only those menus reach, chosen per item kind.
//! Each menu is quick icon actions, grouped commands with `▸` submenus, then Agent ▸.

use super::*;
use EditorKind::*;
use SelectKind as K;

const P: &[EditorKind] = &[Part];
const A: &[EditorKind] = &[Assembly];
const D: &[EditorKind] = &[Drawing];

/// A submenu entry that runs `command` as is under its own label.
fn labeled(command: &str, label: &str) -> MenuEntry {
    MenuEntry {
        command: command.to_owned(),
        label: Some(label.to_owned()),
        values: Default::default(),
    }
}

pub(super) fn add(catalog: &mut Catalog) {
    let tree = &[K::Feature, K::Sketch];
    let shown = &[K::Feature, K::Sketch, K::Body];
    catalog.add_commands(vec![
        // Part.
        cmd("part.move-up", "Move up", "move-up", P)
            .desc("Move the feature one place earlier in the tree.")
            .when(selected_one(tree))
            .edit(edit(EditOp::Reorder, Section::Features).variant("direction", "up")),
        cmd("part.move-down", "Move down", "move-down", P)
            .desc("Move the feature one place later in the tree.")
            .when(selected_one(tree))
            .edit(edit(EditOp::Reorder, Section::Features).variant("direction", "down")),
        cmd(
            "part.parents-children",
            "Parents and children",
            "references",
            P,
        )
        .desc("List what the feature is built on and what is built on it.")
        .kw(&["dependencies", "references"])
        .when(selected_one(&[K::Feature, K::Sketch]))
        .edit(analyze("parents_children")),
        cmd("part.where-used", "Where used", "where-used", P)
            .desc(
                "Find the files and features that use this item, through references and publishes.",
            )
            .when(selected_one(&[K::Feature, K::Sketch, K::Body, K::Input]))
            .edit(analyze("where_used")),
        cmd("part.hide", "Hide/show", "hide", P)
            .desc("Hide the selected items in the view, or show them again.")
            .kw(&["visibility", "show"])
            .when(selected(shown))
            .edit(view_action("hide")),
        cmd("part.isolate", "Isolate", "isolate", P)
            .desc("Show only the selected items until isolate ends; a face, edge or vertex isolates its body.")
            .when(selected(&[
                K::Feature,
                K::Sketch,
                K::Body,
                K::Face,
                K::Edge,
                K::Vertex,
            ]))
            .edit(view_action("isolate")),
        cmd("part.edit-sketch-plane", "Edit plane", "plane", P)
            .desc("Move the sketch to another plane or planar face.")
            .inputs(vec![pick("plane", "Plane", &[K::Plane, K::Face])])
            .when(selected_one(&[K::Sketch]))
            .edit(edit(EditOp::Edit, Section::Sketch).item("plane")),
        cmd("part.section-here", "Section here", "section", P)
            .desc("Cut the view through the selected body, face or plane.")
            .when(selected_one(&[K::Body, K::Face, K::Plane]))
            .edit(view_action("section")),
        cmd("part.export-body", "Export body", "export", P)
            .desc("Write the selected bodies to a STEP or STL file.")
            .inputs(vec![choice(
                "format",
                "Format",
                &[("step", "STEP"), ("stl", "STL")],
            )])
            .when(selected(&[K::Body]))
            .edit(export("body")),
        // Assembly.
        cmd(
            "assembly.component-configuration",
            "Configuration",
            "configuration",
            A,
        )
        .desc("Use another configuration of the component's file.")
        .inputs(vec![text(
            "configuration",
            "Configuration",
            Some("default"),
        )])
        .when(selected(&[K::Occurrence]))
        .edit(edit(EditOp::Set, Section::Occurrences).item("configuration")),
        cmd("assembly.show-mates", "Show mates", "mate", A)
            .desc("Show the mates that hold the component in the Outline, filtered to it.")
            .when(selected_one(&[K::Occurrence]))
            .edit(view_action("show_mates")),
        cmd("assembly.flip-mate", "Flip", "flip", A)
            .desc("Flip the mate's alignment.")
            .when(selected(&[K::Mate]))
            .edit(edit(EditOp::Set, Section::Mates).item("flip")),
        cmd(
            "assembly.show-mate-entities",
            "Show entities",
            "highlight",
            A,
        )
        .desc("Highlight the faces, edges and connectors the mate uses.")
        .when(selected_one(&[K::Mate]))
        .edit(view_action("show_mate_entities")),
        // Drawing.
        cmd("drawing.view-scale", "Scale", "scale", D)
            .desc("Use the sheet scale or a custom scale for the view.")
            .inputs(vec![choice(
                "scale",
                "Scale",
                &[
                    ("sheet", "Sheet scale"),
                    ("1:1", "1:1"),
                    ("1:2", "1:2"),
                    ("1:5", "1:5"),
                    ("1:10", "1:10"),
                    ("2:1", "2:1"),
                ],
            )])
            .when(selected(&[K::View]))
            .edit(edit(EditOp::Set, Section::Views).item("scale")),
        cmd("drawing.view-display", "Display style", "display", D)
            .desc("Draw the view with hidden lines removed or visible, or shaded.")
            .inputs(vec![choice(
                "style",
                "Style",
                &[
                    ("hidden_removed", "Hidden lines removed"),
                    ("hidden_visible", "Hidden lines visible"),
                    ("shaded", "Shaded"),
                ],
            )])
            .when(selected(&[K::View]))
            .edit(edit(EditOp::Set, Section::Views).item("display")),
        cmd("drawing.view-label", "Label", "label", D)
            .desc("Relabel a section, detail or auxiliary view.")
            .inputs(vec![text("label", "Label", Some("A"))])
            .when(selected(&[K::View]))
            .edit(edit(EditOp::Set, Section::Views).item("label")),
        cmd("drawing.move", "Move", "move", D)
            .desc("Move views, annotations or tables to a picked point, or by a distance.")
            .inputs(vec![
                pick("to", "To", &[K::Point]).optional(),
                offset("dx", "Across", 0.0).optional(),
                offset("dy", "Up", 0.0).optional(),
            ])
            .when(selected(&[K::View, K::Annotation, K::Table]))
            .edit(edit(EditOp::Set, Section::Annotations).item("at")),
        cmd("drawing.align", "Align", "align", D)
            .desc("Line items up on the first one selected.")
            .inputs(vec![radio(
                "align",
                "Align",
                &[("horizontal", "Horizontally"), ("vertical", "Vertically")],
            )])
            .when(Predicate::Selection {
                kinds: vec![K::View, K::Annotation, K::Table],
                min: 2,
                max: None,
                reason: "Select two or more items".into(),
            })
            .edit(edit(EditOp::Set, Section::Annotations).item("align")),
        cmd("drawing.hide-view", "Hide", "hide", D)
            .desc("Hide the view on the sheet; its dimensions stay with it.")
            .when(selected(&[K::View]))
            .edit(edit(EditOp::Set, Section::Views).item("hidden")),
        // The canvas runs it: the command that made the annotation, table or sheet reopens,
        // filled from it, and Confirm changes that item in place (the drawing's side of the
        // part's Edit feature).
        cmd("drawing.edit", "Edit", "edit", D)
            .desc("Reopen the command that made the annotation, table or sheet, filled with its inputs.")
            .when(selected_one(&[K::Annotation, K::DrawingDimension, K::Table]))
            .on(&[K::Annotation, K::DrawingDimension, K::Table])
            .edit(view_action("edit_feature")),
        cmd("drawing.reattach", "Reattach", "reference", D)
            .desc("Attach the annotation to another edge, face or point.")
            .inputs(vec![pick(
                "target",
                "Attach to",
                &[K::Edge, K::Face, K::Vertex, K::Point],
            )])
            .when(selected_one(&[K::Annotation, K::DrawingDimension]))
            .edit(edit(EditOp::Set, Section::Annotations).item("attachment")),
        cmd("drawing.show-in-model", "Show in model", "open", D)
            .desc("Open the model with the annotated geometry selected.")
            .when(selected_one(&[K::Annotation, K::DrawingDimension, K::View]))
            .edit(view_action("show_in_model")),
    ]);

    // Appearance presets set a display color; the form takes any sRGB hex.
    let appearance = menu(
        "appearance",
        "Appearance",
        "appearance",
        vec![
            preset("manage.appearance", "Light grey", "color", "#C8CDD3"),
            preset("manage.appearance", "Dark grey", "color", "#4A4F57"),
            preset("manage.appearance", "Black", "color", "#1E1F22"),
            preset("manage.appearance", "Blue", "color", "#2F6DB5"),
            preset("manage.appearance", "Red", "color", "#B83A3A"),
            labeled("manage.appearance", "Edit appearance…"),
        ],
    );
    // Library materials (crate::model::materials::LIBRARY).
    let material = menu(
        "material",
        "Material",
        "material",
        vec![
            preset(
                "manage.material",
                "Aluminum 6061-T6",
                "material",
                "material.aluminum_6061_t6",
            ),
            preset(
                "manage.material",
                "Steel 1018",
                "material",
                "material.steel_1018",
            ),
            preset(
                "manage.material",
                "Stainless steel 304",
                "material",
                "material.stainless_304",
            ),
            preset("manage.material", "ABS", "material", "material.abs"),
            labeled("manage.material", "Edit material…"),
        ],
    );
    let configuration = menu(
        "component-configuration",
        "Configuration",
        "configuration",
        vec![
            preset(
                "assembly.component-configuration",
                "Default",
                "configuration",
                "default",
            ),
            labeled("assembly.component-configuration", "Choose…"),
        ],
    );
    let representation = choice_submenu(
        catalog,
        "component-representation",
        "Representation",
        "representation",
        "assembly.representation",
        "representation",
    );
    let scale = choice_submenu(
        catalog,
        "view-scale",
        "Scale",
        "scale",
        "drawing.view-scale",
        "scale",
    );
    let display = choice_submenu(
        catalog,
        "view-display",
        "Display style",
        "display",
        "drawing.view-display",
        "style",
    );

    // What every 3D pick offers for the view: hide or show what it belongs to, show everything
    // again, frame it, and measure from it.
    let visibility = || {
        variants(
            "context.visibility",
            "Visibility",
            "visibility",
            "view.visibility",
            "action",
            &[
                ("hide", "Hide selected"),
                ("show", "Show selected"),
                ("show_all", "Show all"),
            ],
        )
    };
    let look = || vec![c("view.zoom-selection"), c("view.measure")];

    catalog.context_menus.extend([
        // An assembly's sketch in its Outline.
        context_menu(
            K::Sketch,
            &[EditorKind::Assembly],
            &[
                "assembly.edit-sketch",
                "assembly.suppress",
                "assembly.delete",
                "design.show-source",
            ],
            vec![
                vec![c("assembly.edit-sketch")],
                vec![c("assembly.suppress"), c("assembly.delete")],
                vec![c("design.show-source"), c("design.copy-reference")],
            ],
        ),
        // An assembly feature (cut, hole, weld bead) in the assembly's Outline.
        context_menu(
            K::Feature,
            &[EditorKind::Assembly],
            &[
                "assembly.edit",
                "assembly.suppress",
                "assembly.delete",
                "design.show-source",
            ],
            vec![
                vec![c("assembly.edit"), c("assembly.feature")],
                vec![c("assembly.suppress"), c("assembly.delete")],
                vec![c("design.show-source"), c("design.copy-reference")],
            ],
        ),
        // Topology picked in a part's view: a face, an edge or a vertex.
        context_menu(
            K::Face,
            P,
            &[
                "part.isolate",
                "view.zoom-selection",
                "view.normal-to",
                "view.measure",
            ],
            vec![
                vec![c("view.normal-to"), c("part.section-here")],
                vec![c("part.isolate"), visibility()],
                look(),
                vec![c("design.copy-reference")],
            ],
        ),
        context_menu(
            K::Edge,
            P,
            &[
                "part.isolate",
                "view.zoom-selection",
                "view.measure",
                "design.copy-reference",
            ],
            vec![
                vec![c("part.isolate"), visibility()],
                look(),
                vec![c("design.copy-reference")],
            ],
        ),
        context_menu(
            K::Vertex,
            P,
            &[
                "part.isolate",
                "view.zoom-selection",
                "view.measure",
                "design.copy-reference",
            ],
            vec![
                vec![c("part.isolate"), visibility()],
                look(),
                vec![c("design.copy-reference")],
            ],
        ),
        sketch_entity_menu(EditorKind::Part, "part.delete"),
        sketch_entity_menu(EditorKind::Assembly, "assembly.delete"),
        context_menu(
            K::SketchPoint,
            &[EditorKind::Part, EditorKind::Assembly],
            &[
                "sketch.constraint",
                "view.zoom-selection",
                "view.measure",
                "design.copy-reference",
            ],
            vec![
                vec![c("sketch.constraint")],
                look(),
                vec![c("design.copy-reference")],
            ],
        ),
        context_menu(
            K::Plane,
            P,
            &[
                "view.normal-to",
                "part.section-here",
                "view.zoom-selection",
                "view.measure",
            ],
            vec![
                vec![c("view.normal-to"), c("part.section-here")],
                look(),
                vec![c("part.rename"), c("design.copy-reference")],
                vec![c("part.delete")],
            ],
        ),
        context_menu(
            K::Feature,
            P,
            &[
                "part.edit-feature",
                "part.edit-sketch",
                "part.suppress",
                "part.rollback-here",
                "part.isolate",
                "design.show-source",
            ],
            vec![
                vec![c("part.edit-feature"), c("part.edit-sketch")],
                vec![
                    c("part.suppress"),
                    c("part.unsuppress"),
                    c("part.rollback-here"),
                    c("part.rollback-end"),
                ],
                vec![
                    c("part.rename"),
                    c("design.show-source"),
                    c("part.move-up"),
                    c("part.move-down"),
                ],
                vec![c("part.parents-children"), c("part.where-used")],
                vec![c("part.hide"), c("part.isolate"), visibility()],
                look(),
                vec![c("design.copy-reference")],
                vec![c("part.delete")],
            ],
        ),
        context_menu(
            K::Sketch,
            P,
            &[
                "part.edit-sketch",
                "part.edit-sketch-plane",
                "part.hide",
                "sketch.fully-define",
                "sketch.check",
            ],
            vec![
                vec![c("part.edit-sketch"), c("part.edit-sketch-plane")],
                vec![c("part.hide"), c("part.isolate"), visibility()],
                look(),
                vec![c("sketch.fully-define"), c("sketch.check")],
                vec![
                    c("part.rename"),
                    c("design.show-source"),
                    c("design.copy-reference"),
                ],
                vec![c("part.delete")],
            ],
        ),
        context_menu(
            K::Body,
            P,
            &[
                "part.hide",
                "part.isolate",
                "manage.appearance",
                "part.section-here",
                "evaluate.mass-properties",
            ],
            vec![
                vec![c("part.hide"), c("part.isolate"), visibility()],
                vec![appearance, material],
                vec![c("part.body-move"), c("part.section-here")],
                look(),
                vec![c("evaluate.mass-properties")],
                vec![c("part.body-promote"), c("part.export-body")],
                vec![c("part.rename"), c("design.copy-reference")],
                vec![c("part.body-delete")],
            ],
        ),
        context_menu(
            K::Occurrence,
            A,
            &[
                "assembly.open",
                "assembly.edit-in-context",
                "assembly.hide",
                "assembly.isolate",
                "assembly.fix",
                "assembly.mate",
            ],
            vec![
                vec![
                    c("assembly.open"),
                    c("assembly.edit"),
                    c("assembly.edit-in-context"),
                ],
                vec![
                    c("assembly.hide"),
                    c("assembly.isolate"),
                    visibility(),
                    c("assembly.transparency"),
                ],
                look(),
                vec![c("assembly.fix"), configuration, representation],
                vec![c("assembly.replace"), c("assembly.pattern")],
                vec![c("assembly.mate"), c("assembly.show-mates")],
                vec![c("assembly.where-used"), c("design.copy-reference")],
                vec![c("assembly.delete")],
            ],
        ),
        context_menu(
            K::Mate,
            A,
            &[
                "assembly.edit-mate",
                "assembly.suppress",
                "assembly.flip-mate",
                "assembly.show-mate-entities",
            ],
            vec![
                vec![
                    c("assembly.edit-mate"),
                    c("assembly.suppress"),
                    c("assembly.flip-mate"),
                ],
                vec![c("assembly.show-mate-entities"), c("design.show-source")],
                look(),
                vec![c("assembly.delete")],
            ],
        ),
        context_menu(
            K::View,
            D,
            &[
                "drawing.edit-view",
                "drawing.projected",
                "drawing.section",
                "drawing.detail",
                "drawing.model-items",
                "drawing.hide-view",
            ],
            vec![
                vec![c("drawing.edit-view")],
                vec![
                    c("drawing.projected"),
                    c("drawing.section"),
                    c("drawing.detail"),
                ],
                vec![scale, display, c("drawing.view-label")],
                vec![c("drawing.move"), c("drawing.align")],
                vec![c("drawing.model-items"), c("drawing.show-in-model")],
                vec![c("drawing.hide-view"), c("design.copy-reference")],
                vec![c("drawing.delete")],
            ],
        ),
        context_menu(
            K::Annotation,
            D,
            &[
                "drawing.edit",
                "drawing.reattach",
                "drawing.show-in-model",
                "design.show-source",
                "design.copy-reference",
                "drawing.delete",
            ],
            vec![
                vec![c("drawing.edit"), c("drawing.reattach")],
                vec![c("drawing.move"), c("drawing.align")],
                vec![
                    c("drawing.show-in-model"),
                    c("design.show-source"),
                    c("design.copy-reference"),
                ],
                vec![c("drawing.delete")],
            ],
        ),
        context_menu(
            K::Table,
            D,
            &[
                "drawing.edit",
                "design.show-source",
                "design.copy-reference",
                "drawing.delete",
            ],
            vec![
                vec![c("drawing.edit")],
                vec![c("drawing.move"), c("drawing.align")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("drawing.delete")],
            ],
        ),
        // A sheet: Delete takes the sheet and everything drawn on it.
        context_menu(
            K::Sheet,
            D,
            &[
                "design.show-source",
                "design.copy-reference",
                "drawing.delete",
            ],
            vec![
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("drawing.delete")],
            ],
        ),
        // A part's 3D annotation and annotation view.
        context_menu(
            K::Annotation,
            P,
            &[
                "part.edit-feature",
                "view.zoom-selection",
                "design.show-source",
                "design.copy-reference",
                "part.delete",
            ],
            vec![
                vec![c("part.edit-feature")],
                vec![c("view.zoom-selection")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("part.delete")],
            ],
        ),
        context_menu(
            K::View,
            P,
            &[
                "part.edit-feature",
                "view.zoom-selection",
                "design.show-source",
                "design.copy-reference",
                "part.delete",
            ],
            vec![
                vec![c("part.edit-feature")],
                vec![c("view.zoom-selection")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("part.delete")],
            ],
        ),
    ]);
}

/// A sketch curve's or point entity's menu in `editor` (the Outline row, or a pick in sketch
/// mode): relations, construction, look, and Delete through the editor's own delete.
fn sketch_entity_menu(editor: EditorKind, delete: &str) -> ContextMenu {
    context_menu(
        K::SketchEntity,
        &[editor],
        &[
            "sketch.constraint",
            "sketch.construction",
            "view.zoom-selection",
            delete,
        ],
        vec![
            vec![c("sketch.constraint"), c("sketch.construction")],
            vec![c("view.zoom-selection"), c("view.measure")],
            vec![c("design.copy-reference")],
            vec![c(delete)],
        ],
    )
}
