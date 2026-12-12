//! The CAD view cluster and the view commands of the 3D and drawing editors: selection filter,
//! visibility, standard views, configuration picker. The commands every design editor shares
//! (rebuild, display, grid, section, measure, fit, new study) are `runmat_design_commands::common`.

use super::*;
use EditorKind::*;
use SelectKind as K;

pub(super) const CAD_3D: &[EditorKind] = &[Part, Assembly];
/// The 3D editors plus the .fea study view, which shares their viewport toolbar.
const VIEW_3D: &[EditorKind] = &[Part, Assembly, Fea];

pub(super) fn add(catalog: &mut Catalog) {
    let mut commands = vec![
        cmd(
            "view.select-filter",
            "Selection filter",
            "select-filter",
            VIEW_3D,
        )
        .desc("Choose what clicks in the view select.")
        .kw(&["filter", "pick"])
        .inputs(vec![choice(
            "filter",
            "Select",
            &[
                ("any", "Anything"),
                ("body", "Bodies"),
                ("face", "Faces"),
                ("edge", "Edges"),
                ("vertex", "Vertices"),
                ("feature", "Features"),
                ("sketch", "Sketches"),
            ],
        )])
        .edit(view_action("select_filter")),
        cmd("view.visibility", "Visibility", "visibility", VIEW_3D)
            .desc("Hide or show the selected bodies, components or regions, or show everything again.")
            .kw(&["hide", "show", "unhide"])
            .inputs(vec![choice(
                "action",
                "Action",
                &[
                    ("hide", "Hide selected"),
                    ("show", "Show selected"),
                    ("show_all", "Show all"),
                ],
            )])
            .edit(view_action("visibility")),
        cmd("view.configuration", "Configuration", "configuration", CAD_3D)
        .desc("Switch the active configuration.")
        .kw(&["config", "variant", "design table"])
        .inputs(vec![text("configuration", "Configuration", None)])
        .edit(view_action("configuration")),
        cmd("view.display-state", "Display state", "visibility", &[Assembly])
            .desc("Apply a display state: hide the components it hides and show the rest.")
            .kw(&["display state", "hide", "show"])
            .inputs(vec![text("state", "Display state", None)
                .optional()
                .help("Its name; empty applies the selected display state's row.")])
            .on(&[K::DisplayState])
            .edit(view_action("display_state")),
        cmd("view.front", "Front", "view-front", VIEW_3D)
            .desc("Look at the model from the front.")
            .edit(view_action("front")),
        cmd("view.back", "Back", "view-back", VIEW_3D)
            .desc("Look at the model from the back.")
            .edit(view_action("back")),
        cmd("view.top", "Top", "view-top", VIEW_3D)
            .desc("Look at the model from the top.")
            .edit(view_action("top")),
        cmd("view.bottom", "Bottom", "view-bottom", VIEW_3D)
            .desc("Look at the model from the bottom.")
            .edit(view_action("bottom")),
        cmd("view.left", "Left", "view-left", VIEW_3D)
            .desc("Look at the model from the left.")
            .edit(view_action("left")),
        cmd("view.right", "Right", "view-right", VIEW_3D)
            .desc("Look at the model from the right.")
            .edit(view_action("right")),
        cmd("view.isometric", "Isometric", "view-iso", VIEW_3D)
            .desc("Look at the model from the isometric corner.")
            .kw(&["iso"])
            .edit(view_action("isometric")),
        cmd("view.perspective", "Perspective", "view-perspective", CAD_3D)
            .desc("Draw the view with perspective: nearer parts look larger.")
            .kw(&["projection", "camera"])
            .edit(view_action("perspective")),
        cmd("view.orthographic", "Orthographic", "view-orthographic", CAD_3D)
            .desc("Draw the view as a parallel projection, so sizes don't change with depth.")
            .kw(&["projection", "parallel", "camera"])
            .edit(view_action("orthographic")),
        cmd(
            "view.normal-to",
            "Normal to",
            "view-normal",
            &[Part, Assembly],
        )
        .desc("Look straight at the selected plane, face or sketch.")
        .when(any(vec![
            selected_one(&[K::Plane, K::Face, K::Sketch]),
            in_mode(&[EditMode::Sketch], "Select a plane or face"),
        ]))
        .edit(view_action("normal_to")),
        cmd(
            "view.representation",
            "Representation",
            "representation",
            &[Assembly],
        )
        .desc("Choose how components load and draw in this view.")
        .kw(&["rep", "lightweight", "envelope"])
        .when(unavailable(
            "Per-view representations aren't available yet. Set a component's representation in its Properties.",
        ))
        .inputs(vec![choice(
            "representation",
            "Representation",
            &[
                ("full", "Full"),
                ("display", "Display only"),
                ("envelope", "Envelope"),
                ("defeatured", "Defeatured"),
            ],
        )])
        .edit(view_action("representation")),
        cmd(
            "view.part-representation",
            "Representation",
            "representation",
            &[Part],
        )
        .desc("Draw one of the part's analysis representations (defeatured, mid-surface, beam), or the full design.")
        .kw(&["rep", "defeatured", "midsurface", "beam", "idealization"])
        .inputs(vec![text("representation", "Representation", Some("full"))])
        .edit(view_action("representation")),
        cmd(
            "view.working-set",
            "Working set",
            "working-set",
            &[Assembly],
        )
        .desc("Load only the selected components and what they touch.")
        .kw(&["isolate", "load"])
        .inputs(vec![
            picks("components", "Components", &[K::Occurrence]),
            flag("neighbors", "Include touching components", true),
        ])
        .edit(view_action("working_set")),
        cmd("assembly.options", "Options", "options", &[Assembly])
            .desc("Pick the product options and effectivity the assembly shows.")
            .kw(&["effectivity", "variant", "serial", "msn"])
            .inputs(vec![
                text("options", "Options", Some("engine=b")).optional().help(
                    "Each option and the value to show, as `engine=b, cabin=lux`; options left out keep theirs.",
                ),
                text("effectivity", "Effectivity", Some("MSN 42")).optional().help(
                    "The serial number to show, as `MSN 42` (or `LOT 3`).",
                ),
            ])
            .edit(edit(EditOp::Set, Section::Options).item("active")),
    ];
    for command in &mut commands {
        if command.edit.op == EditOp::View && command.inputs.is_empty() {
            command.preview = false;
        }
    }
    catalog.add_commands(commands);
    catalog.add_commands(super::fea::fea_commands());
    catalog.rows.push(super::fea::fea_rows());
}

/// The 3D view cluster (part, assembly, circuit 3D): display, filter, visibility, grid, section,
/// standard views, configuration, measure.
pub(super) fn cluster_3d(extra: Vec<RowItem>) -> Vec<RowItem> {
    let mut items = vec![
        variants(
            "view.display.menu",
            "Shaded",
            "display",
            "view.display",
            "style",
            &[
                ("shaded", "Shaded"),
                ("shaded_edges", "Shaded with edges"),
                ("xray", "X-ray edges"),
                ("wireframe", "Wireframe"),
                ("hidden_lines", "Hidden lines removed"),
            ],
        ),
        variants(
            "view.select-filter.menu",
            "Select",
            "select-filter",
            "view.select-filter",
            "filter",
            &[
                ("any", "Anything"),
                ("body", "Bodies"),
                ("face", "Faces"),
                ("edge", "Edges"),
                ("vertex", "Vertices"),
                ("feature", "Features"),
                ("sketch", "Sketches"),
            ],
        ),
        variants(
            "view.visibility.menu",
            "Visibility",
            "visibility",
            "view.visibility",
            "action",
            &[
                ("hide", "Hide selected"),
                ("show", "Show selected"),
                ("show_all", "Show all"),
            ],
        ),
        c("view.grid"),
        menu(
            "view.section.menu",
            "Section",
            "section",
            vec![e("view.section"), e("view.section-off")],
        ),
        menu(
            "view.orient.menu",
            "View",
            "view-iso",
            vec![
                e("view.isometric"),
                e("view.front"),
                e("view.back"),
                e("view.top"),
                e("view.bottom"),
                e("view.left"),
                e("view.right"),
                e("view.normal-to"),
                e("view.fit"),
                e("view.zoom-selection"),
                e("view.perspective"),
                e("view.orthographic"),
            ],
        ),
    ];
    items.extend(extra);
    items.push(c("view.measure"));
    items
}
