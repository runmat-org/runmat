//! The .fea study view's commands and rows. Loads, supports, thermal conditions, the mesh and
//! materials are edited in forms: each writes the study's source (or the `.module` a material is
//! declared in) through the language's structured edits, so the source stays the one record and
//! the Model view redraws after the study is checked again. Open source, the glyph toggles, Run and
//! Results don't change the file.

use super::*;
use EditorKind::*;
use SelectKind as K;

/// The faces, regions or bodies a load, support or local size applies to, picked in the view or
/// the Outline.
fn targets(label: &str) -> Field {
    picks("faces", label, &[K::Face, K::Region, K::Body]).help(
        "Pick faces in the view, or a region in the Outline. Faces with a CAD name, or unnamed faces, make a new region.",
    )
}

fn item_name(placeholder: &str) -> Field {
    text("name", "Name", Some(placeholder))
        .optional()
        .help("The name the source gives it; left empty, one is made from its kind")
}

const DIRECTIONS: &[(&str, &str)] = &[
    ("-y", "−Y"),
    ("y", "+Y"),
    ("-x", "−X"),
    ("x", "+X"),
    ("-z", "−Z"),
    ("z", "+Z"),
    ("normal_in", "Into the picked face"),
    ("normal_out", "Out of the picked face"),
    ("vector", "Vector"),
];

/// One component of a typed direction vector; the load's size comes from its magnitude field.
fn direction_component(id: &str, label: &str) -> Field {
    qty(id, label, "ratio", Some(0.0))
        .shown("direction", &["vector"])
        .help("The direction's component; the vector is scaled to the magnitude above")
}

pub(super) fn fea_commands() -> Vec<CommandDescriptor> {
    let source = |id: &str, label: &str, icon: &str, item: &str, desc: &str| {
        cmd(id, label, icon, &[Fea])
            .desc(desc)
            .edit(view_action(item))
    };
    let show = |id: &str, label: &str, icon: &str, item: &str, desc: &str| {
        cmd(id, label, icon, &[Fea])
            .desc(desc)
            .kw(&["show", "hide", "visibility", "symbols"])
            .inputs(vec![flag("show", label, true)])
            .edit(view_action(item))
    };
    vec![
        source(
            "fea.geometry",
            "Geometry",
            "body",
            "source_geometry",
            "Open the geometry declaration in Source: the CAD file and its named regions.",
        ),
        cmd("fea.materials", "Material", "material", &[Fea])
            .desc("Edit a material's properties, in the study or the module that declares it.")
            .kw(&[
                "density",
                "modulus",
                "poisson",
                "conductivity",
                "properties",
            ])
            .inputs(vec![
                pick("material", "Material", &[K::Material])
                    .help("Select the material in the Outline"),
                qty("mass_density", "Density", "density", None).optional(),
                qty("youngs_modulus", "Young's modulus", "modulus", None).optional(),
                qty("poisson_ratio", "Poisson's ratio", "ratio", None).optional(),
                qty(
                    "conductivity",
                    "Thermal conductivity",
                    "thermal_conductivity",
                    None,
                )
                .optional(),
                qty("specific_heat", "Specific heat", "specific_heat", None).optional(),
                qty(
                    "expansion_coefficient",
                    "Thermal expansion",
                    "expansion",
                    None,
                )
                .optional(),
            ])
            .edit(edit(EditOp::Set, Section::Materials).item("properties")),
        cmd("fea.assign-material", "Assign material", "material", &[Fea])
            .desc("Assign a material to the picked bodies or regions.")
            .kw(&["material", "assign", "body"])
            .inputs(vec![
                pick("material", "Material", &[K::Material])
                    .help("Select the material in the Outline"),
                picks("bodies", "Bodies", &[K::Body, K::Region]).help(
                    "Pick bodies in the view, or solid regions in the Outline. A body no region selects gets a new one.",
                ),
            ])
            .edit(edit(EditOp::Set, Section::Materials).item("assign")),
        source(
            "fea.source",
            "Open source",
            "source",
            "source",
            "Open the selected item's declaration in Source, or the study's.",
        ),
        cmd("fea.mesh", "Mesh settings", "settings", &[Fea])
            .desc("Set the mesh's element order, target size and deviation.")
            .kw(&["element", "size", "order", "refine"])
            .inputs(vec![
                radio(
                    "order",
                    "Order",
                    &[("linear", "Linear"), ("quadratic", "Quadratic")],
                ),
                qty("target_size", "Target size", "length", None).positive(),
                qty("maximum_deviation", "Maximum deviation", "length", None)
                    .positive()
                    .optional(),
                qty("maximum_grading_ratio", "Grading ratio", "ratio", None)
                    .min(1.0)
                    .optional(),
            ])
            .edit(edit(EditOp::Set, Section::Mesh).item("mesh")),
        cmd("fea.local-size", "Local size", "region", &[Fea])
            .desc("Refine the mesh on picked faces, edges or regions.")
            .kw(&["refine", "sizing", "local", "mesh control"])
            .inputs(vec![
                picks("faces", "Faces", &[K::Face, K::Edge, K::Region, K::Body])
                    .help("Pick faces in the view, or a region in the Outline"),
                qty("target_size", "Target size", "length", None).positive(),
                item_name("refine_faces"),
            ])
            .edit(edit(EditOp::Add, Section::Mesh).item("refine")),
        cmd("fea.loads", "Load", "pull", &[Fea])
            .desc("Apply a force, pressure, traction, moment or body force to picked faces.")
            .kw(&[
                "force",
                "pressure",
                "moment",
                "traction",
                "body force",
                "load",
            ])
            .inputs(vec![
                choice(
                    "type",
                    "Type",
                    &[
                        ("force", "Force"),
                        ("pressure", "Pressure"),
                        ("traction", "Traction"),
                        ("moment", "Moment"),
                        ("body_force", "Body force"),
                    ],
                ),
                targets("Faces"),
                qty("force", "Force", "force", Some(100.0)).shown("type", &["force"]),
                qty("pressure", "Pressure", "pressure", Some(1.0))
                    .shown("type", &["pressure", "traction"]),
                qty("moment", "Moment", "torque", Some(10.0)).shown("type", &["moment"]),
                qty("body_force", "Body force", "force_density", Some(1.0))
                    .shown("type", &["body_force"]),
                choice("direction", "Direction", DIRECTIONS)
                    .shown("type", &["force", "traction", "moment", "body_force"])
                    .help("An axis, the normal of the face picked in the view, or a vector"),
                direction_component("dx", "X component"),
                direction_component("dy", "Y component"),
                direction_component("dz", "Z component"),
                item_name("load_1"),
            ])
            .edit(edit(EditOp::Add, Section::Loads).item("load")),
        cmd("fea.support", "Support", "fix", &[Fea])
            .desc("Hold picked faces: fixed, symmetry or prescribed displacement.")
            .kw(&[
                "fixed",
                "constraint",
                "symmetry",
                "displacement",
                "boundary",
            ])
            .inputs(vec![
                choice(
                    "type",
                    "Type",
                    &[
                        ("fixed", "Fixed"),
                        ("symmetry", "Symmetry"),
                        ("prescribed", "Prescribed displacement"),
                    ],
                ),
                targets("Faces"),
                qty("ux", "X displacement", "length", None)
                    .optional()
                    .shown("type", &["prescribed"])
                    .help("Leave empty to keep X free"),
                qty("uy", "Y displacement", "length", None)
                    .optional()
                    .shown("type", &["prescribed"])
                    .help("Leave empty to keep Y free"),
                qty("uz", "Z displacement", "length", None)
                    .optional()
                    .shown("type", &["prescribed"])
                    .help("Leave empty to keep Z free"),
                item_name("support_1"),
            ])
            .edit(edit(EditOp::Add, Section::Loads).item("support")),
        cmd("fea.thermal", "Thermal condition", "heat", &[Fea])
            .desc("Set a temperature, heat flux or convection on picked faces.")
            .kw(&["temperature", "heat flux", "convection", "film", "thermal"])
            .inputs(vec![
                choice(
                    "type",
                    "Type",
                    &[
                        ("temperature", "Temperature"),
                        ("heat_flux", "Heat flux"),
                        ("convection", "Convection"),
                    ],
                ),
                targets("Faces"),
                qty(
                    "temperature",
                    "Temperature",
                    "absolute_temperature",
                    Some(293.15),
                )
                .shown("type", &["temperature"]),
                qty("heat_flux", "Heat flux", "heat_flux", Some(1000.0))
                    .shown("type", &["heat_flux"]),
                qty(
                    "coefficient",
                    "Film coefficient",
                    "heat_transfer_coefficient",
                    Some(25.0),
                )
                .shown("type", &["convection"]),
                qty(
                    "ambient_temperature",
                    "Ambient temperature",
                    "absolute_temperature",
                    Some(293.15),
                )
                .shown("type", &["convection"]),
                item_name("thermal_1"),
            ])
            .edit(edit(EditOp::Add, Section::Loads).item("thermal")),
        cmd("fea.edit", "Edit", "edit", &[Fea])
            .desc("Reopen the selected load, support, condition or local size in its form.")
            .edit(edit(EditOp::Edit, Section::Loads).item("item")),
        cmd("fea.delete", "Delete", "delete", &[Fea])
            .desc(
                "Remove the selected load, support, condition, local size or material assignment.",
            )
            .kw(&["remove"])
            .edit(edit(EditOp::Remove, Section::Loads).item("item")),
        show(
            "fea.show-loads",
            "Loads",
            "pull",
            "show_loads",
            "Show the load arrows and their values on the model.",
        ),
        show(
            "fea.show-supports",
            "Supports",
            "fix",
            "show_supports",
            "Show the ground symbols on held faces.",
        ),
        show(
            "fea.show-conditions",
            "Other conditions",
            "heat",
            "show_conditions",
            "Show thermal, electrical and other boundary symbols.",
        ),
        show(
            "fea.show-tints",
            "Region tints",
            "highlight",
            "show_tints",
            "Tint each loaded, held or bonded face by its role.",
        ),
        source(
            "fea.analysis",
            "Analysis",
            "study",
            "source_analysis",
            "Open the study's analysis, outputs and assessments in Source.",
        ),
        cmd("fea.run", "Run study", "simulate", &[Fea])
            .desc("Mesh and solve the study.")
            .kw(&["solve", "simulate", "start"])
            .edit(view_action("run")),
        cmd("fea.results", "Results", "visualization", &[Fea])
            .desc("Show the last run's result fields.")
            .kw(&["fields", "stress", "displacement"])
            .edit(view_action("results")),
    ]
}

/// The .fea study view's rows, built like the part editor's: tabs for setup, mesh, loads and
/// supports, the study and its results, and the 3D view cluster with the items a meshed study
/// supports. Visibility hides picked regions, or bodies when the filter selects bodies, and shows
/// or hides each kind of setup symbol. Results-only controls stay in the results view.
pub(super) fn fea_rows() -> EditorRows {
    let mut view_cluster = vec![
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
            ],
        ),
        variants(
            "view.select-filter.menu",
            "Select",
            "select-filter",
            "view.select-filter",
            "filter",
            &[("face", "Faces"), ("edge", "Edges"), ("body", "Bodies")],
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
                e("view.fit"),
            ],
        ),
        c("view.measure"),
    ];
    // Visibility also shows or hides each kind of setup symbol.
    if let Some(RowItem::Menu { entries, .. }) = view_cluster
        .iter_mut()
        .find(|item| matches!(item, RowItem::Menu { id, .. } if id == "view.visibility.menu"))
    {
        entries.extend(
            [
                "fea.show-loads",
                "fea.show-supports",
                "fea.show-conditions",
                "fea.show-tints",
            ]
            .map(e),
        );
    }
    let tabs = vec![
        tab(
            "setup",
            "Setup",
            vec![
                group(
                    "materials",
                    "Materials",
                    vec![c("fea.materials"), c("fea.assign-material")],
                ),
                group(
                    "declarations",
                    "Source",
                    vec![c("fea.geometry"), c("fea.source")],
                ),
            ],
        ),
        tab(
            "mesh",
            "Mesh",
            vec![group(
                "mesh",
                "Mesh",
                vec![c("fea.mesh"), c("fea.local-size")],
            )],
        ),
        tab(
            "loads",
            "Loads and supports",
            vec![
                group(
                    "add",
                    "Add",
                    vec![c("fea.loads"), c("fea.support"), c("fea.thermal")],
                ),
                group("edit", "Edit", vec![c("fea.edit"), c("fea.delete")]),
                group(
                    "show",
                    "Show",
                    vec![
                        c("fea.show-loads"),
                        c("fea.show-supports"),
                        c("fea.show-conditions"),
                        c("fea.show-tints"),
                    ],
                ),
            ],
        ),
        tab(
            "study",
            "Study",
            vec![group(
                "study",
                "Study",
                vec![c("fea.analysis"), c("fea.run")],
            )],
        ),
        tab(
            "results",
            "Results",
            vec![group("results", "Results", vec![c("fea.results")])],
        ),
    ];
    EditorRows {
        editor: Fea,
        mode: EditMode::Model,
        tabs,
        default_tab: "setup".to_owned(),
        view_cluster,
        document_bar: Vec::new(),
        shortcut_box: Vec::new(),
        mode_actions: Vec::new(),
    }
}
