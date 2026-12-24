//! Board commands (§9.2) and the 3D tab (§9.3).

use super::CIRCUIT;

use runmat_design_commands::*;
use SelectKind as K;

/// The enclosure part Outline (From = Enclosure part) reads when its Part field is empty.
pub const ENCLOSURE_PART: &str = "enclosure.part";

pub(super) fn brd(id: &str, label: &str, icon: &str, desc: &str) -> CommandDescriptor {
    cmd(id, label, icon, CIRCUIT)
        .desc(desc)
        .kw(&["board", "pcb"])
        .when(has(Facet::Board))
}

pub(super) fn add_to(item: &str, section: Section) -> ModelEdit {
    edit(EditOp::Add, section).item(item)
}

/// Meander patterns for Tune length and Tune group.
const PATTERNS: &[(&str, &str)] = &[
    ("trombone", "Trombone"),
    ("accordion", "Accordion"),
    ("sawtooth", "Sawtooth"),
];

const RULES: &[(&str, &str)] = &[
    ("clearance", "Clearance"),
    ("width", "Width"),
    ("via", "Via"),
    ("diff_pair", "Differential pair"),
    ("length", "Length"),
    ("impedance", "Impedance"),
    ("plane", "Plane"),
    ("mask", "Solder mask"),
    ("silk", "Silkscreen"),
];

/// The board-house capability sets (`crate::capability::Capability`), word and label.
const CAPABILITIES: &[(&str, &str)] = &[
    (
        "standard",
        "Standard (0.15 mm track and space, 0.3 mm drill)",
    ),
    (
        "advanced",
        "Advanced (0.1 mm track and space, 0.2 mm drill)",
    ),
    ("hdi", "HDI (0.075 mm track and space, laser microvias)"),
];

/// Points clicked in the board view (`point:x,y` picks), in click order.
pub(super) fn points(label: &str, help: &str) -> Field {
    picks("points", label, &[K::Point])
        .drag(Manipulator::Point)
        .help(help)
}

pub(super) fn add(c: &mut Catalog) {
    // The copper layer an item goes on: the board's layers to choose from; the editor starts it
    // on the active layer.
    let layer = || {
        suggested_text("layer", "Layer", Some("F.Cu"), Suggest::Layers)
            .optional()
            .help("Empty: the top layer. The editor starts it on the active layer.")
    };
    c.add_commands(vec![
        brd("board.select", "Select", "select", "Select items on the board.").edit(view_action("select")),
        brd("board.move", "Move", "move", "Move components or copper; tracks follow where they can.")
            .inputs(vec![picks("items", "Items", &[K::Component, K::Track, K::Via, K::Zone]), offset("dx", "Delta X", 0.0).drag(Manipulator::Triad), offset("dy", "Delta Y", 0.0), angle("rotation", "Rotation", 0.0)])
            .when(selected(&[K::Component, K::Track, K::Via, K::Zone]))
            .preview()
            .edit(edit(EditOp::Set, Section::Placement).item("position")),
        brd("board.flip", "Flip", "flip", "Move components to the other side of the board, mirrored where they stand.")
            .kw(&["bottom side", "top side", "mirror"])
            .inputs(vec![picks("components", "Components", &[K::Component])])
            .when(selected(&[K::Component]))
            .preview()
            .edit(edit(EditOp::Set, Section::Placement).item("side")),
        brd("board.place", "Place", "component", "Place components from the schematic, all at once or one at a time.")
            .inputs(vec![radio("mode", "Place", &[("from_schematic", "From schematic"), ("single", "Single component")]), picks("components", "Components", &[K::Component]).shown("mode", &["single"]), choice("side", "Side", &[("top", "Top"), ("bottom", "Bottom")])])
            .preview()
            .edit(edit(EditOp::Set, Section::Placement).item("place")),
        brd("board.align", "Align", "align", "Align or distribute components.")
            .inputs(vec![choice("align", "Align", &[("left", "Left edges"), ("right", "Right edges"), ("top", "Top edges"), ("bottom", "Bottom edges"), ("center_x", "Horizontal centers"), ("center_y", "Vertical centers"), ("distribute_x", "Distribute horizontally"), ("distribute_y", "Distribute vertically")]), picks("components", "Components", &[K::Component])])
            .when(selected_at_least(&[K::Component], 2))
            .preview()
            .edit(edit(EditOp::Set, Section::Placement).item("align")),
        brd("board.room", "Room", "room", "Define a room that keeps a group of components together.")
            .inputs(vec![text("name", "Room", Some("power")), picks("components", "Components", &[K::Component]), points("Outline", "Click the room's corners, or leave empty to fit the components.").optional(), flag("keep_inside", "Keep components inside", true)])
            .edit(add_to("room", Section::Placement)),
        brd("board.route", "Route", "route", "Route a track interactively; walkaround now, push and shove later behind the same button.")
            .kw(&["track", "trace", "interactive route"])
            .inputs(vec![
                pick("net", "Net", &[K::Net, K::Pad, K::Track, K::Via]),
                points("Points", "Click the start, then each corner."),
                qty("width", "Width", "length", None)
                    .optional()
                    .positive()
                    .help("Empty: the net's width on this layer from its net class."),
                text("via", "Via", Some("0.3/0.6"))
                    .optional()
                    .help("Empty: the via the net's class sets."),
                layer(),
                choice("mode", "Mode", &[("walkaround", "Walkaround"), ("ignore", "Ignore obstacles"), ("stop", "Stop at obstacle")]),
                choice("corner", "Corners", &[("45", "45 degrees"), ("90", "90 degrees"), ("arc45", "45 degrees with arcs"), ("any", "Any angle")]),
            ])
            .preview()
            .edit(add_to("track", Section::Copper)),
        brd("board.diff-pair", "Diff pair", "diff-pair", "Route a differential pair together, at its gap from pad to pad.")
            .inputs(vec![
                pick("pair", "Pair", &[K::Net]),
                qty("width", "Width", "length", None).optional().help("Empty: the pair's width on this layer from its net class (its impedance target), else 0.12 mm or the board's minimum track width, whichever is wider."),
                qty("gap", "Gap", "length", None).optional().help("Empty: the pair's gap on this layer from its net class, else 0.15 mm or the board's minimum clearance, whichever is wider."),
                layer(),
            ])
            .preview()
            .edit(add_to("track_pair", Section::Copper)),
        brd("board.multi-route", "Multi-route", "multi-route", "Route several nets as a bus.")
            .inputs(vec![picks("nets", "Nets", &[K::Net, K::Pad]), qty("width", "Width", "length", Some(0.15)), qty("spacing", "Spacing", "length", Some(0.15)), layer()])
            .preview()
            .edit(add_to("track_bus", Section::Copper)),
        brd("board.tune-length", "Tune length", "tune-length", "Add meanders to a net's longest straight track until it meets its target length or delay.")
            .inputs(vec![
                pick("net", "Net", &[K::Net, K::Track]),
                radio("basis", "Target in", &[("length", "Length"), ("delay", "Delay")]),
                qty("target", "Target length", "length", Some(50.0)).shown("basis", &["length"]),
                qty("tolerance", "Tolerance", "length", Some(0.1)).shown("basis", &["length"]),
                qty("target_delay", "Target delay", "time", None).shown("basis", &["delay"]).help("For example 300 ps."),
                qty("tolerance_delay", "Tolerance", "time", None).optional().shown("basis", &["delay"]).help("Empty: 1 ps."),
                choice("pattern", "Pattern", PATTERNS),
            ])
            .preview()
            .edit(edit(EditOp::Edit, Section::Copper).item("tuning")),
        brd("board.tune-group", "Tune group", "tune-length", "Tune every short member of a matched-length group to the group's target length or delay.")
            .inputs(vec![text("group", "Group", None).help("The match_group name its rules give."), choice("pattern", "Pattern", PATTERNS)])
            .preview()
            .edit(edit(EditOp::Edit, Section::Copper).item("tuning")),
        brd("board.place-via", "Via", "via", "Place a via.")
            .inputs(vec![points("Location", "Click where the via goes; each click places one."), text("size", "Size", Some("0.3/0.6")).optional().help("Empty: the via the net's class sets."), pick("net", "Net", &[K::Net]).optional().help("Empty: the net of the copper under the via."), choice("span", "Span", &[("through", "Through"), ("blind", "Blind"), ("buried", "Buried"), ("micro", "Microvia")])])
            .preview()
            .edit(add_to("via", Section::Copper)),
        brd("board.stitch", "Stitch/shield", "stitch", "Stitch a pour with vias, or shield a net with a row of them.")
            .inputs(vec![radio("mode", "Mode", &[("stitch", "Stitch a pour"), ("shield", "Shield a net")]), pick("target", "Pour or net", &[K::Zone, K::Net]), text("shield_net", "Shield net", Some("GND")).shown("mode", &["shield"]), qty("pitch", "Pitch", "length", Some(1.5)), text("via", "Via", Some("0.3/0.6"))])
            .preview()
            .edit(add_to("via_array", Section::Copper)),
        brd("board.fanout", "BGA fanout", "fanout", "Fan out a component's pads to vias: BGA balls to the diagonals, other pads past their outer end.")
            .inputs(vec![picks("component", "Components", &[K::Component]), picks("nets", "Nets", &[K::Net]).optional().help("Empty: the nets poured on an inner layer."), flag("signals", "Fan out signal pads too", false), text("via", "Via", Some("0.2/0.45"))])
            .preview()
            .edit(add_to("fanout", Section::Copper)),
        brd("board.autoroute", "Autoroute", "route", "Route the unrouted connections of the picked nets, or of every net not on a plane.")
            .kw(&["auto route", "route all", "maze router"])
            .inputs(vec![
                picks("nets", "Nets", &[K::Net]).optional().help("Empty: every net with airwires that is not poured on an inner layer."),
                text("layers", "Layers", Some("F.Cu, B.Cu")).optional(),
                qty("width", "Width", "length", Some(0.2)).min(0.0).help("Nets whose class sets a track width use that."),
                text("via", "Via", Some("0.2/0.45")),
            ])
            .edit(add_to("track", Section::Copper)),
        brd("board.teardrops", "Teardrops", "teardrop", "Add or remove teardrops at pads and vias.")
            .inputs(vec![radio("action", "Action", &[("add", "Add"), ("remove", "Remove")]), flag("all", "Whole board", true)])
            .edit(edit(EditOp::Edit, Section::Copper).item("teardrops")),
        brd("board.pour", "Pour", "pour", "Draw a copper pour, repour, shelve or split a plane.")
            .inputs(vec![
                radio("action", "Action", &[("draw", "Draw pour"), ("repour", "Repour all"), ("shelve", "Shelve"), ("split_plane", "Split plane")]),
                pick("net", "Net", &[K::Net]).shown("action", &["draw", "split_plane"]),
                points("Outline", "Click the pour's corners, or the corners of the plane region to split off.").shown("action", &["draw", "split_plane"]),
                layer().shown("action", &["draw", "split_plane"]),
                qty("clearance", "Clearance", "length", Some(0.25)).shown("action", &["draw", "split_plane"]),
                choice("connect", "Pad connection", &[("relief", "Thermal relief"), ("relief-tht", "Thermal relief on through-hole pads, SMD solid"), ("solid", "Solid"), ("none", "None")]).shown("action", &["draw"]),
                count("priority", "Priority", 0, 0).shown("action", &["draw"]).help("Where pours overlap, the higher priority fills first."),
            ])
            .preview()
            .edit(add_to("zone", Section::Copper)),
        brd("board.fill", "Fill", "fill", "Draw a solid copper fill.")
            .inputs(vec![points("Outline", "Click the fill's corners."), pick("net", "Net", &[K::Net]).optional(), layer()])
            .edit(add_to("fill", Section::Copper)),
        brd("board.keepout", "Keepout", "keepout", "Draw an area where copper, vias or components may not go.")
            .inputs(vec![
                points("Outline", "Click the keepout's corners."),
                flag("tracks", "Keep out tracks", true),
                flag("vias", "Keep out vias", true),
                flag("pads", "Keep out pads", true),
                flag("pours", "Keep out pours", true),
                flag("components", "Keep out components", true),
                layer(),
            ])
            .edit(add_to("keepout", Section::Copper)),
        brd("board.dimension", "Dimension", "dimension", "Add a board dimension annotation.")
            .inputs(vec![points("Points", "Click the two ends, then where the dimension line goes.").optional(), picks("items", "Between", &[K::Pad, K::Track, K::Via, K::Component]).optional(), text("layer", "Layer", Some("Mech1"))])
            .edit(add_to("dimension", Section::Outline)),
        brd(
            "board.update-schematic",
            "Update schematic (back-annotate)",
            "sync",
            "Send board changes (renumbering, pin and gate swaps, footprints) back to the schematic; review each line.",
        )
        .kw(&["eco", "back annotate", "back-annotation", "swap", "renumber"])
        .inputs(vec![checklist("changes", "Changes to apply", &[K::EcoBackChange])])
        .when(has(Facet::PendingBackAnnotation))
        .on(&[K::EcoBackChange])
        .edit(edit(EditOp::Sync, Section::Components).item("back_annotation")),
        brd("board.drc", "DRC", "drc", "Run the design rule check (also runs live while editing).")
            .kw(&["design rule check", "clearance"])
            .inputs(vec![radio("scope", "Check", &[("all", "Whole board"), ("selection", "Selection")]), flag("live", "Live checking", true)])
            .edit(check("drc")),
        brd("board.rules", "Rules", "rules", "Add or edit a design rule: clearance, width, via, pair, length, impedance, plane, mask or silk.")
            .inputs(vec![
                choice("kind", "Rule", RULES),
                text("applies", "Applies to", Some(":net-class(power)")).help("A selector: :net-class(power), track:net(USB*), pad.smd, :layer(outer)."),
                text("value", "Value", Some("0.2 mm")).help("A length (0.2 mm, 8 mil); impedance in ohms (50 ohm); a via as drill/diameter (0.3 mm/0.6 mm)."),
                count("priority", "Priority", 1, 1),
                text("name", "Name", Some("power_width")).optional().help("Empty: named from its kind. A selected rule keeps its name, so it is replaced."),
            ])
            .on(&[K::Rule])
            .edit(add_to("rule", Section::Rules)),
        brd("board.capability", "Board house", "rules", "Load a board-house capability set: the fabrication limits every design rule falls back to.")
            .kw(&["capability", "fab house", "fabrication limits", "manufacturing limits", "hdi"])
            .inputs(vec![choice("capability", "Capability", CAPABILITIES)])
            .edit(edit(EditOp::Set, Section::Rules).item("limits")),
        brd("board.layer-stack", "Layer stack", "layers", "Edit the stackup, with the impedance calculator and thermal properties.")
            .kw(&["stackup", "impedance", "dielectric"])
            .inputs(vec![count("layers", "Copper layers", 4, 1), text("material", "Dielectric", Some("FR-4")), qty("thickness", "Board thickness", "length", Some(1.6)), qty("target_z", "Target impedance", "resistance", Some(50.0)).optional()])
            .edit(edit(EditOp::Set, Section::Stackup).item("stackup")),
        cmd("board.outline", "Outline", "outline", CIRCUIT)
            .desc("Draw the board outline, or take it from an enclosure part.")
            .kw(&["board shape", "edge cuts"])
            .inputs(vec![radio("source", "From", &[("draw", "Draw"), ("enclosure", "Enclosure part")]), points("Outline", "Click the board's corners.").shown("source", &["draw"]), text("part", "Part", Some(ENCLOSURE_PART)).optional().help("Empty: enclosure.part beside the circuit.").shown("source", &["enclosure"]), pick("face", "Face", &[K::Face]).shown("source", &["enclosure"])])
            .edit(add_to("outline", Section::Outline)),
        brd("board.panelize", "Panelize", "panel", "Step the board into a manufacturing panel.")
            .inputs(vec![count("columns", "Columns", 2, 1), count("rows", "Rows", 2, 1), qty("spacing", "Spacing", "length", Some(2.0)), choice("break", "Breakaway", &[("tabs", "Tabs with mouse bites"), ("v_score", "V-score")])])
            .when(has(Facet::BoardOutline))
            .edit(edit(EditOp::CreateFile, Section::Outline).item("panel")),
        brd("board.test-points", "Test points", "test-point", "Add test points on nets.")
            .inputs(vec![picks("nets", "Nets", &[K::Net]), choice("side", "Side", &[("bottom", "Bottom"), ("top", "Top")]), qty("diameter", "Pad diameter", "length", Some(1.0))])
            .edit(add_to("test_point", Section::Components)),
        brd("board.fab-outputs", "Fabrication outputs", "export", "Make the fabrication and assembly files for the board.")
            .kw(&["gerber", "odb++", "ipc-2581", "drill", "pick and place", "bom", "assembly drawing", "manufacturing", "fab house"])
            // The Desktop's panel holds the rest (outputs, layers, variants, folder, zip) from the
            // board's saved settings; the preset is the command's one input.
            .inputs(vec![choice(
                "preset",
                "Package",
                &[("fab_house", "Fab house"), ("assembly", "Assembly"), ("full", "Full package"), ("custom", "Custom")],
            )])
            .edit(export("fabrication")),
        brd("board.export", "Export STEP", "export", "Export the board and its components as a STEP model for mechanical design.")
            .kw(&["step", "3d model", "mcad", "enclosure", "mechanical", "ap242"])
            .inputs(vec![flag("copper", "Copper layers", false), flag("mask", "Solder mask", true), suggested_text("pose", "Pose", None, Suggest::Poses).optional().help("A flex board's fold state, or folded for every bend at its full angle. Empty: flat.")])
            .edit(export("step")),
        brd("board.to-enclosure", "To enclosure", "to-enclosure", "Place the board in an assembly and check its clearance.")
            .inputs(vec![text("assembly", "Assembly", Some("enclosure.assembly")), qty("clearance", "Minimum clearance", "length", Some(1.0))])
            .edit(edit(EditOp::CreateFile, Section::None).item("assembly_occurrence")),
        brd("board.clearance-3d", "Clearance", "clearance", "Check clearance between the board's parts and the enclosure.")
            .inputs(vec![qty("minimum", "Minimum clearance", "length", Some(1.0))])
            .edit(analyze("clearance")),
        // Tree actions.
        brd("board.highlight-net", "Highlight net", "net", "Highlight the net on the board and dim the rest.")
            .when(selected(&[K::Net, K::Track, K::Pad, K::Via]))
            .on(&[K::Net, K::Track, K::Pad, K::Via])
            .edit(view_action("highlight_net")),
        brd(
            "board.copy-room-formats",
            "Copy room formats",
            "room",
            "Copy one channel room's placement and routing into the other channels' rooms.",
        )
        .kw(&["multi-channel", "channel", "replicate", "room", "copy placement", "copy routing"])
        .inputs(vec![
            pick("source", "From room", &[K::Room]),
            picks("targets", "To rooms", &[K::Room])
                .optional()
                .help("Empty: every other room of the same repeated sheet."),
            flag("placement", "Copy placement", true),
            flag("routing", "Copy routing", true)
                .help("Replaces the routing on the matching nets inside each target room."),
            flag("pours", "Copy pours", true)
                .help("Replaces the pours on the matching nets inside each target room."),
            flag("room_shape", "Copy room shape", true),
            flag("rotate", "Turn about the board center", false)
                .help("For channels set around the board's center: each copy turns by the quarter turns between the rooms."),
        ])
        .when(selected(&[K::Room]))
        .on(&[K::Room])
        .edit(edit(EditOp::Set, Section::Placement).item("room_formats")),
        brd("board.lock", "Lock", "lock", "Lock components or copper so they don't move.")
            .when(selected(&[K::Component, K::Track, K::Via, K::Zone]))
            .on(&[K::Component, K::Track, K::Via, K::Zone])
            .edit(edit(EditOp::Set, Section::Placement).item("locked")),
    ]);
}

pub(super) fn tab() -> DomainTab {
    runmat_design_commands::tab(
        "board",
        "Board",
        vec![
            group(
                "select",
                "Select",
                vec![c("board.select"), c("board.move"), c("board.flip")],
            ),
            group(
                "place",
                "Place",
                vec![
                    variants(
                        "board.place.menu",
                        "Place",
                        "component",
                        "board.place",
                        "mode",
                        &[
                            ("from_schematic", "Place from schematic"),
                            ("single", "Place a component"),
                        ],
                    ),
                    variants(
                        "board.align.menu",
                        "Align",
                        "align",
                        "board.align",
                        "align",
                        &[
                            ("left", "Align left"),
                            ("right", "Align right"),
                            ("top", "Align top"),
                            ("bottom", "Align bottom"),
                            ("center_x", "Align horizontal centers"),
                            ("center_y", "Align vertical centers"),
                            ("distribute_x", "Distribute horizontally"),
                            ("distribute_y", "Distribute vertically"),
                        ],
                    ),
                    c("board.room"),
                    c("board.copy-room-formats"),
                ],
            ),
            group(
                "route",
                "Route",
                vec![
                    c("board.route"),
                    c("board.diff-pair"),
                    c("board.multi-route"),
                    c("board.tune-length"),
                    c("board.tune-group"),
                ],
            ),
            group(
                "vias",
                "Vias",
                vec![
                    c("board.place-via"),
                    c("board.stitch"),
                    c("board.fanout"),
                    c("board.teardrops"),
                ],
            ),
            group(
                "copper",
                "Copper",
                vec![
                    variants(
                        "board.pour.menu",
                        "Pour",
                        "pour",
                        "board.pour",
                        "action",
                        &[
                            ("draw", "Draw pour"),
                            ("repour", "Repour all"),
                            ("shelve", "Shelve pours"),
                            ("split_plane", "Split plane"),
                        ],
                    ),
                    c("board.fill"),
                    c("board.keepout"),
                ],
            ),
            group("annotate", "Annotate", vec![c("board.dimension")]),
            group(
                "sync",
                "Sync",
                vec![c("schematic.update-board"), c("board.update-schematic")],
            ),
            group(
                "rules",
                "Rules",
                vec![
                    // DRC runs at once: the menu's entries check the whole board or the selection.
                    variants(
                        "board.drc.menu",
                        "DRC",
                        "drc",
                        "board.drc",
                        "scope",
                        &[
                            ("all", "Check whole board"),
                            ("selection", "Check selection"),
                        ],
                    ),
                    variants(
                        "board.rules.menu",
                        "Rules",
                        "rules",
                        "board.rules",
                        "kind",
                        RULES,
                    ),
                    c("board.capability"),
                    c("board.layer-stack"),
                ],
            ),
            group(
                "board",
                "Board",
                vec![
                    variants(
                        "board.outline.menu",
                        "Outline",
                        "outline",
                        "board.outline",
                        "source",
                        &[
                            ("draw", "Draw outline"),
                            ("enclosure", "Outline from enclosure"),
                        ],
                    ),
                    c("board.panelize"),
                    c("board.test-points"),
                ],
            ),
            group(
                "outputs",
                "Outputs",
                vec![c("board.fab-outputs"), c("board.export")],
            ),
            super::flex::construction(),
            super::flex::folding(),
            group("mechanical", "Mechanical", vec![c("board.to-enclosure")]),
            group(
                "analysis",
                "Analysis",
                vec![variants(
                    "study.new.menu",
                    "New study",
                    "study",
                    "study.new",
                    "physics",
                    &[
                        ("thermal", "Thermal"),
                        ("ir_drop", "IR drop"),
                        ("warpage", "Warpage"),
                    ],
                )],
            ),
        ],
    )
}

pub(super) fn tab_3d() -> DomainTab {
    runmat_design_commands::tab(
        "3d",
        "3D",
        vec![
            group(
                "check",
                "Check",
                vec![c("board.fold-check"), c("board.clearance-3d")],
            ),
            group("outputs", "Outputs", vec![c("board.export")]),
        ],
    )
}
