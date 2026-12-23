//! Right-click menus for circuit components, nets and rooms (UI target decision 12), in the schematic
//! and on the board alike, and the commands only those menus reach.

use super::CIRCUIT;
use runmat_design_commands::*;
use SelectKind as K;

/// A submenu entry that runs `command` as is under its own label.
fn labeled(command: &str, label: &str) -> MenuEntry {
    MenuEntry {
        command: command.to_owned(),
        label: Some(label.to_owned()),
        values: Default::default(),
    }
}

/// What Edit reopens a command on ([`crate::runtime::edit_form`]).
const EDITABLE: &[SelectKind] = &[
    K::Component,
    K::Net,
    K::Track,
    K::Via,
    K::Zone,
    K::Rule,
    K::SheetSymbol,
    K::BoardOutline,
    K::Room,
    K::Keepout,
    K::Dimension,
    K::Annotation,
    K::Pad,
    K::Port,
    K::NoErc,
    K::PowerPort,
    K::Directive,
    K::Bus,
    K::Harness,
    K::NetLabel,
    K::Wire,
    K::Analysis,
    K::Probe,
    K::BoardArea,
    K::Bend,
    K::Folding,
    K::FoldState,
    K::Coverlay,
    K::Stiffener,
    K::Tape,
];

/// The menu entry that reopens the item's command, under the item's own label ("Edit track").
fn edit_entry(id: &str, label: &str) -> RowItem {
    menu(id, label, "edit", vec![labeled("circuit.edit", label)])
}

/// The menu of a flex item: reopen its command, the commands that act on it, and delete it.
fn flex_menu(kind: SelectKind, edit: &str, more: &[&str]) -> ContextMenu {
    let mut quick = vec!["circuit.edit"];
    quick.extend(more);
    quick.extend([
        "design.show-source",
        "design.copy-reference",
        "circuit.delete",
    ]);
    let mut first = vec![edit_entry(&edit.to_lowercase().replace(' ', "-"), edit)];
    first.extend(more.iter().map(|id| c(id)));
    context_menu(
        kind,
        CIRCUIT,
        &quick,
        vec![
            first,
            vec![c("design.show-source"), c("design.copy-reference")],
            vec![c("circuit.delete")],
        ],
    )
}

pub(super) fn add(catalog: &mut Catalog) {
    let one = &[K::Component];
    catalog.add_commands(vec![
        // The canvas runs it: the command that changes the item reopens, filled from it, and
        // Confirm changes the item in place (the request's `replace`).
        cmd("circuit.edit", "Edit", "edit", CIRCUIT)
            .desc("Reopen the command that changes the item, filled with what it has now.")
            .when(selected_one(EDITABLE))
            .on(EDITABLE)
            .edit(view_action("edit_feature")),
        cmd("circuit.change-part", "Change part", "replace", CIRCUIT)
            .desc("Replace the component's part with another from the pool; pins map by name.")
            .inputs(vec![text("part", "Part", Some("TPS62130RGTR"))])
            .when(selected(one))
            .edit(edit(EditOp::Set, Section::Components).item("part")),
        cmd("circuit.footprint", "Footprint", "footprint", CIRCUIT)
            .desc("Use another of the part's footprints.")
            .inputs(vec![text("footprint", "Footprint", Some("QFN-16"))])
            .when(selected(one))
            .edit(edit(EditOp::Set, Section::Components).item("footprint")),
        cmd("circuit.edit-value", "Edit value", "edit", CIRCUIT)
            .desc("Set the component's value with its unit and tolerance.")
            .kw(&["resistance", "capacitance", "tolerance"])
            .inputs(vec![text("value", "Value", Some("10 kΩ ± 1%"))])
            .when(selected_one(one))
            .edit(edit(EditOp::Set, Section::Components).item("value")),
        cmd("circuit.swap-pins", "Swap pins/gates", "swap", CIRCUIT)
            .desc("Swap equivalent pins or gates to shorten routes; the schematic follows.")
            .inputs(vec![
                radio("swap", "Swap", &[("pins", "Pins"), ("gates", "Gates")]),
                text("pins", "Pins", Some("1, 2"))
                    .help("Two pins of one gate with the same swap group in the part.")
                    .shown("swap", &["pins"]),
                text("gates", "Gates", Some("A, B"))
                    .help("Two gates with the same swap group in the part.")
                    .shown("swap", &["gates"]),
            ])
            .when(selected_one(one))
            .edit(edit(EditOp::Set, Section::Components).item("swap")),
        cmd("circuit.fitted", "Fitted", "variant", CIRCUIT)
            .desc("Fit, leave out or substitute the component in the current variant.")
            .inputs(vec![
                choice(
                    "fitting",
                    "In this variant",
                    &[
                        ("fitted", "Fitted"),
                        ("not_fitted", "Not fitted"),
                        ("alternate", "Alternate part"),
                    ],
                ),
                text("part", "Alternate part", Some("C0805-10U")).shown("fitting", &["alternate"]),
                text("variant", "Variant", Some("lite"))
                    .optional()
                    .help("Empty: the variant being viewed, or the circuit's only variant."),
            ])
            .when(selected(one))
            .edit(edit(EditOp::Set, Section::Components).item("fitting")),
        cmd(
            "circuit.locate",
            "Locate on board/schematic",
            "cross-probe",
            CIRCUIT,
        )
        .desc("Jump to the item in the other view and frame it.")
        .when(selected_one(&[K::Component, K::Net]))
        .edit(view_action("locate")),
        cmd("circuit.net-class", "Net class", "net-class", CIRCUIT)
            .desc("Put the nets in a net class; its rules apply on the board.")
            .inputs(vec![text("class", "Net class", Some("power"))
                .help("A class the circuit doesn't have yet is added; default takes the nets out of their class.")])
            .when(selected(&[K::Net]))
            .edit(edit(EditOp::Set, Section::Nets).item("class")),
        cmd("circuit.rename-net", "Rename", "rename", CIRCUIT)
            .desc("Rename the net; labels and ports follow.")
            .inputs(vec![text("name", "Name", Some("VBUS"))])
            .when(selected_one(&[K::Net]))
            .edit(edit(EditOp::Rename, Section::Nets)),
        cmd("circuit.edit-net", "Edit net", "edit", CIRCUIT)
            .desc("Rename the net or put it in another net class.")
            .inputs(vec![
                text("name", "Name", Some("VBUS")),
                text("class", "Net class", None)
                    .optional()
                    .help("Empty: the net keeps its class. The class must be one of the circuit's net classes."),
            ])
            .when(selected_one(&[K::Net]))
            .edit(edit(EditOp::Set, Section::Nets).item("name")),
        cmd("board.edit-track", "Edit track", "edit", CIRCUIT)
            .desc("Change the track's width or move it to another copper layer.")
            .inputs(vec![
                qty("width", "Width", "length", Some(0.25)),
                text("layer", "Layer", None)
                    .optional()
                    .help("Empty: the track stays on its layer."),
            ])
            .when(selected_one(&[K::Track]))
            .edit(edit(EditOp::Set, Section::Copper).item("track")),
        cmd("board.edit-via", "Edit via", "edit", CIRCUIT)
            .desc("Change the via's pad diameter or drill.")
            .inputs(vec![
                qty("diameter", "Diameter", "length", Some(0.6)),
                qty("drill", "Drill", "length", Some(0.3)),
            ])
            .when(selected_one(&[K::Via]))
            .edit(edit(EditOp::Set, Section::Copper).item("via")),
        cmd("board.edit-zone", "Edit pour", "edit", CIRCUIT)
            .desc("Change the pour's net, layer, clearance, pad connection or priority.")
            .inputs(vec![
                text("net", "Net", None)
                    .optional()
                    .help("Empty: the pour keeps its net."),
                suggested_text("layer", "Layer", None, Suggest::Layers)
                    .optional()
                    .help("Empty: the pour stays on its layer."),
                qty("clearance", "Clearance", "length", Some(0.25)),
                choice(
                    "connect",
                    "Pad connection",
                    &[
                        ("relief", "Thermal relief"),
                        ("relief_tht", "Thermal relief on through-hole pads, SMD solid"),
                        ("solid", "Solid"),
                        ("none", "None"),
                    ],
                ),
                count("priority", "Priority", 0, 0)
                    .help("Where pours overlap, the higher priority fills first."),
            ])
            .when(selected_one(&[K::Zone]))
            .edit(edit(EditOp::Set, Section::Copper).item("zone")),
        cmd(
            "schematic.edit-sheet-symbol",
            "Edit sheet symbol",
            "edit",
            CIRCUIT,
        )
        .desc("Rename the sheet symbol, point it at another sheet or change its channels.")
        .inputs(vec![
            text("name", "Instance", Some("pwr")),
            text("sheet", "Sheet", Some("power"))
                .optional()
                .help("Empty: the symbol keeps its sheet. A sheet the file doesn't have is added empty."),
            count("channels", "Channels", 1, 1),
        ])
        .when(selected_one(&[K::SheetSymbol]))
        .edit(edit(EditOp::Set, Section::Components).item("instance")),
        cmd("circuit.net-length", "Length", "measure", CIRCUIT)
            .desc("Report the net's routed and unrouted length.")
            .when(selected(&[K::Net]))
            .edit(analyze("net_length")),
        cmd(
            "simulate.probe-net",
            "Probe in simulation",
            "probe",
            CIRCUIT,
        )
        .desc("Plot the net's voltage when the simulation section runs.")
        .when(selected_one(&[K::Net]))
        .edit(edit(EditOp::Add, Section::Studies).item("probe")),
        cmd(
            "simulate.probe-pin",
            "Probe current in simulation",
            "probe",
            CIRCUIT,
        )
        .desc("Plot the current into the pin when the simulation section runs.")
        .when(selected_one(&[K::Pin]))
        .edit(edit(EditOp::Add, Section::Studies).item("probe")),
        cmd("board.route-net", "Route net", "route", CIRCUIT)
            .desc("Route the net's open connections with the interactive router.")
            .when(selected(&[K::Net]))
            .edit(edit(EditOp::Add, Section::Copper).item("track")),
    ]);

    let change = menu(
        "change-part",
        "Change part",
        "replace",
        vec![labeled("circuit.change-part", "Change part…")],
    );
    let footprint = menu(
        "footprint",
        "Footprint",
        "footprint",
        vec![
            labeled("circuit.footprint", "Choose footprint…"),
            labeled("library.open-part", "Edit in the part…"),
        ],
    );
    let fitted = choice_submenu(
        catalog,
        "fitted",
        "Fitted",
        "variant",
        "circuit.fitted",
        "fitting",
    );
    let class = menu(
        "net-class",
        "Net class",
        "net-class",
        vec![
            preset("circuit.net-class", "Default", "class", "default"),
            preset("circuit.net-class", "Power", "class", "power"),
            labeled("circuit.net-class", "Choose…"),
        ],
    );

    catalog.context_menus.extend([
        context_menu(
            K::Component,
            CIRCUIT,
            &[
                "circuit.cross-probe",
                "circuit.edit",
                "library.open-part",
                "board.lock",
                "circuit.locate",
            ],
            vec![
                vec![c("circuit.cross-probe"), c("circuit.locate")],
                vec![
                    edit_entry("edit-component", "Edit component"),
                    c("library.open-part"),
                    change,
                    footprint,
                    c("circuit.edit-value"),
                ],
                vec![c("circuit.swap-pins"), c("board.lock"), fitted],
                vec![
                    c("schematic.copy"),
                    c("design.show-source"),
                    c("design.copy-reference"),
                ],
                vec![c("circuit.delete")],
            ],
        ),
        // A pin: wire from it, take it off its net, name or close it.
        context_menu(
            K::Pin,
            CIRCUIT,
            &[
                "schematic.place-wire",
                "schematic.disconnect",
                "schematic.net-label",
                "schematic.power-port",
            ],
            vec![
                vec![c("schematic.place-wire"), c("schematic.disconnect")],
                vec![
                    c("schematic.net-label"),
                    c("schematic.power-port"),
                    c("schematic.no-erc"),
                ],
                vec![c("simulate.probe-pin")],
                vec![c("design.copy-reference")],
            ],
        ),
        // A design rule: edit it in Rules (the panel starts from what it writes), or delete it.
        context_menu(
            K::Rule,
            CIRCUIT,
            &[
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                // One labeled entry shows as that entry: "Edit rule", not the command's "Edit".
                vec![edit_entry("edit-rule", "Edit rule")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        // The board outline: redraw it in Outline, or delete it.
        context_menu(
            K::BoardOutline,
            CIRCUIT,
            &[
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-outline", "Edit outline")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        // A simulation's analysis or probe: reopen the command that wrote it, or delete it.
        context_menu(
            K::Analysis,
            CIRCUIT,
            &[
                "circuit.edit",
                "simulate.run",
                "simulate.monte-carlo",
                "simulate.temperature",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-analysis", "Edit analysis")],
                vec![
                    c("simulate.run"),
                    c("simulate.monte-carlo"),
                    c("simulate.temperature"),
                ],
                vec![c("circuit.delete")],
            ],
        ),
        context_menu(
            K::Probe,
            CIRCUIT,
            &[
                "circuit.edit",
                "simulate.run",
                "simulate.probe",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-probe", "Edit probe")],
                vec![c("simulate.run"), c("simulate.probe")],
                vec![c("circuit.delete")],
            ],
        ),
        context_menu(
            K::Room,
            CIRCUIT,
            &[
                "board.copy-room-formats",
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![
                    edit_entry("edit-room", "Edit room"),
                    c("board.copy-room-formats"),
                ],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        context_menu(
            K::Keepout,
            CIRCUIT,
            &[
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-keepout", "Edit keepout")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        flex_menu(K::BoardArea, "Edit region", &["board.split-region"]),
        flex_menu(K::Bend, "Edit bend", &["board.reverse-bend"]),
        flex_menu(K::Folding, "Edit folding order", &[]),
        flex_menu(K::FoldState, "Edit fold state", &[]),
        flex_menu(K::Coverlay, "Edit coverlay", &["board.coverlay-window"]),
        flex_menu(K::Stiffener, "Edit stiffener", &[]),
        flex_menu(K::Tape, "Edit tape", &[]),
        context_menu(
            K::Stackup,
            CIRCUIT,
            &[
                "board.region",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![c("board.region")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        context_menu(
            K::Dimension,
            CIRCUIT,
            &[
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-dimension", "Edit dimension")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        // A pad: a test point's (Test points places one) reopens or goes; a component's pad
        // says to edit its component.
        context_menu(
            K::Pad,
            CIRCUIT,
            &[
                "circuit.edit",
                "board.highlight-net",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-test-point", "Edit test point")],
                vec![c("board.highlight-net"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        // A sheet's port: a sheet symbol's entry, or a port of the root sheet.
        context_menu(
            K::Port,
            CIRCUIT,
            &[
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-port", "Edit port")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        // A pin's power port.
        context_menu(
            K::PowerPort,
            CIRCUIT,
            &[
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-power-port", "Edit power port")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        // A differential pair, a blanket, or a net's class or parameters.
        context_menu(
            K::Directive,
            CIRCUIT,
            &[
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-directive", "Edit directive")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        // A bus and a harness: Edit reopens Bus or Harness filled from it.
        context_menu(
            K::Bus,
            CIRCUIT,
            &[
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-bus", "Edit bus")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        context_menu(
            K::Harness,
            CIRCUIT,
            &[
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-harness", "Edit harness")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        // A net's label: Edit reopens Net label with the name and the net.
        context_menu(
            K::NetLabel,
            CIRCUIT,
            &[
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-net-label", "Edit net label")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        // A wire drawn by hand (its path recorded).
        context_menu(
            K::Wire,
            CIRCUIT,
            &[
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-wire", "Edit wire")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        // A pin's No-ERC mark.
        context_menu(
            K::NoErc,
            CIRCUIT,
            &[
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-no-erc", "Edit mark")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        // A schematic note (Text places one).
        context_menu(
            K::Annotation,
            CIRCUIT,
            &[
                "circuit.edit",
                "design.show-source",
                "design.copy-reference",
                "circuit.delete",
            ],
            vec![
                vec![edit_entry("edit-note", "Edit note")],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        context_menu(
            K::Track,
            CIRCUIT,
            &[
                "circuit.edit",
                "board.lock",
                "circuit.delete",
                "design.copy-reference",
            ],
            vec![
                vec![
                    edit_entry("edit-track", "Edit track"),
                    c("board.lock"),
                    c("circuit.delete"),
                ],
                vec![c("design.show-source"), c("design.copy-reference")],
            ],
        ),
        context_menu(
            K::Via,
            CIRCUIT,
            &[
                "circuit.edit",
                "board.lock",
                "circuit.delete",
                "design.copy-reference",
            ],
            vec![
                vec![
                    edit_entry("edit-via", "Edit via"),
                    c("board.lock"),
                    c("circuit.delete"),
                ],
                vec![c("design.show-source"), c("design.copy-reference")],
            ],
        ),
        context_menu(
            K::Zone,
            CIRCUIT,
            &[
                "circuit.edit",
                "board.lock",
                "circuit.delete",
                "design.copy-reference",
            ],
            vec![
                vec![
                    edit_entry("edit-pour", "Edit pour"),
                    c("board.lock"),
                    c("circuit.delete"),
                ],
                vec![c("design.show-source"), c("design.copy-reference")],
            ],
        ),
        context_menu(
            K::SheetSymbol,
            CIRCUIT,
            &[
                "circuit.edit",
                "schematic.repeat-channel",
                "circuit.delete",
                "design.copy-reference",
            ],
            vec![
                vec![
                    edit_entry("edit-sheet-symbol", "Edit sheet symbol"),
                    c("schematic.repeat-channel"),
                    c("schematic.sheet-entry"),
                ],
                vec![c("design.show-source"), c("design.copy-reference")],
                vec![c("circuit.delete")],
            ],
        ),
        context_menu(
            K::Net,
            CIRCUIT,
            &[
                "board.highlight-net",
                "circuit.cross-probe",
                "circuit.rename-net",
                "board.route-net",
            ],
            vec![
                vec![c("board.highlight-net"), c("circuit.cross-probe")],
                vec![
                    edit_entry("edit-net", "Edit net"),
                    class,
                    c("circuit.rename-net"),
                ],
                vec![c("circuit.net-length"), c("board.route-net")],
                vec![c("simulate.probe-net")],
                vec![c("design.copy-reference")],
            ],
        ),
    ]);
}
