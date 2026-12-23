//! Commands for flex and rigid-flex boards: regions, stackups, bends, folding, coverlay,
//! stiffeners and tape.

use super::board::{add_to, brd, points};

use runmat_design_commands::*;
use SelectKind as K;

const SIDES: &[(&str, &str)] = &[("top", "Top"), ("bottom", "Bottom")];

fn side() -> Field {
    choice("side", "Side", SIDES)
}

fn name(like: &str) -> Field {
    text("name", "Name", None)
        .optional()
        .help(&format!("Empty: {like}, or the next free number."))
}

fn flex(id: &str, label: &str, icon: &str, desc: &str, words: &[&str]) -> CommandDescriptor {
    let mut all = vec!["flex", "rigid-flex", "fpc"];
    all.extend(words);
    brd(id, label, icon, desc).kw(&all)
}

pub(super) fn add(c: &mut Catalog) {
    c.add_commands(vec![
        flex("board.flex-stack", "Flex stackup", "layers", "Make a flexible stackup, for a region or for the whole board.", &["polyimide", "coverlay", "construction"])
            .inputs(vec![
                radio("use", "For", &[("region", "A region"), ("board", "Whole board")]),
                text("name", "Name", Some("tail")).optional().shown("use", &["region"]),
                choice("construction", "Construction", &[("one_layer", "One copper layer"), ("two_layer", "Two copper layers")]),
                text("foils", "Foils", None).optional().help("The main stackup's foils that run on into the region, from the top: In1.Cu, In2.Cu. Empty: the middle ones."),
                choice("foil", "Copper", &[("rolled_annealed", "Rolled annealed"), ("electrodeposited", "Electrodeposited")]).help("A foil that runs on from the main stackup keeps its own type and thickness."),
                qty("copper", "Copper thickness", "length", Some(0.018)).positive(),
                qty("base", "Base film", "length", Some(0.025)).positive().help("Two foils that run on from the main stackup keep the layers between them."),
                qty("film", "Coverlay film", "length", Some(0.0125)).min(0.0).help("0 leaves the coverlay out."),
                qty("adhesive", "Coverlay adhesive", "length", Some(0.015)).min(0.0),
            ])
            .edit(edit(EditOp::Set, Section::Stackup).item("flex_stackup")),
        flex("board.region", "Region", "region", "Draw a part of the board that has its own stackup.", &["tail", "stackup"])
            .inputs(vec![name("region_1"), suggested_text("stackup", "Stackup", None, Suggest::Stackups), points("Outline", "Click the region's corners. It ends at the board's edge.")])
            .on(&[K::BoardArea])
            .preview()
            .edit(add_to("region", Section::Outline)),
        flex("board.split-region", "Split region", "split", "Cut a region in two along a line.", &["divide"])
            .inputs(vec![pick("region", "Region", &[K::BoardArea]), points("Line", "Click the two ends of the line."), name("region_1")])
            .preview()
            .edit(edit(EditOp::Edit, Section::Outline).item("region")),
        flex("board.merge-regions", "Merge regions", "combine", "Make touching regions with one stackup into one region.", &["join"])
            .inputs(vec![picks("regions", "Regions", &[K::BoardArea])])
            .edit(edit(EditOp::Edit, Section::Outline).item("region")),
        flex("board.bend", "Bend", "sketched-bend", "Draw a bend line across the board, with its inside radius, angle and direction.", &["fold", "radius"])
            .inputs(vec![
                points("Line", "Click two points of the line. It runs on to the board's edges."),
                qty("radius", "Inside radius", "length", Some(1.0)).positive(),
                angle("angle", "Angle", 90.0),
                choice("direction", "Fold toward", SIDES).help("The side of the board the moving part folds toward."),
                choice("duty", "Use", &[("install", "Bent once, to install"), ("repeated", "Flexed in service")]),
                count("cycles", "Cycles", 10000, 1).shown("duty", &["repeated"]),
                qty("keepout", "Keepout", "length", None).optional().help("A wall on each side of the line that holes, lands and parts stay behind, besides the flex limits."),
                name("bend_1"),
            ])
            .on(&[K::Bend])
            .preview()
            .edit(add_to("bend", Section::Outline)),
        flex("board.reverse-bend", "Reverse bend", "flip", "Fold a bend the other way. The part that stays still and the folding order don't change.", &["flip", "direction"])
            .inputs(vec![picks("bends", "Bends", &[K::Bend])])
            .edit(edit(EditOp::Edit, Section::Outline).item("bend")),
        flex("board.folding", "Folding order", "reorder", "Choose the part of the board that stays still and the order the bends fold in.", &["sequence", "fixed", "steps"])
            .inputs(vec![pick("fixed", "Stays still", &[K::Component, K::Point]), text("order", "Order", None).optional().help("Bends in order, separated by commas. A plus sign folds bends together: lift, left + right. Empty: one at a time, as written.")])
            .on(&[K::Folding])
            .edit(edit(EditOp::Set, Section::Outline).item("folding")),
        flex("board.fold-state", "Fold state", "fold", "Name a pose of the folded board.", &["pose", "installed"])
            .inputs(vec![name("fold_state_1"), choice("kind", "Kind", &[("service", "In service"), ("assembly", "During assembly"), ("flat", "Flat")]), text("angles", "Angles", None).optional().help("Degrees for the bends that aren't at their full angle: lift = 45, close = 0.")])
            .on(&[K::FoldState])
            .edit(add_to("fold_state", Section::Outline)),
        flex("board.fold-check", "Folding check", "fold", "Fold the board from flat to a pose and find where it touches itself on the way.", &["collision", "self-contact", "clearance"])
            .inputs(vec![
                suggested_text("pose", "Pose", None, Suggest::Poses).optional().help("A fold state, or folded for every bend at its full angle. Empty: folded."),
                qty("clearance", "Minimum clearance", "length", Some(0.0)).min(0.0).help("Parts that come closer than this are listed too."),
            ])
            .edit(analyze("fold")),
        flex("board.coverlay", "Coverlay", "wrap", "Cover one side of the flex with film.", &["cover film"])
            .inputs(vec![
                side(),
                points("Outline", "Click the film's corners, or leave empty to cover every flexible region.").optional(),
                qty("overlap", "Overlap into rigid", "length", Some(0.5)).min(0.0),
                qty("pad_windows", "Window around lands", "length", None).optional().help("Opens the film around each land, this much larger than the land. Empty: only the windows you draw."),
                name("coverlay_1"),
            ])
            .on(&[K::Coverlay])
            .edit(add_to("coverlay", Section::Outline)),
        flex("board.coverlay-window", "Coverlay window", "hole", "Open the coverlay over contacts.", &["opening", "exposed fingers"])
            .inputs(vec![
                side(),
                points("Outline", "Click the window's corners."),
                qty("exposure", "Bare width", "length", None).optional().help("The least width of each land that must stay bare."),
                qty("exposure_length", "Bare length", "length", None).optional().help("The least bare length, for a contact that slides."),
            ])
            .edit(add_to("coverlay_window", Section::Outline)),
        flex("board.stiffener", "Stiffener", "body", "Bond a stiff plate to the board, behind a connector or parts.", &["backing", "reinforcement", "fr4", "steel"])
            .inputs(vec![
                side(),
                points("Outline", "Click the stiffener's corners."),
                choice("material", "Material", &[("polyimide", "Polyimide"), ("fr4", "FR-4"), ("stainless_steel", "Stainless steel")]),
                qty("thickness", "Thickness", "length", Some(0.2)).positive(),
                choice("attach", "Held by", &[("bonded", "Cured adhesive"), ("psa", "Pressure-sensitive adhesive")]),
                qty("adhesive", "Adhesive thickness", "length", Some(0.025)).positive(),
                qty("finished", "Finished thickness", "length", None).optional().help("The total thickness a connector grips here."),
                qty("finished_tolerance", "Finished tolerance", "length", Some(0.03)).min(0.0),
                name("stiffener_1"),
            ])
            .on(&[K::Stiffener])
            .edit(add_to("stiffener", Section::Outline)),
        flex("board.tape", "Mounting tape", "thickness", "Put adhesive tape on the board, to hold it in its housing.", &["psa", "adhesive"])
            .inputs(vec![side(), points("Outline", "Click the tape's corners."), qty("thickness", "Thickness", "length", Some(0.05)).positive(), name("tape_1")])
            .on(&[K::Tape])
            .edit(add_to("tape", Section::Outline)),
    ]);
}

pub(super) fn construction() -> RowGroup {
    group(
        "construction",
        "Construction",
        vec![
            c("board.flex-stack"),
            c("board.region"),
            c("board.split-region"),
            c("board.merge-regions"),
            c("board.coverlay"),
            c("board.coverlay-window"),
            c("board.stiffener"),
            c("board.tape"),
        ],
    )
}

pub(super) fn folding() -> RowGroup {
    group(
        "folding",
        "Folding",
        vec![
            c("board.bend"),
            c("board.reverse-bend"),
            c("board.folding"),
            c("board.fold-state"),
            c("board.fold-check"),
        ],
    )
}
