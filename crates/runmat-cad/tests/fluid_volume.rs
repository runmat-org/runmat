//! `fluid_volume` as the definition decides it: the text form, the port names, a body named as
//! a solid and a cap, and the reference words its faces answer to. The cavity itself needs the
//! exact kernel (`runmat-geometry-io`'s `k1_fluid_volume`); the grid test kernel says so.

mod common;
use common::*;
use runmat_cad::diagnostics::{DiagCode, Subject};
use runmat_cad::regen::RegenResult;

/// A block, a second block beside it and two planar caps on its top.
fn part(fluid: &str) -> String {
    format!(
        "part p {{
    sketch s on origin.xy {{
        l1 = line(start = [0 mm, 0 mm], end = [20 mm, 0 mm])
        l2 = line(start = [20 mm, 0 mm], end = [20 mm, 10 mm])
        l3 = line(start = [20 mm, 10 mm], end = [0 mm, 10 mm])
        l4 = line(start = [0 mm, 10 mm], end = [0 mm, 0 mm])
    }}
    feature block = extrude(profile = sketch.s, distance = 10 mm)
    feature top = plane.offset(base = origin.xy, distance = 10 mm)
    sketch c1 on plane.top {{
        k1 = line(start = [2 mm, 2 mm], end = [4 mm, 2 mm])
        k2 = line(start = [4 mm, 2 mm], end = [4 mm, 4 mm])
        k3 = line(start = [4 mm, 4 mm], end = [2 mm, 4 mm])
        k4 = line(start = [2 mm, 4 mm], end = [2 mm, 2 mm])
    }}
    feature cap_a = surface.planar(profile = sketch.c1)
    sketch c2 on plane.top {{
        k1 = line(start = [12 mm, 2 mm], end = [14 mm, 2 mm])
        k2 = line(start = [14 mm, 2 mm], end = [14 mm, 4 mm])
        k3 = line(start = [14 mm, 4 mm], end = [12 mm, 4 mm])
        k4 = line(start = [12 mm, 4 mm], end = [12 mm, 2 mm])
    }}
    feature cap_b = surface.planar(profile = sketch.c2)
    feature coolant = fluid_volume({fluid})
}}
"
    )
}

fn regen(text: &str) -> RegenResult {
    let parsed = runmat_cad::syntax::parse_part("p.part", text);
    assert!(parsed.is_valid(), "{text}\n{:#?}", parsed.diagnostics);
    Env::new().regen(&parsed.document.unwrap())
}

fn coolant_error(r: &RegenResult) -> (DiagCode, String) {
    errors(r)
        .into_iter()
        .find(|d| matches!(&d.site.subject, Subject::Feature { feature } if feature.0 == "coolant"))
        .map(|d| (d.code, d.message.clone()))
        .unwrap_or_else(|| panic!("no error on coolant: {:#?}", r.diagnostics.diagnostics))
}

#[test]
fn the_call_form_prints_back_unchanged() {
    // The canonical form: one argument per line, port names as words.
    let text = part(
        "\n        bodies = [feature.block.body],\n        caps = [feature.cap_a.body, feature.cap_b.body],\n        ports = [inlet, outlet],\n        seed = point(10 mm, 5 mm, 5 mm),\n        keep_bodies = false,\n    ",
    );
    let parsed = runmat_cad::syntax::parse_part("p.part", &text);
    assert!(parsed.is_valid(), "{:#?}", parsed.diagnostics);
    let document = parsed.document.unwrap();
    let printed = runmat_cad::syntax::print_part(&document, &parsed.uses).unwrap();
    assert_eq!(printed, text);
}

#[test]
fn port_names_are_checked_before_the_kernel_runs() {
    let caps = "bodies = [feature.block.body], caps = [feature.cap_a.body, feature.cap_b.body]";
    let r = regen(&part(&format!("{caps}, ports = [\"in let\", \"out\"]")));
    let (code, message) = coolant_error(&r);
    assert_eq!(code, DiagCode::RegenInvalid);
    assert!(message.contains("`in let` isn't a port name"), "{message}");

    let r = regen(&part(&format!("{caps}, ports = [\"a\", \"a\"]")));
    assert!(coolant_error(&r)
        .1
        .contains("two caps share the port name `a`"));

    let r = regen(&part(&format!("{caps}, ports = [\"a\", \"b\", \"c\"]")));
    assert!(coolant_error(&r).1.contains("3 port names for 2 caps"));

    // A default name never collides with a given one: `port_B` given for cap 0 and defaulted
    // for cap 1 is refused by name.
    let r = regen(&part(&format!("{caps}, ports = [\"port_B\"]")));
    assert!(coolant_error(&r)
        .1
        .contains("two caps share the port name `port_B`"));
}

#[test]
fn a_body_is_a_solid_or_a_cap_not_both() {
    let r = regen(&part(
        "bodies = [feature.block.body], caps = [feature.block.body]",
    ));
    let (code, message) = coolant_error(&r);
    assert_eq!(code, DiagCode::RegenInvalid);
    assert!(
        message.contains("cap `port_A` is also in `bodies`"),
        "{message}"
    );

    let r = regen(&part("bodies = [], caps = [feature.cap_a.body]"));
    assert!(coolant_error(&r)
        .1
        .contains("needs the solids around the cavity"));
}

#[test]
fn the_grid_kernel_reports_the_fluid_volume_as_not_supported() {
    let r = regen(&part(
        "bodies = [feature.block.body], caps = [feature.cap_a.body, feature.cap_b.body]",
    ));
    let (code, message) = coolant_error(&r);
    assert_eq!(code, DiagCode::KernelNotSupported, "{message}");
    assert!(message.contains("fluid volume"), "{message}");
}

#[test]
fn port_and_wetted_read_as_face_roles() {
    use runmat_cad::syntax::refs::path_word_summary;
    assert!(path_word_summary("port").unwrap().contains("port"));
    assert!(path_word_summary("wetted")
        .unwrap()
        .contains("wetted walls"));
    let mut text =
        part("bodies = [feature.block.body], caps = [feature.cap_a.body, feature.cap_b.body]");
    let end = text.rfind("}\n").unwrap();
    text.insert_str(
        end,
        "    region inlet : face = { select = [feature.coolant.face.port(port_A)], expect = one_or_more }\n    region walls : face = { select = [feature.coolant.face.wetted], expect = one_or_more }\n",
    );
    let parsed = runmat_cad::syntax::parse_part("p.part", &text);
    assert!(parsed.is_valid(), "{:#?}", parsed.diagnostics);
}
