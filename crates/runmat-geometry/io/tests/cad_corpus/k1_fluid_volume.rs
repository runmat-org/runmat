//! `fluid_volume` on the OCCT kernel, from synthetic parts written in the part language: a
//! manifold block with a drilled channel, two elbow fittings and quick-connect bores, capped at
//! both ends, gives one cavity whose volume is the bores' closed-form volume and whose faces are
//! named `port_A`, `port_B` and `wetted_walls`. A missing cap is a leak that names the opening;
//! two separate voids need a seed; a cap that closes nothing, or cuts through material, is
//! refused before the cells are built.

use crate::common::*;
use crate::kernel_under_test::KernelUnderTest;
use runmat_cad::diagnostics::Diagnostic;
use runmat_cad::evaluate::{AnalysisRequest, AnalysisResult, GeometryAnalyzer};
use runmat_cad::refs::history::SurfaceKind;
use runmat_cad::refs::name::{EntityName, Role};
use runmat_cad::regen::RegenResult;
use std::f64::consts::PI;

const MM: f64 = 1e-3;

/// The manifold: a 60 × 30 × 20 mm block with a channel of radius 4 mm along x (y = 15, z = 8,
/// x 6..54) and two vertical bores of radius 3 mm (x = 10 and x = 50) from the channel's axis
/// up through the top. On each bore an elbow fitting (bore 3 mm, wall to 5 mm, bend radius
/// 10 mm) turns outward, and a quick-connect stub (bore 4 mm, 8 mm long) continues it. `caps`
/// is the cap features' text; `fluid` the `fluid_volume` call's arguments after `bodies`.
fn manifold(caps: &str, cap_list: &str, extra: &str) -> String {
    format!(
        "part manifold {{
    sketch s_block on origin.xy {{
        l1 = line(start = [0 mm, 0 mm], end = [60 mm, 0 mm])
        l2 = line(start = [60 mm, 0 mm], end = [60 mm, 30 mm])
        l3 = line(start = [60 mm, 30 mm], end = [0 mm, 30 mm])
        l4 = line(start = [0 mm, 30 mm], end = [0 mm, 0 mm])
    }}
    feature block = extrude(profile = sketch.s_block, distance = 20 mm)
    feature p_chan = plane.offset(base = origin.yz, distance = 6 mm)
    sketch s_chan on plane.p_chan {{
        c = circle(center = [15 mm, 8 mm], radius = 4 mm)
    }}
    feature channel = extrude(profile = sketch.s_chan, distance = 48 mm, mode = cut)
    feature p_axis = plane.offset(base = origin.xy, distance = 8 mm)
    sketch s_bores on plane.p_axis {{
        a = circle(center = [10 mm, 15 mm], radius = 3 mm)
        b = circle(center = [50 mm, 15 mm], radius = 3 mm)
    }}
    feature bores = extrude(profile = sketch.s_bores, distance = 12 mm, mode = cut)
    feature p_top = plane.offset(base = origin.xy, distance = 20 mm)
    sketch s_fa on plane.p_top {{
        o = circle(center = [10 mm, 15 mm], radius = 5 mm)
        i = circle(center = [10 mm, 15 mm], radius = 3 mm)
    }}
    sketch s_fb on plane.p_top {{
        o = circle(center = [50 mm, 15 mm], radius = 5 mm)
        i = circle(center = [50 mm, 15 mm], radius = 3 mm)
    }}
    feature ax_a = axis.through(a = point(0 mm, 30 mm, 20 mm), b = point(0 mm, 0 mm, 20 mm))
    feature ax_b = axis.through(a = point(60 mm, 0 mm, 20 mm), b = point(60 mm, 30 mm, 20 mm))
    feature elbow_a = revolve(profile = sketch.s_fa, axis = axis.ax_a, angle = 90 deg)
    feature elbow_b = revolve(profile = sketch.s_fb, axis = axis.ax_b, angle = 90 deg)
    feature p_sa = plane.offset(base = origin.yz, distance = -8 mm)
    sketch s_sa on plane.p_sa {{
        o = circle(center = [15 mm, 30 mm], radius = 5 mm)
        i = circle(center = [15 mm, 30 mm], radius = 4 mm)
    }}
    feature stub_a = extrude(profile = sketch.s_sa, distance = 8 mm)
    feature p_sb = plane.offset(base = origin.yz, distance = 60 mm)
    sketch s_sb on plane.p_sb {{
        o = circle(center = [15 mm, 30 mm], radius = 5 mm)
        i = circle(center = [15 mm, 30 mm], radius = 4 mm)
    }}
    feature stub_b = extrude(profile = sketch.s_sb, distance = 8 mm)
{caps}    feature coolant = fluid_volume(bodies = [feature.block.body, feature.elbow_a.body, feature.elbow_b.body, feature.stub_a.body, feature.stub_b.body], caps = [{cap_list}]{extra})
    output coolant = {{ body = feature.coolant.body }}
    region port_A : face = {{ select = [feature.coolant.face.port(port_A)], expect = one_or_more }}
    region wetted_walls : face = {{ select = [feature.coolant.face.wetted], expect = one_or_more }}
}}
"
    )
}

/// A disk cap of `radius` on the plane x = `x` mm, centred on the stubs' axis.
fn cap(name: &str, x: f64, radius: f64) -> String {
    format!(
        "    feature p_{name} = plane.offset(base = origin.yz, distance = {x} mm)
    sketch s_{name} on plane.p_{name} {{
        c = circle(center = [15 mm, 30 mm], radius = {radius} mm)
    }}
    feature {name} = surface.planar(profile = sketch.s_{name})
"
    )
}

fn regen(text: &str) -> RegenResult {
    let parsed = runmat_cad::syntax::parse_part("manifold.part", text);
    assert!(parsed.is_valid(), "{text}\n{:#?}", parsed.diagnostics);
    Env::new().regen(&parsed.document.unwrap())
}

/// The error on feature `coolant`.
fn coolant_error(r: &RegenResult) -> &Diagnostic {
    errors(r)
        .into_iter()
        .find(|d| {
            matches!(&d.site.subject, runmat_cad::diagnostics::Subject::Feature { feature } if feature.0 == "coolant")
        })
        .unwrap_or_else(|| panic!("no error on coolant: {:#?}", r.diagnostics.diagnostics))
}

fn fluid_body(r: &RegenResult) -> usize {
    r.state
        .bodies
        .iter()
        .position(|b| {
            b.names.body.iter().any(|n| {
                matches!(n, EntityName::Generated(g) if g.feature.0 == "coolant" && g.role == Role::Body)
            })
        })
        .expect("the fluid body")
}

fn volume(r: &RegenResult, body: usize) -> f64 {
    match KernelUnderTest::new()
        .analyze(
            &AnalysisRequest::MassProperties { density: 1.0 },
            &[&r.state.bodies[body].handle],
        )
        .expect("mass properties")
    {
        AnalysisResult::MassProperties(m) => m.volume,
        other => panic!("{other:?}"),
    }
}

/// ∫∫ over the disk of radius `a` of √(b² − y²): the part of a vertical bore of radius `a`
/// inside the upper half of a horizontal channel of radius `b`, the bores' axes crossing.
fn bore_in_channel(a: f64, b: f64) -> f64 {
    // Simpson's rule in θ (y = a sin θ), which keeps the integrand smooth at the disk's edge.
    let n = 20_000;
    let f = |t: f64| {
        let y = a * t.sin();
        2.0 * a * t.cos() * (b * b - y * y).sqrt() * a * t.cos()
    };
    let (lo, hi) = (-PI / 2.0, PI / 2.0);
    let h = (hi - lo) / n as f64;
    let mut s = f(lo) + f(hi);
    for k in 1..n {
        s += f(lo + k as f64 * h) * if k % 2 == 1 { 4.0 } else { 2.0 };
    }
    s * h / 3.0
}

/// The manifold's cavity in closed form (m³).
fn manifold_cavity() -> f64 {
    let channel = PI * 4.0 * 4.0 * 48.0;
    let bore = PI * 3.0 * 3.0 * 12.0 - bore_in_channel(3.0, 4.0);
    let elbow = PI * 3.0 * 3.0 * (10.0 * PI / 2.0);
    let stub = PI * 4.0 * 4.0 * 8.0;
    (channel + 2.0 * (bore + elbow + stub)) * MM * MM * MM
}

fn plane_x(r: &RegenResult, region: &str) -> Vec<f64> {
    region_faces(r, region)
        .iter()
        .map(|g| match g.surface {
            SurfaceKind::Plane { normal } => {
                assert!(normal[0].abs() > 0.999, "{region} face normal {normal:?}");
                g.centroid[0] / MM
            }
            ref s => panic!("{region} face is not planar: {s:?}"),
        })
        .collect()
}

#[test]
fn k1_fluid_volume_of_a_capped_manifold_has_named_ports_and_walls() {
    let caps = format!("{}{}", cap("cap_a", -8.0, 4.0), cap("cap_b", 68.0, 4.0));
    let text = manifold(
        &caps,
        "feature.cap_a.body, feature.cap_b.body",
        ", ports = [\"port_A\", \"port_B\"]",
    )
    .replace(
        "    region wetted_walls",
        "    region port_B : face = { select = [feature.coolant.face.port(port_B)], expect = one_or_more }\n    region wetted_walls",
    );
    let r = regen(&text);
    assert_clean(&r);
    let fluid = fluid_body(&r);
    let v = volume(&r, fluid);
    let expected = manifold_cavity();
    assert!(
        (v - expected).abs() <= 1e-4 * expected,
        "cavity {v:e} m³, closed form {expected:e} m³"
    );
    // The five solids stay; the caps went into the fluid volume.
    assert_eq!(r.state.bodies.len(), 6, "five solids and the fluid");
    let a = plane_x(&r, "port_A");
    let b = plane_x(&r, "port_B");
    assert!(
        a.iter().all(|x| (x + 8.0).abs() < 1e-6),
        "port_A at x = -8 mm: {a:?}"
    );
    assert!(
        b.iter().all(|x| (x - 68.0).abs() < 1e-6),
        "port_B at x = 68 mm: {b:?}"
    );
    let walls = region_faces(&r, "wetted_walls");
    assert!(walls.len() >= 8, "the bores' walls: {} faces", walls.len());
    for g in &walls {
        let x = g.centroid[0] / MM;
        assert!(
            !matches!(g.surface, SurfaceKind::Plane { .. })
                || ((x + 8.0).abs() > 1e-6 && (x - 68.0).abs() > 1e-6),
            "a wall face lies on a port plane: {g:?}"
        );
    }
}

#[test]
fn k1_fluid_volume_ports_default_to_lettered_names() {
    let caps = format!("{}{}", cap("cap_a", -8.0, 4.0), cap("cap_b", 68.0, 4.0));
    let r = regen(&manifold(
        &caps,
        "feature.cap_a.body, feature.cap_b.body",
        "",
    ));
    assert_clean(&r);
    assert_eq!(plane_x(&r, "port_A").len(), 1);
}

#[test]
fn k1_fluid_volume_with_a_missing_cap_leaks_and_names_the_opening() {
    let r = regen(&manifold(
        &cap("cap_a", -8.0, 4.0),
        "feature.cap_a.body",
        "",
    ));
    let e = coolant_error(&r);
    assert!(e.message.contains("fluid volume leaks"), "{}", e.message);
    assert!(
        e.message
            .contains("Uncapped opening: at (68.00, 15.00, 30.00) mm, about 8.00 mm across"),
        "{}",
        e.message
    );
}

#[test]
fn k1_fluid_volume_refuses_a_cap_that_does_not_close_its_opening() {
    let caps = format!("{}{}", cap("cap_a", -8.0, 4.0), cap("cap_b", 68.0, 3.0));
    let r = regen(&manifold(
        &caps,
        "feature.cap_a.body, feature.cap_b.body",
        "",
    ));
    let e = coolant_error(&r);
    assert!(
        e.message.contains("cap `port_B` does not close an opening")
            && e.message.contains("1.00 mm from the nearest wall"),
        "{}",
        e.message
    );
}

#[test]
fn k1_fluid_volume_refuses_a_cap_through_material() {
    // Across the stub's whole section at x = 64 mm: the ring outside the bore is the stub's wall.
    let caps = format!("{}{}", cap("cap_a", -8.0, 4.0), cap("cap_b", 64.0, 5.0));
    let r = regen(&manifold(
        &caps,
        "feature.cap_a.body, feature.cap_b.body",
        "",
    ));
    let e = coolant_error(&r);
    assert!(
        e.message
            .contains("cap `port_B` passes through a solid's material"),
        "{}",
        e.message
    );
}

/// A 40 × 20 × 20 mm block with two closed voids of radius 3 mm and length 10 mm along x.
fn two_voids(seed: &str) -> String {
    format!(
        "part manifold {{
    sketch s on origin.xy {{
        l1 = line(start = [0 mm, 0 mm], end = [40 mm, 0 mm])
        l2 = line(start = [40 mm, 0 mm], end = [40 mm, 20 mm])
        l3 = line(start = [40 mm, 20 mm], end = [0 mm, 20 mm])
        l4 = line(start = [0 mm, 20 mm], end = [0 mm, 0 mm])
    }}
    feature block = extrude(profile = sketch.s, distance = 20 mm)
    feature p1 = plane.offset(base = origin.yz, distance = 5 mm)
    sketch v1 on plane.p1 {{
        c = circle(center = [10 mm, 10 mm], radius = 3 mm)
    }}
    feature void1 = extrude(profile = sketch.v1, distance = 10 mm, mode = cut)
    feature p2 = plane.offset(base = origin.yz, distance = 25 mm)
    sketch v2 on plane.p2 {{
        c = circle(center = [10 mm, 10 mm], radius = 3 mm)
    }}
    feature void2 = extrude(profile = sketch.v2, distance = 12 mm, mode = cut)
    feature coolant = fluid_volume(bodies = [feature.block.body], caps = []{seed})
}}
"
    )
}

#[test]
fn k1_fluid_volume_of_two_voids_asks_for_a_seed_and_keeps_the_seeded_one() {
    let r = regen(&two_voids(""));
    let e = coolant_error(&r);
    assert!(
        e.message.contains("finds 2 separate cavities")
            && e.message.contains("(10.00, 10.00, 10.00) mm")
            && e.message.contains("(31.00, 10.00, 10.00) mm")
            && e.message.contains("Give `seed`"),
        "{}",
        e.message
    );
    let r = regen(&two_voids(", seed = point(30 mm, 10 mm, 10 mm)"));
    assert_clean(&r);
    let v = volume(&r, fluid_body(&r));
    let expected = PI * 9.0 * 12.0 * MM * MM * MM;
    assert!(
        (v - expected).abs() <= 1e-6 * expected,
        "{v:e} vs {expected:e}"
    );
    let r = regen(&two_voids(", seed = point(20 mm, 10 mm, 10 mm)"));
    assert!(
        coolant_error(&r)
            .message
            .contains("lies inside a solid's material"),
        "{}",
        coolant_error(&r).message
    );
}

#[test]
fn k1_fluid_volume_of_a_solid_block_finds_no_cavity() {
    let text = two_voids("")
        .replace(
            "    feature void1 = extrude(profile = sketch.v1, distance = 10 mm, mode = cut)\n",
            "",
        )
        .replace(
            "    feature void2 = extrude(profile = sketch.v2, distance = 12 mm, mode = cut)\n",
            "",
        );
    let r = regen(&text);
    assert!(
        coolant_error(&r).message.contains("finds no cavity"),
        "{}",
        coolant_error(&r).message
    );
}
