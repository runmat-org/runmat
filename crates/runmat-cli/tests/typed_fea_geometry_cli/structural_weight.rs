//! A force per volume on the whole model, which is how a study gives its weight. Each part of the
//! model carries its share: solids, beams and shells.
use super::structural_vertex_moment::{
    answer, assert_close, example, example_project, replaced, with_rotation, Answer,
};
use super::*;

/// 100 kN/m^3 along `direction` on everything in the model.
fn weight(direction: [i32; 3]) -> String {
    let [x, y, z] = direction.map(|component| component * 100);
    format!(
        "signal density : body_force_density over constant {{ value = [{x}, {y}, {z}] kN/m^3; frame = global }}
    excitation weight {{ body_force {{ target = whole_model; signal = signal.density; kinematics = fixed_frame }} }}"
    )
}

fn reaction(answer: &Answer, axis: usize) -> f64 {
    assert!(
        answer.balance["relative_residual"].as_f64().unwrap() <= 1.0e-6,
        "{:#}",
        answer.balance
    );
    answer.balance["supports"]
        .as_array()
        .unwrap()
        .iter()
        .map(|support| support["reaction_force_n"][axis].as_f64().unwrap())
        .sum()
}

#[test]
fn a_plate_held_on_one_edge_bends_under_its_weight() {
    let mut study = with_rotation(&example("square-plate.fea"));
    for edge in ["east", "north", "west"] {
        study = replaced(
            &study,
            &format!("    constraint clamp_{edge} {{ structural.fixed {{ target = geometry.plate.region.{edge} }} }}\n"),
            "",
        );
    }
    study = replaced(
        &study,
        "load uniform_pressure {
        pressure on geometry.plate.region.panel = 1 kPa
    }",
        &weight([0, 0, -1]),
    );
    study = replaced(&study, "load.uniform_pressure", "excitation.weight");
    // Without Poisson's effect the plate bends like a beam 1 m wide.
    let materials = replaced(
        &example("square-plate.materials.module"),
        "poisson_ratio = 0.3",
        "poisson_ratio = 0",
    );
    let plate = answer(&example_project("square-plate", &study, &materials));
    // 100 kN/m^3 on 10 mm: 1 kN in all.
    assert_close(reaction(&plate, 2), 1.0e3, 1.0e-6);
    let stiffness = 200.0e9 * 0.01_f64.powi(3) / 12.0;
    assert_close(plate.moved_m, 1.0e3 / (8.0 * stiffness), 1.0e-2);
}

#[test]
fn a_frame_held_at_its_corners_sags_under_its_weight() {
    let mut study = with_rotation(&example("portal-frame.fea"));
    study = replaced(
        &study,
        "    region left_base : vertex",
        "    region right_top : vertex { select name \"Right top\"; expect exactly_one }
    region left_base : vertex",
    );
    study = replaced(
        &study,
        "    load wind {
        force on geometry.frame.region.left_top = [10, 0, 0] kN
    }",
        &format!(
            "    constraint left_corner {{ structural.fixed {{ target = geometry.frame.region.left_top }} }}
    constraint right_corner {{ structural.fixed {{ target = geometry.frame.region.right_top }} }}
    {}",
            weight([0, 0, -1])
        ),
    );
    study = replaced(&study, "load.wind", "excitation.weight");
    let frame = answer(&example_project(
        "portal-frame",
        &study,
        &example("portal-frame.materials.module"),
    ));
    // 1 kN/m on 14 m of members. The girder is 4 m long and held at both ends.
    assert_close(reaction(&frame, 2), 14.0e3, 1.0e-6);
    let stiffness = 200.0e9 * 0.1_f64.powi(4) / 12.0;
    assert_close(
        frame.moved_m,
        1.0e3 * 4.0_f64.powi(4) / (384.0 * stiffness),
        1.0e-2,
    );
}

/// A bar of 1 m by 100 mm by 100 mm with a shell of 100 mm on its free end.
#[test]
fn a_solid_and_the_shell_on_it_each_carry_their_weight_once() {
    let mut study = replaced(
        &example("cantilever-static.fea"),
        "    load end_traction {
        traction on geometry.beam.region.loaded_end = [0, 0, -100000] Pa
    }",
        &format!(
            "    section cap {{ homogeneous_shell {{
        thickness = 100 mm
        reference_surface = mid_surface
        shear_correction = 0.8333333333333333
    }} }}
    assign material.steel to geometry.beam.region.loaded_end
    assign section.cap to geometry.beam.region.loaded_end
    {}",
            weight([0, 0, -1])
        ),
    );
    study = replaced(&study, "load.end_traction", "excitation.weight");
    let project = example_project(
        "cantilever",
        &study,
        &example("cantilever-static.materials.module"),
    );
    fs::rename(
        project.path().join("src/cantilever.materials.module"),
        project
            .path()
            .join("src/cantilever-static.materials.module"),
    )
    .unwrap();
    let output = runmat(&project, &["run", "src/main.fea", "--json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary = super::structural_load_balance::json_summary(&output);
    let held = super::structural_load_balance::held_by(&summary["load_balance"][0], "fixed_end", 2);
    // 1000 N from 0.01 m^3 of solid and 100 N from 0.001 m^3 of shell.
    assert_close(held, 1.1e3, 1.0e-6);
}

/// The members are 3 m and 4 m long and one region holds all four. The same force is given as a
/// total and as a force per volume, which a longer member gets more of.
#[test]
fn a_total_force_on_beams_of_unequal_length_is_spread_by_length() {
    let mut study = with_rotation(&example("portal-frame.fea"));
    for member in ["left_column", "right_column", "ground"] {
        study = study
            .lines()
            .filter(|line| {
                !line.contains(&format!("region {member} :"))
                    && !line.ends_with(&format!("geometry.frame.region.{member}"))
            })
            .map(|line| format!("{line}\n"))
            .collect();
    }
    study = replaced(
        &study,
        "region girder : edge { select name \"Girder\"; expect exactly_one }",
        "region members : edge { select name \"Member\"; expect one_or_more }",
    );
    study = replaced(&study, "region.girder", "region.members");
    let total = replaced(
        &study,
        "force on geometry.frame.region.left_top = [10, 0, 0] kN",
        "force on geometry.frame.region.members = [14, 0, 0] kN",
    );
    // 14 kN on 14 m of members with a section of 0.01 m^2.
    let per_volume = replaced(
        &replaced(
            &study,
            "    load wind {\n        force on geometry.frame.region.left_top = [10, 0, 0] kN\n    }",
            "    signal density : body_force_density over constant { value = [100, 0, 0] kN/m^3; frame = global }
    excitation wind { body_force { target = whole_model; signal = signal.density; kinematics = fixed_frame } }",
        ),
        "include load.wind",
        "include excitation.wind",
    );
    let run = |study: &str| {
        let project = example_project(
            "portal-frame",
            study,
            &example("portal-frame.materials.module"),
        );
        let part = project.path().join("src/geometry/portal-frame.step");
        let mut step = fs::read_to_string(&part).unwrap();
        for name in ["Girder", "Left column", "Right column", "Ground"] {
            step = replaced(
                &step,
                &format!("EDGE_CURVE('{name}'"),
                "EDGE_CURVE('Member'",
            );
        }
        fs::write(&part, step).unwrap();
        answer(&project)
    };
    let (total, per_volume) = (run(&total), run(&per_volume));
    assert!(total.moved_m > 1.0e-3, "{:e}", total.moved_m);
    assert_close(total.moved_m, per_volume.moved_m, 1.0e-9);
    assert_close(total.turned_rad, per_volume.turned_rad, 1.0e-9);
    assert_close(reaction(&total, 0), -14.0e3, 1.0e-6);
    assert_close(reaction(&per_volume, 0), -14.0e3, 1.0e-6);
}
