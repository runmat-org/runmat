//! A member without an orientation: `check` says how the run turns its section, and writing that
//! direction out changes nothing.
use super::structural_vertex_moment::{answer, example, example_project, replaced, with_rotation};
use super::*;

const COLUMNS: [&str; 2] = ["left_column", "right_column"];

/// The portal frame with a section 100 mm wide and 50 mm high, whose columns take `columns` as
/// their orientation.
fn frame(columns: Option<&str>) -> TempDir {
    let mut study = with_rotation(&replaced(
        &example("portal-frame.fea"),
        "height = 100 mm",
        "height = 50 mm",
    ));
    for column in COLUMNS {
        let line = format!("    assign orientation.frame_axes to geometry.frame.region.{column}\n");
        let turned = match columns {
            Some(name) => line.replace("frame_axes", name),
            None => String::new(),
        };
        study = replaced(&study, &line, &turned);
    }
    study = replaced(
        &study,
        "    orientation frame_axes { global_cartesian {} }\n",
        "    orientation frame_axes { global_cartesian {} }
    orientation column_axes { cartesian {
        origin = [0 mm, 0 mm, 0 mm]
        x_axis = [0, 0, 1]
        y_axis = [1, 0, 0]
    } }\n",
    );
    example_project(
        "portal-frame",
        &study,
        &example("portal-frame.materials.module"),
    )
}

fn advice(project: &TempDir) -> bool {
    let output = runmat(project, &["check", "src/main.fea"]);
    let text = String::from_utf8_lossy(&output.stdout).into_owned()
        + &String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{text}");
    text.contains("The members `left_column` and `right_column` have no orientation, so RunMat chose how their section is turned: its width lies along the global axis that is least in line with the member, for example x for a member along z.")
}

#[test]
fn the_direction_that_check_names_written_out_gives_the_same_sway() {
    let chosen = frame(None);
    let written = frame(Some("column_axes"));
    let global = frame(Some("frame_axes"));
    assert!(advice(&chosen));
    assert!(!advice(&written));
    assert!(!advice(&global));
    let sway = answer(&chosen).moved_m;
    assert_eq!(sway, answer(&written).moved_m);
    assert!((sway - 0.0329248).abs() < 1.0e-6, "{sway}");
    // The global axes turn the columns' width out of the plane of the frame.
    assert!((answer(&global).moved_m - 0.0838005).abs() < 1.0e-6);
}
