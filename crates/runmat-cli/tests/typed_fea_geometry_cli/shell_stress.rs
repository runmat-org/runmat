//! The largest von Mises stress of a clamped plate against its series solution.
use super::*;

const PLATE: &str = "square-plate.fea";

/// Runs the documented plate at `size` with a limit on its largest von Mises stress.
fn largest_stress(size: &str, over: &str, maximum: &str) -> (f64, String) {
    let examples =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/simulation/examples");
    let project = TempDir::new().unwrap();
    fs::create_dir_all(project.path().join("geometry")).unwrap();
    for file in [
        "square-plate.materials.module",
        "geometry/square-plate.step",
    ] {
        fs::copy(examples.join(file), project.path().join(file)).unwrap();
    }
    let source = fs::read_to_string(examples.join(PLATE)).unwrap();
    let output = "    output displacement = analysis.static.field.node.displacement\n";
    let documented = "target_size = 25 mm";
    assert_eq!(source.matches(output).count(), 1);
    assert_eq!(source.matches(documented).count(), 1);
    // The same face under a second name.
    let panel = "region panel : face { select name \"Plate\"; expect exactly_one }";
    assert_eq!(source.matches(panel).count(), 1);
    let again = panel.replace("region panel", "region again");
    let source = source
        .replace(panel, &format!("{panel}\n    {again}"))
        .replace(documented, &format!("target_size = {size}"))
        .replace(
            output,
            &format!(
                "    output stress = max(analysis.static.field.element.shell_von_mises, over = {over})
    assessment strength {{
        value = output.stress
        maximum = {maximum}
        evidence = authored_samples
    }}\n"
            ),
        );
    fs::write(project.path().join(PLATE), source).unwrap();
    let output = runmat(&project, &["run", PLATE, "--json"]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let payload: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
        panic!(
            "{error}:\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        )
    });
    let result = &payload["assessments"][0]["result"];
    let value = result["measured"]["value_si"]
        .as_f64()
        .unwrap_or_else(|| panic!("{payload:#}"));
    (value, result["status"].as_str().unwrap().to_owned())
}

/// 1 kPa on a clamped 1 m plate of 10 mm: the moment at the middle of an edge is 0.0513 p a^2
/// across it and 0.3 of that along it, on both surfaces. A triangle holds the value at its center,
/// so the largest approaches this from below as the triangles at the edge shrink.
#[test]
fn the_largest_stress_of_a_clamped_plate_approaches_the_series_solution() {
    let hand = 6.0 * 0.0513 * 1.0e3 / 0.01_f64.powi(2) * (1.0 - 0.3 + 0.09_f64).sqrt();
    let panel = "geometry.plate.region.panel";
    let (coarse, status) = largest_stress("25 mm", panel, "3 MPa");
    assert_eq!(status, "passed");
    let (again, _) = largest_stress("25 mm", "geometry.plate.region.again", "3 MPa");
    assert_eq!(again, coarse);
    let (fine, status) = largest_stress("12.5 mm", panel, "2 MPa");
    assert_eq!(status, "failed");
    let short = |value: f64| (hand - value) / hand;
    assert!(
        short(coarse) > 0.0 && short(coarse) < 0.04,
        "{coarse} against {hand}"
    );
    assert!(
        short(fine) > 0.0 && short(fine) < 0.6 * short(coarse),
        "{fine} against {hand}"
    );
}
