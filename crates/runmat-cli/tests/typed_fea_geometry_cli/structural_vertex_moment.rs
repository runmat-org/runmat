//! A moment on a vertex or an edge turns the beam or the shell there. Each study is compared
//! with a hand value. The portal frame gives the beams: the members a case leaves out keep their
//! section but take a material a million times softer, so the rest acts as a cantilever.
use super::structural_load_balance::{close, held_by, json_summary};
use super::*;

const YOUNGS_PA: f64 = 200.0e9;
const POISSON: f64 = 0.3;
const SIDE_M: f64 = 0.1;
const COLUMN_M: f64 = 3.0;
const GIRDER_M: f64 = 4.0;
const MOMENT_NM: f64 = 1000.0;

fn bending_stiffness() -> f64 {
    YOUNGS_PA * SIDE_M.powi(4) / 12.0
}

pub(super) fn example_project(name: &str, study: &str, materials: &str) -> TempDir {
    let examples =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/simulation/examples");
    let project = TempDir::new().unwrap();
    let source_root = project.path().join("src");
    fs::create_dir_all(source_root.join("geometry")).unwrap();
    fs::write(
        project.path().join("runmat.toml"),
        "[package]\nname = \"vertex-moment\"\n\n[sources]\nroots = [\"src\"]\n",
    )
    .unwrap();
    let geometry = format!("geometry/{name}.step");
    fs::copy(examples.join(&geometry), source_root.join(&geometry)).unwrap();
    fs::write(
        source_root.join(format!("{name}.materials.module")),
        materials,
    )
    .unwrap();
    fs::write(source_root.join("main.fea"), study).unwrap();
    project
}

pub(super) fn example(file: &str) -> String {
    let examples =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/simulation/examples");
    fs::read_to_string(examples.join(file)).unwrap()
}

pub(super) fn replaced(text: &str, from: &str, to: &str) -> String {
    assert!(text.contains(from), "{from}");
    text.replace(from, to)
}

/// Publishes the rotation of a published study beside its displacement.
pub(super) fn with_rotation(study: &str) -> String {
    let displacement = "    output displacement = analysis.static.field.node.displacement\n";
    replaced(
        study,
        displacement,
        &format!("{displacement}    output rotation = analysis.static.field.node.rotation\n"),
    )
}

/// Prints the largest movement and the largest turn of any node.
const READ: &str = "r = fea.results(fea.run(\"src/main.fea\"));
u = fea.field(r, fea.OutputField.named(\"displacement\"));
t = fea.field(r, fea.OutputField.named(\"rotation\"));
fprintf(\"moved %.15e\\n\", max(vecnorm(u.values, 2, 2)));
fprintf(\"turned %.15e\\n\", max(vecnorm(t.values, 2, 2)));
";

/// The portal frame with stiff `members`, loaded by `load` and held at both footings, at the
/// right top corner and by `extra`. The soft members then hang between fixed points and the
/// loaded corner, so the largest movement and the largest turn are those of the corner.
fn frame(members: &[&str], extra: &str, load: &str) -> TempDir {
    let mut study = example("portal-frame.fea");
    study = replaced(&study, "import { steel }", "import { steel, soft }");
    for member in ["left_column", "girder", "right_column", "ground"] {
        if !members.contains(&member) {
            study = replaced(
                &study,
                &format!("assign material.steel to geometry.frame.region.{member}\n"),
                &format!("assign material.soft to geometry.frame.region.{member}\n"),
            );
        }
    }
    study = replaced(
        &study,
        "force on geometry.frame.region.left_top = [10, 0, 0] kN",
        load,
    );
    study = replaced(
        &study,
        "    load wind {",
        &format!(
            "    constraint far_end {{ structural.fixed {{ target = geometry.frame.region.right_top }} }}
    {extra}
    load wind {{"
        ),
    );
    study = replaced(
        &study,
        "    region left_base : vertex",
        "    region right_top : vertex { select name \"Right top\"; expect exactly_one }
    region left_base : vertex",
    );
    let study = with_rotation(&study);
    let materials = format!(
        "{}material soft = {{
    mass_density = 7850 kg/m^3
    elastic = {{ youngs_modulus = 200 kPa, poisson_ratio = 0.3 }}
}}\n",
        example("portal-frame.materials.module")
    );
    example_project("portal-frame", &study, &materials)
}

pub(super) struct Answer {
    pub(super) moved_m: f64,
    turned_rad: f64,
    balance: Value,
}

pub(super) fn answer(project: &TempDir) -> Answer {
    let source = project.path().join("src");
    fs::write(source.join("read.m"), READ).unwrap();
    let succeed = |args: &[&str]| {
        let output = runmat(project, args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        output
    };
    let summary = json_summary(&succeed(&["run", "src/main.fea", "--json"]));
    let read = String::from_utf8_lossy(&succeed(&["run", "src/read.m"]).stdout).into_owned();
    let value = |name: &str| {
        read.lines()
            .find_map(|line| line.trim().strip_prefix(name)?.trim().parse().ok())
            .unwrap_or_else(|| panic!("{name} is missing from {read}"))
    };
    Answer {
        moved_m: value("moved"),
        turned_rad: value("turned"),
        balance: summary["load_balance"][0].clone(),
    }
}

fn assert_close(actual: f64, expected: f64, relative: f64) {
    assert!(
        close(actual, expected, relative),
        "{actual:e} against {expected:e}"
    );
}

#[test]
fn a_moment_on_the_free_end_of_a_beam_bends_it_by_m_l_over_e_i() {
    let tip = answer(&frame(
        &["left_column"],
        "",
        "moment on geometry.frame.region.left_top = [0, 1000, 0] N*m",
    ));
    let turn = MOMENT_NM * COLUMN_M / bending_stiffness();
    assert_close(tip.turned_rad, turn, 1.0e-4);
    assert_close(tip.moved_m, turn * COLUMN_M / 2.0, 1.0e-4);
}

#[test]
fn a_moment_about_the_axis_of_a_beam_twists_it_by_t_l_over_g_j() {
    let tip = answer(&frame(
        &["left_column"],
        "",
        "moment on geometry.frame.region.left_top = [0, 0, 1000] N*m",
    ));
    let shear_modulus = YOUNGS_PA / (2.0 * (1.0 + POISSON));
    // Torsion constant of a square of side a: 0.1406 a^4.
    let torsion = 0.1406 * SIDE_M.powi(4);
    assert_close(
        tip.turned_rad,
        MOMENT_NM * COLUMN_M / (shear_modulus * torsion),
        3.0e-3,
    );
}

#[test]
fn a_moment_on_the_joint_of_two_beams_turns_both() {
    let joint = answer(&frame(
        &["left_column", "girder"],
        "",
        "moment on geometry.frame.region.left_top = [0, 1000, 0] N*m",
    ));
    // Both far ends are fixed, so each member resists the turn with 4 E I / L.
    let stiffness = 4.0 * bending_stiffness() * (1.0 / COLUMN_M + 1.0 / GIRDER_M);
    assert_close(joint.turned_rad, MOMENT_NM / stiffness, 5.0e-3);
}

#[test]
fn a_moment_on_a_beam_end_held_by_a_spring_loads_the_spring() {
    let spring_n_per_m = 1.0e6;
    let tip = answer(&frame(
        &["left_column"],
        "connector stay { isotropic_ground_spring { target = geometry.frame.region.left_top; stiffness = 1000000 N/m } }",
        "moment on geometry.frame.region.left_top = [0, 1000, 0] N*m",
    ));
    // The end would move M L^2 / (2 E I) without the spring and yields L^3 / (3 E I) per newton.
    let free = MOMENT_NM * COLUMN_M.powi(2) / (2.0 * bending_stiffness());
    let compliance = COLUMN_M.powi(3) / (3.0 * bending_stiffness());
    let moved = free / (1.0 + spring_n_per_m * compliance);
    assert_close(
        held_by(&tip.balance, "stay", 0).abs(),
        spring_n_per_m * moved,
        1.0e-3,
    );
    // Only the footings answer the spring: the moment applies no force.
    assert!(
        tip.balance["relative_residual"].as_f64().unwrap() < 1.0e-6,
        "{:#}",
        tip.balance
    );
}

#[test]
fn a_moment_along_a_beam_edge_is_spread_by_length() {
    let tip = answer(&frame(
        &["left_column"],
        "",
        "moment on geometry.frame.region.left_column = [0, 1000, 0] N*m",
    ));
    // A moment M / L per length bends a cantilever by M (L - z) / L at the height z.
    let turn = MOMENT_NM * COLUMN_M / (2.0 * bending_stiffness());
    assert_close(tip.turned_rad, turn, 1.0e-3);
    assert_close(tip.moved_m, turn * COLUMN_M * 2.0 / 3.0, 1.0e-2);
}

#[test]
fn a_moment_on_the_free_edge_of_a_plate_bends_it_by_m_l_over_e_i() {
    let mut study = example("square-plate.fea");
    for edge in ["east", "north", "west"] {
        study = replaced(
            &study,
            &format!("    constraint clamp_{edge} {{ structural.fixed {{ target = geometry.plate.region.{edge} }} }}\n"),
            "",
        );
    }
    study = replaced(
        &study,
        "pressure on geometry.plate.region.panel = 1 kPa",
        "moment on geometry.plate.region.north = [100, 0, 0] N*m",
    );
    let study = with_rotation(&study);
    // Without Poisson's effect the plate bends like a beam 1 m wide.
    let materials = replaced(
        &example("square-plate.materials.module"),
        "poisson_ratio = 0.3",
        "poisson_ratio = 0",
    );
    let edge = answer(&example_project("square-plate", &study, &materials));
    let turn = 100.0 / (YOUNGS_PA * 0.01_f64.powi(3) / 12.0);
    assert_close(edge.turned_rad, turn, 1.0e-2);
    assert_close(edge.moved_m, turn / 2.0, 1.0e-2);
}

#[test]
fn a_moment_on_a_vertex_or_edge_of_a_solid_says_what_to_use_instead() {
    for (kind, entity) in [("edge", "EDGE_CURVE('',"), ("vertex", "VERTEX_POINT('',")] {
        let mut study = example("cantilever-static.fea");
        study = replaced(
            &study,
            "    region body : solid",
            &format!(
                "    region corner : {kind} {{ select name \"Corner\"; expect exactly_one }}
    region body : solid"
            ),
        );
        study = replaced(
            &study,
            "traction on geometry.beam.region.loaded_end = [0, 0, -100000] Pa",
            "moment on geometry.beam.region.corner = [0, 1000, 0] N*m",
        );
        let materials = example("cantilever-static.materials.module");
        let project = example_project("cantilever", &study, &materials);
        fs::write(
            project
                .path()
                .join("src/cantilever-static.materials.module"),
            &materials,
        )
        .unwrap();
        let geometry = project.path().join("src/geometry/cantilever.step");
        let step = fs::read_to_string(&geometry).unwrap();
        let named = step.replacen(entity, &entity.replace("''", "'Corner'"), 1);
        assert_ne!(named, step);
        fs::write(&geometry, named).unwrap();
        let output = runmat(&project, &["run", "src/main.fea"]);
        let text = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{kind}: {text}");
        assert!(
            text.contains("Load `end_traction` puts a moment on a vertex or edge of a solid, which can't carry one. Put the moment on a face, or use a pair of forces."),
            "{kind}: {text}"
        );
    }
}
