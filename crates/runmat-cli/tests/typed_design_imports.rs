//! Run the guide with the public CLI so import lowering, builtin dispatch,
//! object access and provider-relative dependency resolution are all exercised.
#![cfg(feature = "occt-native")]
#[path = "support/fea_admission.rs"]
mod fea_admission;
#[path = "support/local_offline.rs"]
mod local_offline;

use std::{fs, path::Path, process::Command};

const GUIDE: &str = include_str!("../../../docs/design/mcad/scripting.md");

fn run(root: &Path, source: &str, solve: bool) {
    fs::write(root.join("point.m"), source).unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_runmat"));
    local_offline::configure(&mut cmd, root);
    cmd.current_dir(root).args(["run", "point.m"]);
    let _server = if solve {
        Some(fea_admission::AdmissionServer::configure(&mut cmd, root))
    } else {
        fea_admission::AdmissionServer::for_command(&mut cmd, root)
    };
    let result = cmd.output().unwrap();
    assert!(
        result.status.success(),
        "{source}\n{}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

fn sample(header: &str) -> &'static str {
    GUIDE
        .split_once(&format!("```{header}\n"))
        .unwrap()
        .1
        .split_once("\n```")
        .unwrap()
        .0
}

#[test]
fn script_sweeps_disc_and_moves_an_instance() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    for kind in [
        "part file=disc.part",
        "assembly file=rack.assembly",
        "circuit file=sensor.circuit",
    ] {
        fs::write(root.join(kind.split_once('=').unwrap().1), sample(kind)).unwrap();
    }
    let script = r#"import { disc } from "./disc.part"
import { rack } from "./rack.assembly"
import { sensor } from "./sensor.circuit"
for h = [2 8 2]
    p = design_run(disc, "h", sprintf("%g mm", h));
    assert(p.ok, p.diagnostics);
    assert(abs(p.volume.si - pi*0.007^2*h/1000) < 1e-12);
end
assert(disc.inputs.h.si == 0.005);
r = design_run(rack, "shift", "25 mm");
assert(r.ok, r.diagnostics);
T = r.occurrences(1).world;
assert(abs(T(1,4) - 0.025) < 1e-9);
board = design_run(sensor, "supply", "5 V");
assert(board.inputs.supply.si == 5);
assert(strcmp(board.pins.U1.VOUT.net, "OUT"));
"#;
    run(root, script, false);
}

#[test]
fn study_run_publishes_the_assessed_output_and_field() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("geometry")).unwrap();
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/simulation/examples");
    for file in [
        "cantilever-static.fea",
        "cantilever-static.materials.module",
        "geometry/cantilever.step",
    ] {
        fs::copy(examples.join(file), root.join(file)).unwrap();
    }
    run(
        root,
        r#"import { cantilever_static as beam } from "./cantilever-static.fea"
r = design_run(beam);
assert(r.outputs.tip_deflection.value.si > 0);
assert(~isempty(r.checks.deflection_limit.status));
u = fea.field(fea.results(r.results), fea.StructuralField.displacement());
assert(~isempty(u.values));
"#,
        true,
    );
}
