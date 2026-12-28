use serde_json::Value;
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use tempfile::TempDir;

use runmat_analysis_core::{AnalysisModel, ExcitationTarget, PropertyRegionScope};
use runmat_meshing_core::{CanonicalMeshingContract, MeshingEvidence, SolverMeshArtifact};

#[path = "support/local_offline.rs"]
mod local_offline;
#[path = "support/fea_admission.rs"]
mod fea_admission;

fn runmat(temp: &TempDir, args: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_runmat"));
    local_offline::configure(&mut command, temp.path());
    command.current_dir(temp.path()).args(args);
    command
        .env_remove("RUNMAT_CONFIG")
        .env(
            "RUNMAT_PACKAGE_CACHE_DIR",
            temp.path().join("package-cache"),
        )
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            temp.path().join("execution-state"),
        );
    let _admission = fea_admission::AdmissionServer::for_command(&mut command, temp.path());
    command.output().expect("run runmat check")
}

fn runmat_with_env(temp: &TempDir, args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_runmat"));
    local_offline::configure(&mut command, temp.path());
    command.current_dir(temp.path()).args(args);
    command
        .env_remove("RUNMAT_CONFIG")
        .env_remove("NO_COLOR")
        .env_remove("CLICOLOR")
        .env_remove("CLICOLOR_FORCE")
        .env_remove("FORCE_COLOR")
        .env_remove("TERM");
    for (key, value) in env {
        command.env(key, value);
    }
    let _admission = fea_admission::AdmissionServer::for_command(&mut command, temp.path());
    command.output().expect("run runmat check")
}

fn repository_fixture(temp: &TempDir) -> PathBuf {
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixture = temp.path().join("repository");
    let destination = fixture.join("docs/simulation/examples");
    if !destination.exists() {
        fn copy_sources(source: &std::path::Path, destination: &std::path::Path) {
            fs::create_dir_all(destination).unwrap();
            for entry in fs::read_dir(source).unwrap() {
                let entry = entry.unwrap();
                // Saved selections/caches belong to their current operator/CAD revision,
                // not this independent documentation fixture. Never mutate the originals.
                if entry.file_name().to_string_lossy().starts_with('.') {
                    continue;
                }
                if entry.file_type().unwrap().is_dir() {
                    copy_sources(&entry.path(), &destination.join(entry.file_name()));
                } else if entry.file_type().unwrap().is_file() {
                    fs::copy(entry.path(), destination.join(entry.file_name())).unwrap();
                }
            }
        }
        copy_sources(&repository.join("docs/simulation/examples"), &destination);
    }
    fixture
}

fn runmat_from_repository(temp: &TempDir, args: &[&str]) -> Output {
    let mut command = repository_command(temp, args);
    let _admission = fea_admission::AdmissionServer::for_command(&mut command, temp.path());
    command.output().expect("run repository FEA example")
}

fn repository_command(temp: &TempDir, args: &[&str]) -> Command {
    let repository = repository_fixture(temp);
    let config = temp.path().join("runmat.toml");
    let artifact_root =
        toml::Value::String(temp.path().join("artifacts").to_string_lossy().into_owned());
    let study_artifact_root = toml::Value::String(
        temp.path()
            .join("study-artifacts")
            .to_string_lossy()
            .into_owned(),
    );
    fs::write(
        &config,
        format!(
            "[runtime.accelerate]\nenabled = false\nprovider = \"inprocess\"\n\n[runtime.fea]\nartifact_store = \"filesystem\"\nartifact_root = {artifact_root}\nstudy_artifact_root = {study_artifact_root}\n"
        ),
    )
    .unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_runmat"));
    local_offline::configure(&mut command, temp.path());
    command
        .current_dir(repository)
        .args(args)
        .env("RUNMAT_CONFIG", config)
        .env(
            "RUNMAT_PACKAGE_CACHE_DIR",
            temp.path().join("package-cache"),
        )
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            temp.path().join("execution-state"),
        );
    command
}

fn assert_fea_checks(temp: &TempDir, path: &str) {
    let output = runmat_from_repository(temp, &["check", path, "--json"]);
    assert!(
        output.status.success(),
        "{path} failed check:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(payload["kind"], "fea", "{path}");
    assert_eq!(payload["status"], "valid", "{path}");
    assert_eq!(payload["diagnostics"], serde_json::json!([]), "{path}");
}

fn fea_plan(temp: &TempDir, path: &str) -> Value {
    let output = runmat_from_repository(temp, &["plan", path, "--json"]);
    assert!(
        output.status.success(),
        "{path} failed plan:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// A rerun is a new attempt of the same definition: identical definition, mesh and inventory,
/// distinct attempt run ids, the same definition run ids, and the definition run id resolves to
/// the latest attempt.
fn assert_repeated_result_identity(temp: &TempDir, path: &str, first: &Value) {
    let repeated = runmat_from_repository(temp, &["run", path, "--json"]);
    assert!(
        repeated.status.success(),
        "{path} failed repeated run:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&repeated.stdout),
        String::from_utf8_lossy(&repeated.stderr)
    );
    let repeated: Value = serde_json::from_slice(&repeated.stdout).unwrap();
    for field in [
        "study_definition_digest",
        "mesh_digest",
        "nodes",
        "elements",
        "boundary_faces",
        "definition_run_ids",
    ] {
        assert_eq!(
            repeated[field], first[field],
            "{path} changed verified result field `{field}` on repeat"
        );
    }
    assert_ne!(
        repeated["step_run_ids"], first["step_run_ids"],
        "{path} reused an earlier attempt instead of publishing a fresh one"
    );
    let latest = repeated["step_run_ids"][0]
        .as_str()
        .expect("latest attempt id");
    let definition = repeated["definition_run_ids"][0]
        .as_str()
        .expect("definition run id");
    let script_path = temp.path().join("latest-attempt.m");
    fs::write(
        &script_path,
        format!("r = fea.results(\"{definition}\");\ndisp(r.run_id);\n"),
    )
    .unwrap();
    let output = runmat_from_repository(
        temp,
        &["run", script_path.to_str().expect("UTF-8 script path")],
    );
    assert!(
        output.status.success(),
        "latest-attempt query failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains(latest),
        "definition run id did not resolve to the latest attempt `{latest}`"
    );
}

#[test]
fn canonical_fea_documentation_examples_check_cleanly() {
    let temp = TempDir::new().unwrap();
    for name in [
        "structural-static.fea",
        "structural-transient.fea",
        "modal-response-spectrum.fea",
        "modal-random-response.fea",
        "acoustic-cavity-harmonic.fea",
        "acoustic-duct-modes.fea",
        "acoustic-duct-pulse.fea",
        "trace-impedance.fea",
    ] {
        let path = format!("docs/simulation/examples/{name}");
        assert_fea_checks(&temp, &path);
    }
}

// witness: FEA-EM-LINE-001/public_study @ quasi_static_tem/tri3/public_study; coverage: partial;
//   boundary: The page's trace-impedance example runs both studies through `runmat run`: the
//   single-ended microstrip publishes Z0 within [49.7, 50.7] Ω and the edge-coupled pair Zdiff
//   within [98.7, 100.7] Ω on the default graded mesh, inline stackup; the layout-file stackup
//   is covered at check time only.
#[test]
fn trace_impedance_example_publishes_the_microstrip_and_pair_impedances() {
    let temp = TempDir::new().unwrap();
    let examples = repository_fixture(&temp).join("docs/simulation/examples");
    let source = fs::read_to_string(examples.join("trace-impedance.fea")).unwrap();
    let anchor_single = "    output delay = analysis.line.delay.line\n";
    let anchor_pair = "    output l = analysis.lines.inductance\n";
    assert!(source.contains(anchor_single) && source.contains(anchor_pair));
    let witness = source
        .replace(
            anchor_single,
            &format!("{anchor_single}    assessment z0_band {{ value = output.z0; minimum = 49.7 V/A; maximum = 50.7 V/A; evidence = authored_samples }}\n"),
        )
        .replace(
            anchor_pair,
            &format!("{anchor_pair}    assessment zdiff_band {{ value = output.z_diff; minimum = 98.7 V/A; maximum = 100.7 V/A; evidence = authored_samples }}\n"),
        );
    fs::write(examples.join("trace-impedance.witness.fea"), witness).unwrap();
    let path = "docs/simulation/examples/trace-impedance.witness.fea";
    for (study, assessment, label) in [
        ("microstrip", "z0_band", "Z0"),
        ("differential_pair", "zdiff_band", "Zdiff"),
    ] {
        let output = runmat_from_repository(&temp, &["run", path, "--study", study, "--json"]);
        assert!(
            output.status.success(),
            "{path} --study {study} failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
        let manifest_path = payload["result_manifest_artifact_path"]
            .as_str()
            .unwrap_or_else(|| panic!("{study}: no manifest path in {payload}"));
        let manifest: Value = serde_json::from_slice(&fs::read(manifest_path).unwrap()).unwrap();
        assert_eq!(manifest["public_run"]["run_status"], "completed", "{study}");
        assert_eq!(
            manifest["public_run"]["numerically_acceptable"], true,
            "{study}"
        );
        let value = passed_assessment(&payload, assessment);
        eprintln!("trace-impedance {study}: {label} = {value} Ω");
    }
}

#[test]
fn representative_documentation_plans_expose_the_complete_resolved_contract() {
    struct Expected<'a> {
        file: &'a str,
        root: &'a str,
        model: &'a str,
        steps: &'a [(&'a str, &'a str)],
        outputs: &'a [&'a str],
        material_assignments: usize,
        response_spectra: usize,
        random_excitations: usize,
    }

    let cases = [
        Expected {
            file: "structural-static.fea",
            root: "structural_static",
            model: "loaded_bracket",
            steps: &[("static", "static")],
            outputs: &["displacement", "von_mises"],
            material_assignments: 2,
            response_spectra: 0,
            random_excitations: 0,
        },
        Expected {
            file: "structural-transient.fea",
            root: "structural_transient",
            model: "impulsive_bracket",
            steps: &[("response", "transient_response")],
            outputs: &["displacement"],
            material_assignments: 1,
            response_spectra: 0,
            random_excitations: 0,
        },
        Expected {
            file: "modal-response-spectrum.fea",
            root: "modal_response_spectrum",
            model: "launch_bracket",
            steps: &[
                ("modes", "modal_extraction"),
                ("response_spectrum", "modal_response_spectrum"),
            ],
            outputs: &["displacement"],
            material_assignments: 1,
            response_spectra: 1,
            random_excitations: 0,
        },
        Expected {
            file: "modal-random-response.fea",
            root: "modal_random_response",
            model: "random_environment",
            steps: &[
                ("modes", "modal_extraction"),
                ("random_response", "random_response"),
            ],
            outputs: &["displacement"],
            material_assignments: 1,
            response_spectra: 0,
            random_excitations: 1,
        },
        Expected {
            file: "acoustic-cavity-harmonic.fea",
            root: "acoustic_cavity_harmonic",
            model: "cavity",
            steps: &[("harmonic", "harmonic_response")],
            outputs: &["pressure"],
            material_assignments: 1,
            response_spectra: 0,
            random_excitations: 0,
        },
    ];
    let temp = TempDir::new().unwrap();
    for expected in cases {
        let path = format!("docs/simulation/examples/{}", expected.file);
        let plan = fea_plan(&temp, &path);
        assert_eq!(plan["schema_version"], 1, "{path}");
        assert_eq!(plan["root_kind"], "study", "{path}");
        assert_eq!(plan["root_id"], expected.root, "{path}");
        assert!(plan["geometry_dependencies"].as_array().is_some(), "{path}");

        let models = plan["model_closure"].as_array().expect("model closure");
        assert_eq!(models.len(), 1, "{path}");
        let model = &models[0];
        assert_eq!(model["model_id"], expected.model, "{path}");
        assert_eq!(
            model["response_spectra"].as_array().unwrap().len(),
            expected.response_spectra,
            "{path}"
        );
        assert_eq!(
            model["random_excitations"].as_array().unwrap().len(),
            expected.random_excitations,
            "{path}"
        );
        assert_eq!(
            plan["material_catalog"].as_array().unwrap().len(),
            1,
            "{path}"
        );
        assert_eq!(
            model["material_assignments"].as_array().unwrap().len(),
            expected.material_assignments,
            "{path}"
        );

        let steps = plan["study"]["sequence"]["steps"]
            .as_array()
            .expect("procedure steps");
        assert_eq!(steps.len(), expected.steps.len(), "{path}");
        for (step, (step_id, procedure)) in steps.iter().zip(expected.steps) {
            assert_eq!(step["step_id"], *step_id, "{path}");
            assert_eq!(step["procedure"], *procedure, "{path}");
        }
        let outputs = plan["study"]["outputs"]
            .as_array()
            .expect("authored outputs")
            .iter()
            .map(|output| output["output_id"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(outputs, expected.outputs, "{path}");
        assert_eq!(
            plan["mesh"]["geometry"], plan["study"]["geometry"]["definition"],
            "{path}"
        );
    }
}

// witness: FEA-PUBLIC-STUDIES-001/docs_examples_run @
//   shared_infrastructure/canonical_mixed_topology/public_study; coverage: partial;
//   boundary: The structural static STEP documentation example runs from the CLI and publishes
//   fields; the other examples are separate cases.
#[test]
fn structural_static_step_documentation_example_runs_and_publishes_fields() {
    let temp = TempDir::new().unwrap();
    let path = "docs/simulation/examples/structural-static.fea";
    let output = runmat_from_repository(&temp, &["run", path, "--json"]);
    assert!(
        output.status.success(),
        "{path} failed run:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(payload["root_id"], "structural_static");
    assert_eq!(payload["procedure"], "structural_linear_sequence");
    let manifest_path = payload["result_manifest_artifact_path"]
        .as_str()
        .expect("STEP study manifest path");
    let manifest: Value = serde_json::from_slice(&fs::read(manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["public_run"]["run_status"], "completed");
    assert_eq!(manifest["public_run"]["numerically_acceptable"], true);
    assert_eq!(
        manifest["public_run"]["steps"][0]["quality_reasons"],
        serde_json::json!([])
    );
    let mesh_path = temp.path().join("standalone-two-box.mesh.cbor");
    let evidence_path = temp.path().join("standalone-two-box.evidence.cbor");
    let standalone = runmat_from_repository(
        &temp,
        &[
            "mesh",
            "docs/simulation/examples/geometry/two-box-assembly.step",
            "--source-units",
            "meter",
            "--target-size",
            "1.5",
            "--deviation",
            "0.05",
            "--max-elements",
            "10000000",
            "--seed",
            "0",
            "--output",
            mesh_path.to_str().expect("UTF-8 mesh path"),
            "--evidence",
            evidence_path.to_str().expect("UTF-8 evidence path"),
            "--json",
        ],
    );
    assert!(
        standalone.status.success(),
        "standalone STEP mesh failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&standalone.stdout),
        String::from_utf8_lossy(&standalone.stderr)
    );
    let mesh = SolverMeshArtifact::canonical_decode(&fs::read(&mesh_path).unwrap()).unwrap();
    let evidence = MeshingEvidence::canonical_decode(&fs::read(&evidence_path).unwrap()).unwrap();
    evidence.validate(&mesh).expect("standalone mesh evidence");
    let manifest_digest = manifest["solver_mesh_digest"]
        .as_array()
        .expect("study solver mesh digest")
        .iter()
        .map(|byte| u8::try_from(byte.as_u64().expect("digest byte")).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(manifest_digest, mesh.canonical_digest.bytes().to_vec());
    assert_eq!(
        manifest["meshing_evidence"]["artifact_digest"],
        manifest["solver_mesh_digest"]
    );
    assert_eq!(evidence.artifact_digest, mesh.canonical_digest);
    // Golden counts for the authored independent-definition STEP fixture,
    // qualified by two byte-identical standalone meshes with seed zero.
    // Face gaps are sized to at least one element layer across (thin-layer sizing): over a
    // whole face when all its edges face the gap, otherwise from the edges that do. Gaps are
    // located where they are measured and narrow faces size only along their length, so the
    // 1 x 2 x 3 m boxes mesh closer to the 1.5 m target than the (584, 2330, 776) of 9bb447a159.
    // Each box is 1 m thick in x, below the target, so its two 2 x 3 m x faces are the sides of a
    // 1 m wall: one layer across, sqrt(2) x 1 m = 1.41 m over each face (the diagonal of a cell
    // as wide as the wall is thick) and 0.5 m edge sources across it. Sizing the faces at the
    // 1 m thickness itself left no cell able to span the wall and meshed to (360, 1278, 528),
    // 9.766e-10 m peak displacement. Before e7484361c9 a face with a reversed use
    // (left_support, sense .F.) had its material sides inside out, the x faces did not oppose,
    // and the boxes meshed to (238, 582, 464) with peak displacement 6.1 % low. Shape repair's
    // 5 degree Euclidean dihedral floor (5b49bc8633) repairs the slivers the metric Jacobian
    // admitted, which moved the mesh from (343, 1251, 498) at 9.709e-10 m. This mesh gives
    // 9.734e-10 m, within 3.6 % of a 0.2 m reference mesh (9,104 nodes, 1.0094e-9 m).
    assert_eq!(
        (
            mesh.topology.nodes.len(),
            mesh.topology.volume_elements.len(),
            mesh.topology.boundary_faces.len()
        ),
        (349, 1255, 498)
    );

    let model: AnalysisModel =
        serde_json::from_value(manifest["compiled"]["model"].clone()).unwrap();
    let resolved_solids = model
        .material_assignments
        .iter()
        .map(|assignment| {
            let PropertyRegionScope::Region(selection) = assignment.target.scope() else {
                panic!("two-box material must select one resolved solid");
            };
            let [solid] = selection.resolved_entities() else {
                panic!("two-box material must resolve one solid occurrence");
            };
            assert!(mesh
                .topology
                .volume_elements
                .iter()
                .any(|element| element.provenance.contains(solid)));
            solid.clone()
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(resolved_solids.len(), 2);
    let boundary_targets = model
        .constraints
        .iter()
        .filter_map(|constraint| constraint.target())
        .chain(model.excitations.iter().filter_map(|action| {
            let ExcitationTarget::Region(target) = &action.excitation().target else {
                return None;
            };
            Some(target)
        }))
        .collect::<Vec<_>>();
    assert_eq!(boundary_targets.len(), 3);
    for target in boundary_targets {
        let [face] = target.resolved_entities() else {
            panic!("two-box boundary target must resolve one face occurrence");
        };
        assert!(mesh
            .topology
            .boundary_faces
            .iter()
            .any(|boundary| boundary.provenance.contains(face)));
    }
    let step_run_id = payload["step_run_ids"]
        .as_array()
        .and_then(|steps| steps.first())
        .and_then(Value::as_str)
        .expect("static step run id");
    assert_repeated_result_identity(&temp, path, &payload);

    let script_path = temp.path().join("static-fields.m");
    fs::write(
        &script_path,
        format!(
            "results = fea.results(\"{step_run_id}\");\ndisplacement = fea.field(results, fea.OutputField.named(\"displacement\"));\ndisplacementPage = fea.fieldPage(displacement, 1, 3);\nstress = fea.field(results, fea.OutputField.named(\"von_mises\"));\nstressPage = fea.fieldPage(stress, 1, 3);\ndisp(displacement.field_id);\ndisp(displacementPage.count);\ndisp(stress.field_id);\ndisp(stressPage.count);\n"
        ),
    )
    .unwrap();
    let fields = runmat_from_repository(
        &temp,
        &["run", script_path.to_str().expect("UTF-8 script path")],
    );
    assert!(
        fields.status.success(),
        "STEP-backed result field smoke failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&fields.stdout),
        String::from_utf8_lossy(&fields.stderr)
    );
    let stdout = String::from_utf8_lossy(&fields.stdout);
    assert!(stdout.contains("displacement"));
    assert!(stdout.contains("von_mises"));
}

// witness: FEA-PUBLIC-STUDIES-001/docs_examples_run @
//   shared_infrastructure/canonical_mixed_topology/public_study; coverage: partial;
//   boundary: The response-spectrum documentation example runs its two-step study.
#[test]
fn response_spectrum_documentation_example_runs_its_two_step_study() {
    let temp = TempDir::new().unwrap();
    let path = "docs/simulation/examples/modal-response-spectrum.fea";
    let output = runmat_from_repository(&temp, &["run", path, "--json"]);
    assert!(
        output.status.success(),
        "{path} failed run:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(payload["root_id"], "modal_response_spectrum");
    assert_eq!(payload["procedure"], "structural_modal_response_spectrum");
    let step_run_ids = payload["step_run_ids"]
        .as_array()
        .expect("study step run ids");
    assert_eq!(step_run_ids.len(), 2);
    let response_run_id = step_run_ids[1]
        .as_str()
        .expect("response-spectrum step run id");

    let script_path = temp.path().join("response-spectrum-field.m");
    fs::write(
        &script_path,
        format!(
            "response = fea.results(\"{response_run_id}\");\nfield = fea.field(response, fea.ResponseSpectrumField.pseudoAcceleration());\npage = fea.fieldPage(field, 1, 3);\ndisp(field.field_id);\ndisp(field.statistic);\ndisp(page.count);\n"
        ),
    )
    .unwrap();
    let output = runmat_from_repository(
        &temp,
        &["run", script_path.to_str().expect("UTF-8 script path")],
    );
    assert!(
        output.status.success(),
        "response-spectrum language field smoke failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("structural.response_spectrum.nodal.pseudo_acceleration"));
    assert!(stdout.contains("component_magnitude_envelope"));
    assert!(stdout.contains("3"));
}

#[test]
fn named_response_spectrum_generator_materializes_before_the_solve() {
    let temp = TempDir::new().unwrap();
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    fs::write(
        temp.path().join("runmat.toml"),
        "[package]\nname = \"fea-spectrum-generator\"\n\n[sources]\nroots = [\".\"]\n",
    )
    .unwrap();
    fs::write(
        temp.path().join("design_input.m"),
        "function y = design_input(frequency, scale)\narguments\n    frequency (:,1) double\n    scale (1,1) double\nend\ny = scale .* (1 + 0 .* frequency);\nend\n",
    )
    .unwrap();
    let source = repository.join("docs/simulation/examples/modal-response-spectrum.fea");
    fs::copy(
        repository.join("docs/simulation/examples/modal-response-spectrum.materials.module"),
        temp.path().join("modal-response-spectrum.materials.module"),
    )
    .unwrap();
    fs::create_dir_all(temp.path().join("geometry")).unwrap();
    fs::copy(
        repository.join("crates/runmat-geometry/io/tests/fixtures/box.brep"),
        temp.path().join("geometry/box.brep"),
    )
    .unwrap();
    let document = format!(
        "import {{ design_input }} from \"./design_input.m\"\n\n{}",
        fs::read_to_string(source).unwrap().replace(
            "        ordinates = [1.2, 1.2, 2.5, 1.8, 0.7] g",
            "        generated by design_input { arguments { scale = 1.5 } }",
        )
    );
    fs::write(temp.path().join("study.fea"), document).unwrap();

    let checked = runmat(&temp, &["check", "study.fea", "--json"]);
    assert!(
        checked.status.success(),
        "generated response spectrum failed check:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&checked.stdout),
        String::from_utf8_lossy(&checked.stderr)
    );

    let run = runmat(&temp, &["run", "study.fea", "--json"]);
    assert!(
        run.status.success(),
        "generated response spectrum failed run:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&run.stdout).unwrap()["root_id"],
        "modal_response_spectrum"
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&run.stdout).unwrap()["procedure"],
        "structural_modal_response_spectrum"
    );
}

// witness: FEA-PUBLIC-STUDIES-001/docs_examples_run @
//   shared_infrastructure/canonical_mixed_topology/public_study; coverage: partial;
//   boundary: The random-response documentation example runs and exposes paged statistical fields.
#[test]
fn random_response_documentation_example_exposes_paged_statistical_fields() {
    let temp = TempDir::new().unwrap();
    let path = "docs/simulation/examples/modal-random-response.fea";
    let run = runmat_from_repository(&temp, &["run", path, "--json"]);
    assert!(
        run.status.success(),
        "{path} failed run:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let payload: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(payload["procedure"], "structural_random_response");
    let response_run_id = payload["step_run_ids"]
        .as_array()
        .and_then(|steps| steps.get(1))
        .and_then(Value::as_str)
        .expect("random-response step run id");
    let script_path = temp.path().join("random-response-fields.m");
    fs::write(
        &script_path,
        format!(
            "response = fea.results(\"{response_run_id}\");\nrms = fea.field(response, fea.RandomResponseField.rms(fea.StructuralField.displacement()));\nrmsPage = fea.fieldPage(rms, 1, 3);\nvariance = fea.field(response, fea.RandomResponseField.variance(fea.StructuralField.stress()));\nvariancePage = fea.fieldPage(variance, 1, 3);\ndisp(rms.field_id);\ndisp(rms.statistic);\ndisp(rmsPage.count);\ndisp(variance.field_id);\ndisp(variance.statistic);\ndisp(variancePage.count);\n"
        ),
    )
    .unwrap();
    let output = runmat_from_repository(
        &temp,
        &["run", script_path.to_str().expect("UTF-8 script path")],
    );
    assert!(
        output.status.success(),
        "random-response language field smoke failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("structural.random_response.rms.displacement"));
    assert!(stdout.contains("root_mean_square"));
    assert!(stdout.contains("structural.random_response.variance.stress"));
    assert!(stdout.contains("variance"));
}

#[test]
fn fea_check_and_run_materialize_a_named_project_signal_generator() {
    let temp = TempDir::new().unwrap();
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    fs::write(
        temp.path().join("runmat.toml"),
        "[package]\nname = \"fea-callable-check\"\n\n[sources]\nroots = [\".\"]\n",
    )
    .unwrap();
    fs::write(
        temp.path().join("pulse.m"),
        "function y = pulse(t, magnitude)\narguments\n    t (:,1) double\n    magnitude (1,1) double\nend\ny = magnitude .* (1 + 0 .* t);\nend\n",
    )
    .unwrap();
    let fixture = repository.join("docs/simulation/examples/structural-transient.fea");
    fs::copy(
        repository.join("docs/simulation/examples/structural-transient.materials.module"),
        temp.path().join("structural-transient.materials.module"),
    )
    .unwrap();
    fs::create_dir_all(temp.path().join("geometry")).unwrap();
    fs::copy(
        repository.join("crates/runmat-geometry/io/tests/fixtures/box.brep"),
        temp.path().join("geometry/box.brep"),
    )
    .unwrap();
    let document = format!(
        "import {{ pulse }} from \"./pulse.m\"\n\n{}",
        fs::read_to_string(fixture)
            .unwrap()
        .replace("            end_time = 0.1 s", "            end_time = 0.003 s")
        .replace(
            "        samples = [\n            { at = 0 s, value = 0 N },\n            { at = 0.01 s, value = 1 kN },\n            { at = 0.02 s, value = 0 N },\n            { at = 0.1 s, value = 0 N },\n        ]\n        interpolation = linear\n        extrapolation = reject",
            "        generated by pulse {\n            arguments { magnitude = 1000 }\n            sample from 0 s to 0.003 s at 1 kHz\n            interpolation = linear\n            extrapolation = reject\n            tolerance = 1e-6 N\n        }",
        )
    );
    fs::write(temp.path().join("study.fea"), document).unwrap();

    let output = runmat(&temp, &["check", "study.fea", "--json"]);
    assert!(
        output.status.success(),
        "callable-backed study failed check:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(payload["status"], "valid");

    let output = runmat(&temp, &["run", "study.fea", "--json"]);
    assert!(
        output.status.success(),
        "callable-backed study failed run:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(payload["root_id"], "structural_transient");
    assert_eq!(payload["procedure"], "structural_transient");
    assert!(payload["study_definition_digest"].as_str().is_some());
}

// witness: FEA-PUBLIC-STUDIES-001/docs_examples_run @
//   shared_infrastructure/canonical_mixed_topology/public_study; coverage: partial;
//   boundary: The acoustic cavity harmonic example runs its frequency sweep to a completed,
//   numerically acceptable run.
#[test]
fn acoustic_cavity_example_runs_its_certified_frequency_sweep() {
    let temp = TempDir::new().unwrap();
    let path = "docs/simulation/examples/acoustic-cavity-harmonic.fea";
    let output = runmat_from_repository(&temp, &["run", path, "--json"]);
    assert!(
        output.status.success(),
        "{path} failed run:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(payload["root_id"], "acoustic_cavity_harmonic");
    let manifest_path = payload["result_manifest_artifact_path"]
        .as_str()
        .expect("acoustic study manifest path");
    let manifest: Value = serde_json::from_slice(&fs::read(manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["public_run"]["run_status"], "completed");
    assert_eq!(manifest["public_run"]["numerically_acceptable"], true);
}

#[test]
fn signed_in_local_simulation_completes_without_a_server_lease() {
    let temp = TempDir::new().unwrap();
    let path = "docs/simulation/examples/acoustic-cavity-harmonic.fea";
    let mut command = repository_command(&temp, &["run", path, "--json"]);
    let server = fea_admission::AdmissionServer::configure(&mut command, temp.path());
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(payload["root_id"], "acoustic_cavity_harmonic");
    let journal = server.journal();
    assert!(journal.requests.is_empty(), "{:?}", journal.requests);
}

#[test]
fn unresolved_function_is_a_warning_by_default_and_an_error_when_denied() {
    let temp = TempDir::new().unwrap();
    fs::write(
        temp.path().join("main.m"),
        "value = definitely_missing(1);\n",
    )
    .unwrap();

    let default = runmat(&temp, &["check", "main.m"]);
    assert!(default.status.success(), "{default:?}");
    let stdout = String::from_utf8(default.stdout).unwrap();
    assert!(stdout.contains("warning[RM-RES0001]: cannot find function `definitely_missing`"));
    assert!(stdout.contains("checked main.m: 0 error(s), 1 warning(s)"));

    let denied = runmat(&temp, &["check", "main.m", "-D", "warnings"]);
    assert!(!denied.status.success(), "{denied:?}");
    let stdout = String::from_utf8(denied.stdout).unwrap();
    assert!(stdout.contains("warning[RM-RES0001]"));
}

#[test]
fn json_output_is_stable_and_contains_source_coordinates() {
    let temp = TempDir::new().unwrap();
    fs::write(
        temp.path().join("runmat.toml"),
        "[package]\nname = \"check-json\"\n\n[sources]\nroots = [\".\"]\n",
    )
    .unwrap();
    fs::write(
        temp.path().join("main.m"),
        "value = definitely_missing(1);\n",
    )
    .unwrap();

    let output = runmat(&temp, &["check", "main.m", "--json"]);
    assert!(output.status.success(), "{output:?}");
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(payload["schema_version"], 1);
    assert_eq!(payload["outcome"], "warnings");
    assert_eq!(payload["summary"]["warnings"], 1);
    assert_eq!(payload["diagnostics"][0]["code"], "RM-RES0001");
    assert_eq!(payload["diagnostics"][0]["severity"], "warning");
    assert_eq!(payload["diagnostics"][0]["primary"]["line"], 1);
    assert_eq!(payload["diagnostics"][0]["primary"]["column"], 9);
    assert_eq!(payload["analysis"]["name_resolution"], "complete");
    assert!(payload["project_revision"]["graph_digest"]
        .as_str()
        .is_some_and(|digest| digest.starts_with("sha256:")));
    assert!(payload["project_revision"]["source_revision"]
        .as_str()
        .is_some_and(|digest| digest.starts_with("sha256:")));
}

#[test]
fn human_diagnostics_support_forced_and_plain_color_modes() {
    let temp = TempDir::new().unwrap();
    fs::write(
        temp.path().join("main.m"),
        "value = definitely_missing(1);\n",
    )
    .unwrap();

    let styled = runmat_with_env(&temp, &["--color=always", "check", "main.m"], &[]);
    assert!(styled.status.success(), "{styled:?}");
    assert!(
        styled.stdout.windows(2).any(|bytes| bytes == b"\x1b["),
        "forced human output did not contain ANSI styling: {}",
        String::from_utf8_lossy(&styled.stdout)
    );

    let plain = runmat_with_env(
        &temp,
        &["check", "main.m", "--color=never"],
        &[("FORCE_COLOR", "3")],
    );
    assert!(plain.status.success(), "{plain:?}");
    assert!(!plain.stdout.windows(2).any(|bytes| bytes == b"\x1b["));
    assert_eq!(strip_ansi(&styled.stdout), plain.stdout);
}

#[test]
fn no_color_is_nonempty_and_wins_over_environment_force() {
    let temp = TempDir::new().unwrap();
    fs::write(
        temp.path().join("main.m"),
        "value = definitely_missing(1);\n",
    )
    .unwrap();

    let disabled = runmat_with_env(
        &temp,
        &["check", "main.m"],
        &[("NO_COLOR", "0"), ("FORCE_COLOR", "3")],
    );
    assert!(disabled.status.success(), "{disabled:?}");
    assert!(!disabled.stdout.windows(2).any(|bytes| bytes == b"\x1b["));

    let empty_is_unset = runmat_with_env(
        &temp,
        &["check", "main.m"],
        &[("NO_COLOR", ""), ("FORCE_COLOR", "1")],
    );
    assert!(empty_is_unset.status.success(), "{empty_is_unset:?}");
    assert!(empty_is_unset
        .stdout
        .windows(2)
        .any(|bytes| bytes == b"\x1b["));
}

#[test]
fn json_remains_plain_even_when_human_color_is_forced() {
    let temp = TempDir::new().unwrap();
    fs::write(
        temp.path().join("main.m"),
        "value = definitely_missing(1);\n",
    )
    .unwrap();

    let output = runmat_with_env(&temp, &["--color=always", "check", "main.m", "--json"], &[]);
    assert!(output.status.success(), "{output:?}");
    assert!(!output.stdout.windows(2).any(|bytes| bytes == b"\x1b["));
    assert!(!output.stderr.windows(2).any(|bytes| bytes == b"\x1b["));
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(payload["schema_version"], 1);
}

#[test]
fn fea_human_path_uses_the_shared_color_policy() {
    let temp = TempDir::new().unwrap();
    fs::write(temp.path().join("invalid.fea"), "{}\n").unwrap();

    let styled = runmat_with_env(&temp, &["--color=always", "check", "invalid.fea"], &[]);
    assert!(!styled.status.success(), "{styled:?}");
    assert!(
        styled.stdout.windows(2).any(|bytes| bytes == b"\x1b["),
        "FEA human output did not contain ANSI styling: {}",
        String::from_utf8_lossy(&styled.stdout)
    );
    assert!(String::from_utf8_lossy(&styled.stdout).contains("checked"));

    let plain = runmat_with_env(&temp, &["--color=never", "check", "invalid.fea"], &[]);
    assert!(!plain.status.success(), "{plain:?}");
    assert!(!plain.stdout.windows(2).any(|bytes| bytes == b"\x1b["));
    assert_eq!(strip_ansi(&styled.stdout), plain.stdout);
}

#[test]
fn loose_sibling_and_explicit_search_path_functions_resolve() {
    let temp = TempDir::new().unwrap();
    fs::write(temp.path().join("main.m"), "value = helper(1);\n").unwrap();
    fs::write(
        temp.path().join("helper.m"),
        "function y = helper(x)\ny = x;\nend\n",
    )
    .unwrap();
    let sibling = runmat(&temp, &["check", "main.m", "--json"]);
    assert!(sibling.status.success(), "{sibling:?}");
    let payload: Value = serde_json::from_slice(&sibling.stdout).unwrap();
    assert_eq!(payload["outcome"], "clean");
    assert_eq!(payload["resolution"][0]["state"], "resolved");
    assert_eq!(payload["resolution"][0]["name"], "helper");
    assert!(payload["resolution"][0]["definition"]["source_path"]
        .as_str()
        .expect("source path")
        .ends_with("helper.m"));

    fs::remove_file(temp.path().join("helper.m")).unwrap();
    fs::create_dir(temp.path().join("toolbox")).unwrap();
    fs::write(
        temp.path().join("toolbox/helper.m"),
        "function y = helper(x)\ny = x;\nend\n",
    )
    .unwrap();
    let without_path = runmat(&temp, &["check", "main.m", "--json"]);
    let payload: Value = serde_json::from_slice(&without_path.stdout).unwrap();
    assert_eq!(payload["outcome"], "warnings");

    let with_path = runmat(&temp, &["check", "main.m", "--path", "toolbox", "--json"]);
    assert!(with_path.status.success(), "{with_path:?}");
    let payload: Value = serde_json::from_slice(&with_path.stdout).unwrap();
    assert_eq!(payload["outcome"], "clean");
}

#[test]
fn runtime_path_mutation_reports_the_causal_site() {
    let temp = TempDir::new().unwrap();
    fs::write(
        temp.path().join("main.m"),
        "addpath('plugins');\nvalue = selected_later(1);\n",
    )
    .unwrap();

    let output = runmat(&temp, &["check", "main.m", "--json"]);
    assert!(output.status.success(), "{output:?}");
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    let diagnostic = payload["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|diagnostic| diagnostic["code"] == "RM-RES0002")
        .expect("runtime-dependent resolution diagnostic");
    assert_eq!(diagnostic["secondary"][0]["line"], 1);
    assert_eq!(diagnostic["primary"]["line"], 2);
    assert_eq!(payload["analysis"]["name_resolution"], "runtime_dependent");
}

#[test]
fn syntax_and_source_catalog_failures_return_structured_json() {
    let syntax = TempDir::new().unwrap();
    fs::write(syntax.path().join("main.m"), "value = ;\n").unwrap();
    let output = runmat(&syntax, &["check", "main.m", "--json"]);
    assert!(!output.status.success(), "{output:?}");
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(payload["outcome"], "failed");
    assert_eq!(payload["diagnostics"][0]["code"], "RunMat:ParseError");
    assert_eq!(payload["analysis"]["name_resolution"], "unavailable");

    let catalog = TempDir::new().unwrap();
    fs::write(catalog.path().join("main.m"), "value = 1;\n").unwrap();
    let output = runmat(
        &catalog,
        &["check", "main.m", "--path", "missing-source-root", "--json"],
    );
    assert!(!output.status.success(), "{output:?}");
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(payload["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|diagnostic| diagnostic["code"] == "RM-CAT0001"));
}

fn strip_ansi(bytes: &[u8]) -> Vec<u8> {
    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == 0x1b && bytes.get(index + 1) == Some(&b'[') {
            index += 2;
            while index < bytes.len() {
                let byte = bytes[index];
                index += 1;
                if byte.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            output.push(bytes[index]);
            index += 1;
        }
    }
    output
}

/// Folder `at/real` of a new folder holds a project with the study `src/main.fea`.
fn project_with_a_study() -> TempDir {
    let temp = TempDir::new().unwrap();
    let project = temp.path().join("at/real");
    fs::create_dir_all(project.join("src/geometry")).unwrap();
    fs::write(
        project.join("runmat.toml"),
        "[package]\nname = \"beam\"\nversion = \"0.1.0\"\n\n[sources]\nroots = [\"src\"]\n",
    )
    .unwrap();
    let examples = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/simulation/examples");
    for (from, to) in [
        ("cantilever-static.fea", "main.fea"),
        (
            "cantilever-static.materials.module",
            "cantilever-static.materials.module",
        ),
        ("geometry/cantilever.step", "geometry/cantilever.step"),
    ] {
        fs::copy(examples.join(from), project.join("src").join(to)).unwrap();
    }
    temp
}

fn check_study_from(temp: &TempDir, folder: &str, study: &str) -> (bool, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_runmat"));
    local_offline::configure(&mut command, temp.path());
    let output = command
        .current_dir(temp.path().join(folder))
        .args(["check", study])
        .env_remove("RUNMAT_CONFIG")
        .env("RUNMAT_PACKAGE_CACHE_DIR", temp.path().join("cache"))
        .output()
        .unwrap();
    let shown = [output.stdout, output.stderr].concat();
    (
        output.status.success(),
        String::from_utf8_lossy(&shown).into_owned(),
    )
}

fn assert_study_checks_from(temp: &TempDir, folder: &str, study: &str) {
    let (checks, shown) = check_study_from(temp, folder, study);
    assert!(checks, "{study} from {folder}: {shown}");
}

#[test]
fn a_relative_study_path_starts_at_the_current_folder() {
    let temp = project_with_a_study();
    for (folder, study) in [
        ("at/real", "src/main.fea"),
        ("at/real", "src/../src/main.fea"),
        ("at/real/src", "main.fea"),
        ("at/real/src", "../src/main.fea"),
        ("at", "real/src/main.fea"),
        (".", "at/real/src/main.fea"),
    ] {
        assert_study_checks_from(&temp, folder, study);
    }
    // A missing study is named as it was typed.
    let (checks, shown) = check_study_from(&temp, "at", "real/src/missing.fea");
    assert!(!checks, "{shown}");
    assert!(
        shown.contains("cannot read FEA source real/src/missing.fea"),
        "{shown}"
    );
}

#[cfg(unix)]
#[test]
fn a_study_checks_through_a_linked_folder() {
    let temp = project_with_a_study();
    std::os::unix::fs::symlink(temp.path().join("at/real"), temp.path().join("link")).unwrap();
    let absolute = |folder: &str| {
        let path = temp.path().join(folder).join("src/main.fea");
        path.to_str().unwrap().to_owned()
    };
    assert_study_checks_from(&temp, ".", &absolute("at/real"));
    assert_study_checks_from(&temp, ".", &absolute("link"));
    assert_study_checks_from(&temp, ".", "link/src/main.fea");
    assert_study_checks_from(&temp, "link", "src/main.fea");
}

/// The homepage "Physics simulation as code" figure: `runmat check cantilever.fea` on the
/// cantilever-static study with the traction authored in N and no `load_case` line.
// witness: FEA-PUBLIC-LANGUAGE-001/located_diagnostics @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: Checking a study with a force given as a traction prints error[fea.semantic.model],
//   the file:line:col arrow, the source line, a caret underline labeled with the expected unit (Pa)
//   and the checked summary, with no cascade error; leading-indent trimming and the JSON form are
//   not asserted here.
// witness: FEA-PUBLIC-LANGUAGE-001/default_load_case @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: The same file with the unit corrected and no load_case checks cleanly, so the load
//   joins the default case; multiple loads with an explicit case set are not compared.
#[test]
fn fea_check_prints_located_diagnostics_like_m_files() {
    let temp = TempDir::new().unwrap();
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    fs::create_dir_all(temp.path().join("geometry")).unwrap();
    fs::copy(
        repository.join("docs/simulation/examples/geometry/cantilever.step"),
        temp.path().join("geometry/cantilever.step"),
    )
    .unwrap();
    let source = fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/home_study_check/cantilever.fea"),
    )
    .unwrap()
    .replace("\r\n", "\n")
    .replace('\n', "\r\n");
    fs::write(temp.path().join("cantilever.fea"), &source).unwrap();
    fs::copy(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/home_study_check/materials.module"),
        temp.path().join("materials.module"),
    )
    .unwrap();

    let output = runmat_with_env(
        &temp,
        &["check", "cantilever.fea"],
        &[
            ("NO_COLOR", "1"),
            (
                "RUNMAT_PACKAGE_CACHE_DIR",
                &temp.path().join("cache").to_string_lossy(),
            ),
        ],
    );
    assert!(!output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&strip_ansi(&output.stdout)),
        concat!(
            "error[fea.semantic.model]: traction needs a unit of force per area such as Pa; N measures force\n",
            " --> cantilever.fea:22:48\n",
            "   |\n",
            "22 | traction on geometry.beam.region.tip = [0, 0, -100000] N\n",
            "   |                                        ^^^^^^^^^^^^^^^^^ expected Pa\n",
            "checked cantilever.fea: 1 error(s), 0 warning(s)\n",
        ),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );

    // With the unit corrected, the same file checks cleanly: the load joins the default case.
    fs::write(
        temp.path().join("cantilever.fea"),
        source.replace("-100000] N", "-100000] Pa"),
    )
    .unwrap();
    let output = runmat_with_env(
        &temp,
        &["check", "cantilever.fea"],
        &[
            ("NO_COLOR", "1"),
            (
                "RUNMAT_PACKAGE_CACHE_DIR",
                &temp.path().join("cache").to_string_lossy(),
            ),
        ],
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&strip_ansi(&output.stdout)),
        "checked cantilever.fea: 0 error(s), 0 warning(s)\n"
    );
}

// witness: FEA-SHARED-EXECUTION-001/logical_study_identity @
//   shared_infrastructure/canonical_mixed_topology/native_process; coverage: partial;
//   boundary: Two executions of one random-response study from a script keep one definition run
//   id, publish distinct attempts, and the definition id resolves to the latest attempt. Remote
//   placement and retry attempts inside one execution are not exercised.
#[test]
fn a_script_running_the_same_study_twice_publishes_two_attempts() {
    let temp = TempDir::new().unwrap();
    let repository = repository_fixture(&temp);
    let study = repository.join("docs/simulation/examples/modal-random-response.fea");
    let script_path = temp.path().join("twice.m");
    fs::write(
        &script_path,
        format!(
            "first = fea.stepResult(fea.run(\"{0}\"), \"random_response\");\nsecond = fea.stepResult(fea.run(\"{0}\"), \"random_response\");\ndisp(first.run_id);\ndisp(second.run_id);\n",
            study.display()
        ),
    )
    .unwrap();
    let output = runmat_from_repository(
        &temp,
        &["run", script_path.to_str().expect("UTF-8 script path")],
    );
    assert!(
        output.status.success(),
        "running a study twice failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let ids = stdout
        .split_whitespace()
        .filter(|token| token.starts_with("run_remote_"))
        .collect::<Vec<_>>();
    let [first, second] = ids.as_slice() else {
        panic!("expected two attempt run ids, got {stdout}");
    };
    assert_ne!(first, second, "the second run reused the first attempt");
    let (definition, _) = second.rsplit_once('_').expect("attempt run id");
    assert_eq!(
        first.rsplit_once('_').map(|(definition, _)| definition),
        Some(definition)
    );
    let query = temp.path().join("latest.m");
    fs::write(
        &query,
        format!("r = fea.results(\"{definition}\");\ndisp(r.run_id);\n"),
    )
    .unwrap();
    let output = runmat_from_repository(&temp, &["run", query.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "latest-attempt query failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains(second),
        "latest attempt of {definition} is not {second}:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Runs a documentation example with `extra` study members (outputs and assessments) appended,
/// asserts a completed, numerically acceptable public run, and returns the run payload.
fn run_example_witness(temp: &TempDir, name: &str, extra: &str) -> Value {
    let examples = repository_fixture(temp).join("docs/simulation/examples");
    let path = if extra.is_empty() {
        format!("docs/simulation/examples/{name}.fea")
    } else {
        let source = fs::read_to_string(examples.join(format!("{name}.fea"))).unwrap();
        let body = source
            .trim_end()
            .strip_suffix('}')
            .expect("study block closes the file");
        fs::write(
            examples.join(format!("{name}.witness.fea")),
            format!("{body}{extra}}}\n"),
        )
        .unwrap();
        format!("docs/simulation/examples/{name}.witness.fea")
    };
    let output = runmat_from_repository(temp, &["run", &path, "--json"]);
    assert!(
        output.status.success(),
        "{path} failed run:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    let manifest_path = payload["result_manifest_artifact_path"]
        .as_str()
        .unwrap_or_else(|| panic!("{path}: no manifest path in {payload}"));
    let manifest: Value = serde_json::from_slice(&fs::read(manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["public_run"]["run_status"], "completed", "{path}");
    assert_eq!(
        manifest["public_run"]["numerically_acceptable"], true,
        "{path}"
    );
    payload
}

/// A mode-located study output on the public cantilever modal example checks clean and runs,
/// and the run prints one natural frequency per extracted mode (ledger `output.mode-location`).
/// An assessment on the per-mode output holds every mode to its bounds and reports the
/// governing mode.
#[test]
fn mode_located_output_checks_and_runs_with_one_frequency_per_mode() {
    let temp = TempDir::new().unwrap();
    let extra = concat!(
        "    output frequencies = analysis.modes.field.mode.modal_frequency\n",
        "    output backward_errors = analysis.modes.field.mode.backward_error\n",
        "    output eigenvalues = analysis.modes.field.mode.eigenvalue\n",
        "    output participation = analysis.modes.field.mode.modal_participation\n",
        "    output residuals = analysis.modes.field.mode.residual\n",
        "    assessment lowest_eigenvalue { value = output.eigenvalues; minimum = 1 rad^2/s^2; evidence = authored_samples }\n",
        "    assessment largest_residual { value = output.residuals; maximum = 1e-6; evidence = authored_samples }\n",
        "    assessment lowest_mode { value = output.frequencies; minimum = 1 Hz; evidence = authored_samples }\n",
        "    assessment mode_ceiling { value = output.frequencies; maximum = 1 Hz; evidence = authored_samples }\n",
    );
    let payload = run_example_witness(&temp, "cantilever-modal", extra);
    assert_fea_checks(
        &temp,
        "docs/simulation/examples/cantilever-modal.witness.fea",
    );
    let modes = payload["modes"].as_array().expect("run prints its modes");
    assert_eq!(modes.len(), 1, "{payload:#}");
    assert_eq!(modes[0]["step"], "modes");
    let frequencies = modes[0]["frequencies_hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(frequencies.len(), 2, "{frequencies:?}");
    assert!(
        frequencies[0] > 0.0 && frequencies[0] <= frequencies[1],
        "{frequencies:?}"
    );
    // Every mode clears the minimum, so the lowest mode governs and passes.
    assert_eq!(passed_assessment(&payload, "lowest_mode"), frequencies[0]);
    // The eigenvalue is the squared angular frequency of its mode, in rad^2/s^2.
    let omega = std::f64::consts::TAU * frequencies[0];
    let eigenvalue = passed_assessment(&payload, "lowest_eigenvalue");
    assert!(
        (eigenvalue / omega.powi(2) - 1.0).abs() < 1e-12,
        "{eigenvalue} against {}",
        omega.powi(2)
    );
    assert!(passed_assessment(&payload, "largest_residual") >= 0.0);
    // Every mode exceeds the maximum: the assessment fails and the highest mode governs.
    let ceiling = payload["assessments"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["result"]["assessment_id"] == "mode_ceiling")
        .unwrap_or_else(|| panic!("no mode_ceiling in {}", payload["assessments"]));
    assert!(
        ceiling["result"]["status"]
            .as_str()
            .unwrap_or_default()
            .eq_ignore_ascii_case("failed"),
        "{ceiling}"
    );
    assert_eq!(ceiling["evidence"]["value"].as_f64(), Some(frequencies[1]));
}

/// A value sampled at one point is assessed like a peak: the bending stress on the top face of
/// the public cantilever, 100 mm from the support, against M c / I, and a verdict either way.
#[test]
fn a_point_sample_is_assessed_on_the_cantilever() {
    let temp = TempDir::new().unwrap();
    let extra = concat!(
        "    output top_stress = interpolate(analysis.static.field.node.von_mises_stress, at = [100 mm, 50 mm, 100 mm])\n",
        "    assessment stress_allowable { value = output.top_stress; maximum = 167 MPa; evidence = authored_samples }\n",
        "    assessment stress_ceiling { value = output.top_stress; maximum = 1 MPa; evidence = authored_samples }\n",
    );
    let payload = run_example_witness(&temp, "cantilever-static", extra);
    assert_fea_checks(
        &temp,
        "docs/simulation/examples/cantilever-static.witness.fea",
    );
    let stress = passed_assessment(&payload, "stress_allowable");
    // 1 kN at 0.9 m on a 100 mm square section: 6 M / (b h^2) = 5.4 MPa.
    assert!((stress / 5.4e6 - 1.0).abs() < 0.05, "{stress} Pa");
    let ceiling = payload["assessments"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["result"]["assessment_id"] == "stress_ceiling")
        .unwrap();
    let status = ceiling["result"]["status"].as_str().unwrap_or_default();
    assert!(status.eq_ignore_ascii_case("failed"), "{ceiling}");
}

/// Writes a study of a copper block on a steel block, joined with shared mesh nodes and pulled
/// apart, and returns its path. `step` is the procedure of its analysis `solve`.
fn write_pulled_blocks(examples: &std::path::Path, step: &str, outputs: &str) -> &'static str {
    let source = fs::read_to_string(examples.join("two-material-conduction.fea")).unwrap();
    let geometry_and_mesh = &source
        [source.find("geometry stack").unwrap()..source.find("model stacked_conduction").unwrap()];
    fs::write(
        examples.join("pulled.materials.module"),
        concat!(
            "material copper = { mass_density = 8960 kg/m^3\n",
            "    elastic = { youngs_modulus = 110 GPa, poisson_ratio = 0.34 } }\n",
            "material steel = { mass_density = 7850 kg/m^3\n",
            "    elastic = { youngs_modulus = 200 GPa, poisson_ratio = 0.3 } }\n",
        ),
    )
    .unwrap();
    let study = format!(
        r#"import {{ copper, steel }} from "./pulled.materials.module"
{geometry_and_mesh}
model pulled {{
    assign material.copper to geometry.stack.region.copper
    assign material.steel to geometry.stack.region.steel
    constraint held {{ structural.fixed {{ target = geometry.stack.region.cold_face }} }}
    load pull {{ traction on geometry.stack.region.hot_face = [0, 0, 100] MPa }}
    load_case service {{ include load.pull }}
}}
study pulled {{
    geometry = geometry.stack
    mesh = mesh.stack
    model = model.pulled
    analysis solve {{ {step} }}
{outputs}}}
"#
    );
    fs::write(examples.join("pulled.fea"), study).unwrap();
    "docs/simulation/examples/pulled.fea"
}

/// Copper on steel, joined with shared mesh nodes and pulled apart: at a point of the joint each
/// part has its own stress. Without a limit the run gives a value; with one it stops, names both
/// parts and leaves no verdict. Doing what the message says gives a verdict on either side.
#[test]
fn a_limit_on_a_point_between_two_parts_stops_and_names_them() {
    let temp = TempDir::new().unwrap();
    let examples = repository_fixture(&temp).join("docs/simulation/examples");
    let run = |field: &str, height: &str, limit: &str| {
        let outputs = format!(
            "    output joint_stress = interpolate(analysis.solve.{field}.von_mises_stress, at = [10 mm, 10 mm, {height}])\n    {limit}\n"
        );
        let path = write_pulled_blocks(&examples, "structural static {}", &outputs);
        runmat_from_repository(&temp, &["run", path, "--json"])
    };
    let without = run("field.element", "10 mm", "");
    let stderr = String::from_utf8_lossy(&without.stderr).into_owned();
    assert!(without.status.success(), "{stderr}");
    let limit = "assessment joint { value = output.joint_stress; maximum = 900 MPa; evidence = authored_samples }";
    for field in ["field.element", "field.node"] {
        let stopped = run(field, "10 mm", limit);
        let stderr = String::from_utf8_lossy(&stopped.stderr).into_owned();
        assert!(!stopped.status.success(), "{stderr}");
        for part in ["`joint` judges `joint_stress`", "`copper`", "`steel`"] {
            assert!(stderr.contains(part), "{part} in {stderr}");
        }
        assert!(
            stderr.contains("point just inside the part to judge"),
            "{stderr}"
        );
        // A field the message names replaces the one the study read.
        let advised = quoted(&stderr)
            .map(|(_, code)| code)
            .find(|code| code.starts_with("field."))
            .unwrap_or(field);
        assert_eq!(advised, "field.element", "{stderr}");
        let [below, above] = ["9.99 mm", "10.01 mm"].map(|height| {
            let judged = run(advised, height, limit);
            let stderr = String::from_utf8_lossy(&judged.stderr).into_owned();
            assert!(judged.status.success(), "{stderr}");
            assert_fea_checks(&temp, "docs/simulation/examples/pulled.fea");
            passed_assessment(&serde_json::from_slice(&judged.stdout).unwrap(), "joint")
        });
        assert_ne!(below, above, "each part has its own stress");
    }
}

/// A limit on the largest sample over time at a point of the joint gets its verdict. Temperature
/// and the heat flux through the joint are the same in both parts there.
#[test]
fn a_limit_on_samples_over_time_at_a_joint_gives_a_verdict() {
    let temp = TempDir::new().unwrap();
    let example = "two-material-conduction";
    let path = repository_fixture(&temp).join(format!("docs/simulation/examples/{example}.fea"));
    let source = fs::read_to_string(&path).unwrap();
    let transient = source.replace(
        "thermal steady {}",
        "thermal transient { start_time = 0 s; end_time = 100 s; time_step = 10 s }",
    );
    assert_ne!(source, transient);
    fs::write(&path, transient).unwrap();
    let cases = [
        (
            "joint_temperature",
            "analysis.heat.field.node.temperature",
            "400 K",
            344.943_820_2,
        ),
        (
            "joint_flux",
            "component(analysis.heat.field.element.heat_flux, component = z)",
            "1000000 W/m^2",
            -202_247.191_3,
        ),
    ];
    let extra = cases
        .iter()
        .map(|(name, field, limit, _)| {
            format!(
                "    output {name} = max(sample(interpolate({field}, at = [10 mm, 10 mm, 10 mm]), over = time, at = [50 s, 100 s]), over = time)\n    assessment {name}_limit {{ value = output.{name}; maximum = {limit}; evidence = authored_samples }}\n"
            )
        })
        .collect::<String>();
    let payload = run_example_witness(&temp, example, &extra);
    for (name, _, _, expected) in cases {
        let value = passed_assessment(&payload, &format!("{name}_limit"));
        assert!(
            (value / expected - 1.0).abs() < 1e-6,
            "{name}: {value} against {expected}"
        );
    }
}

/// A structural step over several frequencies can't be judged at a point, and the refusal says that
/// one frequency can: the same study with one frequency gets its verdict.
#[test]
fn a_limit_on_a_point_over_frequencies_needs_one_frequency() {
    let temp = TempDir::new().unwrap();
    let example = "cantilever-static";
    let path = repository_fixture(&temp).join(format!("docs/simulation/examples/{example}.fea"));
    let source = fs::read_to_string(&path).unwrap();
    let (body, _) = source.split_once("    output ").unwrap();
    let limit = "    output tip = interpolate(magnitude(analysis.static.field.node.displacement), at = [1 m, 0.05 m, 0.05 m])\n    assessment tip_limit { value = output.tip; maximum = 1 m; evidence = authored_samples }\n";
    let with = |frequencies: &str| {
        let step = format!("structural harmonic {{ frequencies = [{frequencies}] Hz }}");
        let harmonic = body.replace("structural static {}", &step);
        assert_ne!(harmonic, body);
        harmonic
    };
    let several = check_variant(
        &temp,
        "several.fea",
        &format!("{}{limit}}}\n", with("10, 20")),
    );
    assert_eq!(several["status"], "invalid", "{several}");
    let diagnostics = several["diagnostics"].to_string();
    assert!(
        diagnostics.contains(
            "a limit can't name one of them yet; a step with one frequency can be judged"
        ),
        "{diagnostics}"
    );
    fs::write(&path, format!("{}}}\n", with("10"))).unwrap();
    let payload = run_example_witness(&temp, example, limit);
    assert!(passed_assessment(&payload, "tip_limit") > 0.0);
}

/// The largest stress over time at a point of the joint is judged as well. The value is that of
/// one element beside the point.
#[test]
fn a_limit_on_stress_over_time_at_a_joint_gives_a_verdict() {
    let temp = TempDir::new().unwrap();
    let examples = repository_fixture(&temp).join("docs/simulation/examples");
    let stress = "analysis.solve.field.element.stress";
    let cases = [
        ("von_mises", format!("von_mises({stress})"), 255_467_422.687),
        (
            "principal",
            format!("principal({stress}, which = maximum)"),
            232_150_090.041,
        ),
    ];
    let outputs = cases
        .iter()
        .map(|(name, field, _)| {
            format!(
                "    output {name} = max(sample(interpolate({field}, at = [10 mm, 10 mm, 10 mm]), over = time, at = [0.01 ms, 0.02 ms]), over = time)\n    assessment {name}_limit {{ value = output.{name}; maximum = 900 GPa; evidence = authored_samples }}\n"
            )
        })
        .collect::<String>();
    let step =
        "structural transient { start_time = 0 s; end_time = 0.02 ms; time_step = 0.002 ms }";
    let path = write_pulled_blocks(&examples, step, &outputs);
    let output = runmat_from_repository(&temp, &["run", path, "--json"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let payload = serde_json::from_slice(&output.stdout).unwrap();
    for (name, _, expected) in cases {
        let value = passed_assessment(&payload, &format!("{name}_limit"));
        assert!(
            (value / expected - 1.0).abs() < 1e-6,
            "{name}: {value} against {expected}"
        );
    }
}

/// The backquoted pieces of a message, each with the text before it.
fn quoted(message: &str) -> impl Iterator<Item = (&str, &str)> {
    let mut pieces = message.split('`');
    std::iter::from_fn(move || Some((pieces.next()?, pieces.next()?)))
}

/// Where a step gives several values at a point, `check` refuses a limit on it and says what to
/// write. This test copies those lines out of the message, fills in the sample places, moves the
/// limit to the outputs the message names, and gets a verdict from the run.
#[test]
fn the_advice_for_a_limit_on_a_point_gives_a_verdict() {
    let tip = "interpolate(magnitude(analysis.response.field.node.displacement), at = [1 m, 0.5 m, 0.5 m])";
    let mode = "interpolate(magnitude(analysis.modes.field.node.displacement), at = [1 m, 0.05 m, 0.05 m])";
    let pressure = "interpolate(magnitude(analysis.harmonic.field.node.acoustic_pressure), at = [0.4 m, 0.4 m, 0.4 m])";
    let peak = "function = verify_peak; parameters = [1 m]";
    let floor = "function = verify_floor; parameters = [0 m]";
    for (example, value, samples, rule, on_smallest, on_largest) in [
        (
            "structural-transient",
            tip,
            "0.01 s, 0.05 s, 0.1 s",
            peak,
            Some(floor),
            Some(peak),
        ),
        (
            "cantilever-modal",
            mode,
            "1, 2",
            "minimum = 0 m; maximum = 1 m",
            Some("minimum = 0 m"),
            Some("maximum = 1 m"),
        ),
        (
            "acoustic-cavity-harmonic",
            pressure,
            "100 Hz, 200 Hz",
            "maximum = 1 MPa",
            None,
            Some("maximum = 1 MPa"),
        ),
    ] {
        let temp = TempDir::new().unwrap();
        let examples = repository_fixture(&temp).join("docs/simulation/examples");
        let mut source = fs::read_to_string(examples.join(format!("{example}.fea"))).unwrap();
        // An imported function needs an enclosing project.
        fs::write(
            examples.join("../../../runmat.toml"),
            "[package]\nname = \"point-limits\"\n\n[sources]\nroots = [\"docs/simulation/examples\"]\n",
        )
        .unwrap();
        for (name, comparison) in [("verify_peak", "<="), ("verify_floor", ">=")] {
            let function = include_str!("fixtures/verify_peak.m")
                .replace("verify_peak", name)
                .replace("<=", comparison);
            fs::write(examples.join(format!("{name}.m")), function).unwrap();
        }
        if rule.starts_with("function") {
            source = format!("import {{ verify_peak }} from \"./verify_peak.m\"\nimport {{ verify_floor }} from \"./verify_floor.m\"\n{source}");
        }
        fs::write(examples.join(format!("{example}.fea")), &source).unwrap();
        let body = source.trim_end().strip_suffix('}').unwrap();
        let plain = format!("    output tip = {value}\n");
        let refused = format!(
            "{body}{plain}    assessment tip_limit {{ value = output.tip; {rule}; evidence = authored_samples }}\n}}\n"
        );
        let report = check_variant(&temp, "refused.fea", &refused);
        assert_eq!(report["status"], "invalid", "{report}");
        let message = report["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|diagnostic| diagnostic["message"].as_str())
            .find(|message| message.contains("Sample it"))
            .unwrap_or_else(|| panic!("no advice in {report}"));

        let mut extra = plain;
        let mut limited = Vec::new();
        for (before, line) in quoted(message).filter(|(_, code)| code.starts_with("output ")) {
            let line = line.replace("[...]", &format!("[{samples}]"));
            assert!(!line.contains("..."), "{line}");
            extra += &format!("    {line}\n");
            let rule = if before.contains("smallest") {
                on_smallest
            } else if before.contains("largest") {
                on_largest
            } else {
                continue;
            };
            let name = line.split_whitespace().nth(1).unwrap();
            let rule = rule.unwrap_or_else(|| panic!("no limit for {name}: {message}"));
            extra += &format!(
                "    assessment {name}_limit {{ value = output.{name}; {rule}; evidence = authored_samples }}\n"
            );
            limited.push(format!("{name}_limit"));
        }
        let asked = [on_smallest, on_largest].iter().flatten().count();
        assert_eq!(limited.len(), asked, "every limit has a place: {message}");
        let payload = run_example_witness(&temp, example, &extra);
        assert_fea_checks(
            &temp,
            &format!("docs/simulation/examples/{example}.witness.fea"),
        );
        for limit in &limited {
            let value = passed_assessment(&payload, limit);
            eprintln!("{example} {limit} = {value}");
        }
    }
}

/// The measured value of a passed assessment.
fn passed_assessment(payload: &Value, id: &str) -> f64 {
    let assessment = payload["assessments"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["result"]["assessment_id"] == id)
        .unwrap_or_else(|| panic!("no assessment {id} in {}", payload["assessments"]));
    let status = assessment["result"]["status"].as_str().unwrap_or_default();
    assert!(status.eq_ignore_ascii_case("passed"), "{id}: {assessment}");
    assessment["evidence"]["value"].as_f64().unwrap()
}

// witness: FEA-FLUID-OUTPUTS-001/pressure_drop_and_flow_rate @
//   incompressible_laminar_steady/tet4/public_study;
//   coverage: partial; check: plane-poiseuille; boundary: pressure_drop on the public plane Poiseuille example
//   (L/h = 30, Re = 1) lies within 5% of the fully developed 12 mu U L / h^2 = 36 Pa; the
//   uniform inlet's entrance loss (about 0.9 h of equivalent length, +3%) is inside the band.
#[test]
fn plane_poiseuille_example_publishes_the_analytic_pressure_drop() {
    let temp = TempDir::new().unwrap();
    let payload = run_example_witness(
        &temp,
        "fluid-plane-poiseuille",
        "    assessment poiseuille_drop { value = output.pressure_drop; minimum = 34.2 Pa; maximum = 37.8 Pa; evidence = authored_samples }\n",
    );
    let drop = passed_assessment(&payload, "poiseuille_drop");
    // A flow study without heat has no heat balance to report.
    assert!(payload.get("conjugate_energy_balance").is_none());
    eprintln!("plane Poiseuille pressure_drop = {drop} Pa (developed 36 Pa)");
}

// witness: FEA-ACOUSTIC-OUTPUTS-001/transmission_and_insertion_loss @
//   acoustic_harmonic/tet10/public_study; coverage: partial; check: two-fluid-interface; boundary: transmission_loss on the
//   public two-fluid interface example (m = 4) lies within 0.1 dB of 1.938 dB at 500, 1000 and
//   2000 Hz; no muffler or one-third-octave sweep.
#[test]
fn two_fluid_interface_example_publishes_the_plane_wave_transmission_loss() {
    let temp = TempDir::new().unwrap();
    let mut extra = String::new();
    for f in [500, 1000, 2000] {
        extra.push_str(&format!(
            "    output tl_at_{f} = max(sample(output.tl, over = frequency, at = [{f} Hz]), over = frequency)\n    assessment tl_{f} {{ value = output.tl_at_{f}; minimum = 1.84; maximum = 2.04; evidence = authored_samples }}\n"
        ));
    }
    let payload = run_example_witness(&temp, "acoustic-interface-transmission-loss", &extra);
    for f in [500, 1000, 2000] {
        let tl = passed_assessment(&payload, &format!("tl_{f}"));
        eprintln!("transmission loss at {f} Hz = {tl} dB (analytic 1.938 dB)");
    }
}

// witness: FEA-COUPLING-CHT-001/interface @
//   conjugate_heat_transfer/canonical_mixed_topology/public_study; coverage: partial;
//   boundary: The CHT plate-channel example runs two-way from `runmat run` to a completed,
//   numerically acceptable run; interface closure is the runtime gate, not asserted here.
// witness: FEA-FLUID-HEAT-001/two_way_cht @ conjugate_heat_transfer/tet4/public_study;
//   coverage: partial; boundary: One public two-way CHT example on a linear mesh converges.
// witness: FEA-PUBLIC-STUDIES-001/chained_and_coupled_studies_run @
//   conjugate_heat_transfer/canonical_tetrahedra/public_study; coverage: partial;
//   boundary: Local public CHT run only; remote execution is a separate case.
#[test]
fn cht_plate_channel_example_runs_as_a_coupled_study() {
    let temp = TempDir::new().unwrap();
    let payload = run_example_witness(
        &temp,
        "cht-plate-channel",
        "    assessment plate_warms { value = output.peak_temperature; minimum = 293 K; maximum = 1000 K; evidence = authored_samples }\n",
    );
    passed_assessment(&payload, "plate_warms");
}

/// `cht-plate-channel` on a coarse mesh with a more viscous coolant, after `changes`.
fn plate_channel(temp: &TempDir, changes: &[(&str, &str)]) -> &'static str {
    let examples = repository_fixture(temp).join("docs/simulation/examples");
    let replace = |text: String, from: &str, to: &str| {
        assert_eq!(text.matches(from).count(), 1, "{from}");
        text.replace(from, to)
    };
    let mut source = fs::read_to_string(examples.join("cht-plate-channel.fea")).unwrap();
    source = replace(source, "target_size = 0.00125 m", "target_size = 0.005 m");
    for (from, to) in changes {
        source = replace(source, from, to);
    }
    let materials = examples.join("cht-plate-channel.materials.module");
    let text = fs::read_to_string(&materials).unwrap();
    let text = replace(
        text,
        "dynamic_viscosity = 0.01 Pa*s",
        "dynamic_viscosity = 1 Pa*s",
    );
    fs::write(materials, text).unwrap();
    fs::write(examples.join("plate-channel.fea"), source).unwrap();
    "docs/simulation/examples/plate-channel.fea"
}

const INLET: &str = "region.inlet; value = 293.15 K";
const HEATING: &str =
    "thermal.heat_flux { target = geometry.cell.region.heater; value = 1000 W/m^2 }";
const STEADY: &str = "conjugate_heat_transfer steady {}";
const INTERFACE: &str = "    interface wetted {";
const RADIATION: &str = "thermal.radiation { target = geometry.cell.region.heater; ambient_temperature = 293.15 K; emissivity = 0.9 }";

fn energy_balance(temp: &TempDir, study: &str) -> (Value, Value) {
    let output = runmat_from_repository(temp, &["run", study, "--json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: Value = serde_json::from_slice(&output.stdout).unwrap();
    let balance = payload["conjugate_energy_balance"].clone();
    assert!(balance.is_object(), "{payload}");
    (payload, balance)
}

fn watts(balance: &Value, name: &str) -> f64 {
    balance[name]
        .as_f64()
        .unwrap_or_else(|| panic!("{name}: {balance}"))
}

fn assert_near(actual: f64, expected: f64, relative: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "{what}: {actual} W, expected {expected} W"
    );
}

/// 1000 W/m² on the plate's outer face, 300 mm by 5 mm, all leave with the coolant.
const HEATER_W: f64 = 1000.0 * 0.3 * 0.005;

#[test]
fn a_heated_coolant_takes_heat_in_the_conjugate_balance() {
    let temp = TempDir::new().unwrap();
    let (payload, balance) = energy_balance(&temp, plate_channel(&temp, &[]));
    assert_eq!(payload["procedure"], "conjugate_heat_steady");
    assert_near(
        watts(&balance, "applied_power_w"),
        HEATER_W,
        1e-9,
        "applied",
    );
    let into_fluid = -watts(&balance, "fluid_heat_w");
    assert!(into_fluid > 0.0, "{balance}");
    assert_near(
        into_fluid + watts(&balance, "prescribed_boundary_power_w"),
        HEATER_W,
        1e-5,
        "carried away",
    );
    assert_eq!(watts(&balance, "convection_loss_w"), 0.0);
    assert_eq!(watts(&balance, "storage_rate_w"), 0.0);
    assert!(balance.get("radiation_loss_w").is_none(), "{balance}");
}

#[test]
fn convection_and_radiation_are_separate_losses_in_the_conjugate_balance() {
    let temp = TempDir::new().unwrap();
    let study = plate_channel(
        &temp,
        &[
            (INLET, "region.inlet; value = 600 K"),
            (HEATING, "thermal.convection { target = geometry.cell.region.heater; ambient_temperature = 293.15 K; coefficient = 20 W/m^2/K }"),
            (INTERFACE, &format!("    load surroundings {{ {RADIATION} }}\n{INTERFACE}")),
            ("    output velocity =", "    output outer_mean = mean(output.temperature, over = geometry.cell.region.heater)\n    assessment cooled { value = output.outer_mean; maximum = 600 K; evidence = authored_samples }\n    output velocity ="),
        ],
    );
    let (payload, balance) = energy_balance(&temp, study);
    let mean = passed_assessment(&payload, "cooled");
    let area = 0.3 * 0.005;
    let convection = 20.0 * area * (mean - 293.15);
    assert_near(
        watts(&balance, "convection_loss_w"),
        convection,
        1e-6,
        "convection",
    );
    // The face is nearly at one temperature, so its mean gives the radiated heat within 0.1 %.
    let radiation = 0.9 * 5.670_374_419e-8 * area * (mean.powi(4) - 293.15f64.powi(4));
    assert_near(
        watts(&balance, "radiation_loss_w"),
        radiation,
        1e-3,
        "radiation",
    );
    assert_near(
        watts(&balance, "fluid_heat_w") - watts(&balance, "prescribed_boundary_power_w"),
        watts(&balance, "convection_loss_w") + watts(&balance, "radiation_loss_w"),
        1e-5,
        "supplied",
    );
}

/// In the first 10 ms the heat has not reached the coolant's outlet: the plate stores it.
#[test]
fn a_transient_conjugate_balance_counts_the_heat_it_stores() {
    let temp = TempDir::new().unwrap();
    let study = plate_channel(
        &temp,
        &[
            (STEADY, "conjugate_heat_transfer transient { start_time = 0 s; end_time = 0.01 s; time_step = 0.01 s }"),
            (INTERFACE, &format!("    initial start {{ thermal.temperature {{ target = whole_model; uniform = 293.15 K }} }}\n{INTERFACE}")),
        ],
    );
    let (payload, balance) = energy_balance(&temp, study);
    assert_eq!(payload["procedure"], "conjugate_heat_transient");
    assert_near(watts(&balance, "storage_rate_w"), HEATER_W, 0.02, "stored");
    assert_eq!(balance["last_time_step_end_s"], 0.01);
}

/// The plate starts at 600 K and radiates for 20 s; the line is that of the last 5 s step.
#[test]
fn a_transient_conjugate_run_prints_its_heat_balance() {
    let temp = TempDir::new().unwrap();
    let study = plate_channel(
        &temp,
        &[
            (INLET, "region.inlet; value = 600 K"),
            (HEATING, RADIATION),
            (STEADY, "conjugate_heat_transfer transient { start_time = 0 s; end_time = 20 s; time_step = 5 s }"),
            (INTERFACE, &format!("    initial start {{ thermal.temperature {{ target = whole_model; uniform = 600 K }} }}\n{INTERFACE}")),
        ],
    );
    let output = runmat_from_repository(&temp, &["run", study]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{stdout}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let line = stdout
        .lines()
        .find(|line| line.contains("energy balance of the last time step:"))
        .unwrap_or_else(|| panic!("no energy balance of the last time step in {stdout}"));
    for (name, expected) in [
        ("heat from the fluid", 3.177063),
        ("radiation loss", 9.213437),
        ("storage", -5.736519),
        ("prescribed-temperature reaction", -0.299855),
    ] {
        let printed = line
            .split_once(&format!("{name} "))
            .and_then(|(_, rest)| rest.split_whitespace().next())
            .and_then(|number| number.parse::<f64>().ok())
            .unwrap_or_else(|| panic!("{name}: {line}"));
        assert_near(printed, expected, 1e-4, name);
    }
    assert!(line.contains(" applied 0.000000 W"), "{line}");
}

/// A bar at 300 K whose loaded end is held at 350 K warms up: the balance is that of the step
/// from 20 s to 30 s, and the heat that enters is stored or leaves through the cold end.
#[test]
fn a_transient_thermal_run_names_the_last_time_step_in_its_heat_balance() {
    let temp = TempDir::new().unwrap();
    let examples = repository_fixture(&temp).join("docs/simulation/examples");
    let steady = "docs/simulation/examples/steady-conduction.fea";
    let source = fs::read_to_string(examples.join("steady-conduction.fea")).unwrap();
    let analysis = "analysis heat { thermal steady {} }";
    let held = "    constraint cold_end {";
    assert_eq!(source.matches(analysis).count(), 1);
    assert_eq!(source.matches(held).count(), 1);
    fs::write(
        examples.join("warming-bar.fea"),
        source
            .replace(held, &format!("    initial start {{ thermal.temperature {{ target = whole_model; uniform = 300 K }} }}\n{held}"))
            .replace(analysis, "analysis heat { thermal transient { start_time = 0 s; end_time = 30 s; time_step = 10 s } }"),
    )
    .unwrap();
    let transient = "docs/simulation/examples/warming-bar.fea";
    let run = |arguments: &[&str]| {
        let output = runmat_from_repository(&temp, arguments);
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        assert!(
            output.status.success(),
            "{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
        stdout
    };
    let printed = run(&["run", transient]);
    for label in [
        "energy balance of the last time step: applied",
        "heat through prescribed temperatures in the last time step:",
    ] {
        assert!(printed.contains(label), "{label}: {printed}");
    }
    let payload: Value = serde_json::from_str(&run(&["run", transient, "--json"])).unwrap();
    let balance = &payload["thermal_energy_balance"];
    assert_eq!(balance["last_time_step_end_s"], 30.0, "{balance}");
    assert!(watts(balance, "storage_rate_w") > 0.0, "{balance}");
    assert_near(
        watts(balance, "prescribed_heat_entering_w") - watts(balance, "prescribed_heat_leaving_w"),
        watts(balance, "storage_rate_w"),
        1e-6,
        "stored",
    );
    let printed = run(&["run", steady]);
    assert!(printed.contains("energy balance: applied"), "{printed}");
    assert!(!printed.contains("last time step"), "{printed}");
}

// witness: FEA-COUPLING-FSI-001/interface @
//   fluid_structure_interaction/canonical_mixed_topology/public_study; coverage: partial;
//   boundary: The compliant-tube example runs steady two-way FSI from `runmat run` to a
//   completed, numerically acceptable run.
// witness: FEA-COUPLING-FSI-002/compliant_channel @ fluid_structure_interaction/tet4/public_study;
//   coverage: partial; boundary: Steady compliant tube only; no transient ALE run.
// witness: FEA-PUBLIC-STUDIES-001/chained_and_coupled_studies_run @
//   fluid_structure_interaction/canonical_tetrahedra/public_study; coverage: partial;
//   boundary: Local public FSI run only; remote execution is a separate case.
#[test]
fn fsi_compliant_tube_example_runs_as_a_coupled_study() {
    let temp = TempDir::new().unwrap();
    let payload = run_example_witness(
        &temp,
        "fsi-compliant-tube",
        "    assessment pressurized { value = output.inlet_pressure; minimum = 0 Pa; evidence = authored_samples }\n",
    );
    passed_assessment(&payload, "pressurized");
}

/// `runmat check` applies the run's fluid–solid face rule to the CAD's shared faces: the
/// compliant tube's bore with its declared interface checks clean, the bore with a fluid wall
/// condition and no interface is a rigid wall, and the bore with neither is the same
/// `fea.admission.fluid_solid_face` error the run reports.
#[test]
fn fsi_check_classifies_the_cad_faces_that_join_fluid_and_solid() {
    let temp = TempDir::new().unwrap();
    let examples = repository_fixture(&temp).join("docs/simulation/examples");
    let source = fs::read_to_string(examples.join("fsi-compliant-tube.fea")).unwrap();
    assert_fea_checks(&temp, "docs/simulation/examples/fsi-compliant-tube.fea");
    let start = source.find("    interface wetted {").unwrap();
    let end = start + source[start..].find("\n    }\n").unwrap() + "\n    }\n".len();
    let check = |name: &str, replacement: &str| -> Value {
        fs::write(
            examples.join(name),
            format!("{}{replacement}{}", &source[..start], &source[end..]),
        )
        .unwrap();
        let output = runmat_from_repository(
            &temp,
            &[
                "check",
                &format!("docs/simulation/examples/{name}"),
                "--json",
            ],
        );
        serde_json::from_slice(&output.stdout).unwrap_or_else(|_| {
            panic!(
                "{name}: stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
        })
    };
    let undeclared = check("fsi-undeclared-bore.fea", "");
    assert_eq!(undeclared["status"], "invalid", "{undeclared}");
    let diagnostics = undeclared["diagnostics"].to_string();
    assert!(
        diagnostics.contains("fea.admission.fluid_solid_face") && diagnostics.contains("Bore"),
        "{diagnostics}"
    );
    let rigid = check(
        "fsi-rigid-bore.fea",
        "    constraint bore_wall { fluid.no_slip_wall { target = geometry.tube.region.bore } }\n",
    );
    assert!(
        !rigid["diagnostics"]
            .to_string()
            .contains("fea.admission.fluid_solid_face"),
        "{rigid}"
    );
}

/// Check one variant of a documentation example written next to it, returning the JSON report.
fn check_variant(temp: &TempDir, name: &str, source: &str) -> Value {
    let examples = repository_fixture(temp).join("docs/simulation/examples");
    fs::write(examples.join(name), source).unwrap();
    let output = runmat_from_repository(
        temp,
        &[
            "check",
            &format!("docs/simulation/examples/{name}"),
            "--json",
        ],
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|_| {
        panic!(
            "{name}: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

/// G2: `runmat check` binds every observation to a field its family declares, with the same
/// rule run preparation applies. Steady conduction declares current density per element, so
/// a nodal current density is the `fea.admission.observation` error run reports.
#[test]
fn check_rejects_an_observation_its_family_does_not_declare() {
    let temp = TempDir::new().unwrap();
    let study = |hole_edge: &str| {
        format!(
            r#"import {{ copper }} from "./copper.module"

geometry bar {{
    file = "./geometry/cantilever.step"
    units = mm
    region body : solid {{ select name "Beam"; expect exactly_one }}
    region terminal_a : face {{ select name "Loaded end"; expect exactly_one }}
    region terminal_b : face {{ select name "Fixed end"; expect exactly_one }}
}}

mesh bar on geometry.bar {{
    tetrahedra {{
        order = linear
        target_size = 1 m
        maximum_deviation = 0.001 m
    }}
}}

model conducting_bar {{
    electromagnetic {{ equation = steady_conduction }}
    assign material.copper to geometry.bar.region.body
    constraint return_terminal {{
        electrical.potential {{ target = geometry.bar.region.terminal_b; value = 0 V }}
    }}
    load supply {{
        electric_current on geometry.bar.region.terminal_a = 100 A
    }}
}}

study bar_resistance {{
    geometry = geometry.bar
    mesh = mesh.bar
    model = model.conducting_bar
    analysis conduction {{ electromagnetic static {{}} }}
    output potential = analysis.conduction.field.node.electric_potential
    output peak_current_density = max(magnitude(analysis.conduction.field.element.electric_current_density), over = geometry.bar.region.body)
    output end_current_density = max(magnitude(analysis.conduction.field.{hole_edge}.electric_current_density), over = geometry.bar.region.terminal_a)
}}
"#
        )
    };
    fs::write(
        repository_fixture(&temp).join("docs/simulation/examples/copper.module"),
        "material copper = {
    electrical = {
        reference_temperature = 20 degC
        conductivity = 58000000 A/V/m
        resistive_heating_coefficient = 0 K^-1
        relative_permittivity = 1
        relative_permeability = 1
    }
}
",
    )
    .unwrap();
    let declared = check_variant(&temp, "conduction-element-density.fea", &study("element"));
    assert_eq!(declared["status"], "valid", "{declared}");
    let undeclared = check_variant(&temp, "conduction-node-density.fea", &study("node"));
    assert_eq!(undeclared["status"], "invalid", "{undeclared}");
    // Lowering refuses the node location before admission runs, and names where the step
    // does publish the quantity (00e06f0d82: one admission rule with published locations).
    let diagnostics = undeclared["diagnostics"].to_string();
    assert!(
        diagnostics.contains("fea.semantic.output.field_location")
            && diagnostics.contains(
                "step `conduction` doesn't publish `electric_current_density` at this location"
            )
            && diagnostics.contains("`element`"),
        "{diagnostics}"
    );
}

/// G19: a transient conjugate heat transfer study starts from an authored uniform initial
/// temperature. `runmat check` reports a missing one with the run's rule, and admits the
/// study both when the model declares it and when the analysis selects it with
/// `initial_conditions`, so run never both requires and rejects it.
#[test]
fn transient_conjugate_heat_check_requires_and_admits_its_initial_temperature() {
    let temp = TempDir::new().unwrap();
    let examples = repository_fixture(&temp).join("docs/simulation/examples");
    let source = fs::read_to_string(examples.join("cht-plate-channel.fea")).unwrap();
    let transient = |selection: &str| {
        source.replace(
            "conjugate_heat_transfer steady {}",
            &format!(
                "conjugate_heat_transfer transient {{\n        start_time = 0 s\n        end_time = 10 s\n        time_step = 1 s\n{selection}    }}"
            ),
        )
    };
    let declare = |source: String| {
        source.replace(
            "    interface wetted {",
            "    initial start {\n        thermal.temperature {\n            target = whole_model\n            uniform = 293.15 K\n        }\n    }\n    interface wetted {",
        )
    };
    let missing = check_variant(&temp, "cht-transient-no-initial.fea", &transient(""));
    assert_eq!(missing["status"], "invalid", "{missing}");
    let diagnostics = missing["diagnostics"].to_string();
    assert!(
        diagnostics.contains("fea.admission.initial_condition")
            && diagnostics.contains(
                "transient conjugate heat transfer needs an authored initial temperature"
            ),
        "{diagnostics}"
    );
    let declared = check_variant(&temp, "cht-transient-declared.fea", &declare(transient("")));
    assert_eq!(declared["status"], "valid", "{declared}");
    let selected = check_variant(
        &temp,
        "cht-transient-selected.fea",
        &declare(transient(
            "        initial_conditions = [model.initial.start]\n",
        )),
    );
    assert_eq!(selected["status"], "valid", "{selected}");
    let steady = check_variant(&temp, "cht-steady-initial.fea", &declare(source.clone()));
    assert!(
        steady["diagnostics"]
            .to_string()
            .contains("steady conjugate heat transfer takes no initial conditions"),
        "{steady}"
    );
}

/// A transient conjugate heat transfer study keeps its temperatures at the end time only.
/// `runmat check` names the output that samples over time, and admits the same study when the
/// output reads the end value.
#[test]
fn transient_conjugate_heat_check_refuses_outputs_over_time() {
    let temp = TempDir::new().unwrap();
    let examples = repository_fixture(&temp).join("docs/simulation/examples");
    let source = fs::read_to_string(examples.join("cht-plate-channel.fea"))
        .unwrap()
        .replace(
            "conjugate_heat_transfer steady {}",
            "conjugate_heat_transfer transient {\n        start_time = 0 s\n        end_time = 10 s\n        time_step = 1 s\n    }",
        )
        .replace(
            "    interface wetted {",
            "    initial start {\n        thermal.temperature {\n            target = whole_model\n            uniform = 293.15 K\n        }\n    }\n    interface wetted {",
        );
    let peak = "    output peak_temperature = max(output.temperature, over = geometry.cell.region.plate)\n";
    assert!(source.contains(peak));
    let end = check_variant(&temp, "cht-transient-end.fea", &source);
    assert_eq!(end["status"], "valid", "{end}");
    let history = format!(
        "{peak}    output peak_history {{\n        value = sample(output.peak_temperature, over = time, at = [5 s, 10 s])\n        retention = explicit_samples\n        maximum_samples = 2\n    }}\n"
    );
    let over_time = check_variant(
        &temp,
        "cht-transient-history.fea",
        &source.replace(peak, &history),
    );
    assert_eq!(over_time["status"], "invalid", "{over_time}");
    let diagnostics = over_time["diagnostics"].to_string();
    assert!(
        diagnostics.contains("fea.admission.observation")
            && diagnostics.contains(
                "peak_history` samples values over time, which a transient study of coolant flow and heat can't do yet. Remove `over = time` to get the value at the end."
            ),
        "{diagnostics}"
    );
    assert!(
        !diagnostics.contains("peak_temperature` samples"),
        "{diagnostics}"
    );
}

/// Radiation in a conjugate heat transfer study leaves outside faces of the solids. `runmat check`
/// admits it on the plate's outer face and refuses the faces the model names as fluid.
#[test]
fn conjugate_heat_check_admits_radiation_on_solids_only() {
    let temp = TempDir::new().unwrap();
    let examples = repository_fixture(&temp).join("docs/simulation/examples");
    let source = fs::read_to_string(examples.join("cht-plate-channel.fea")).unwrap();
    for (face, refused_as) in [
        ("heater", None),
        ("wetted_wall", Some("a wetted wall")),
        ("channel_wall", Some("a wetted wall")),
        ("lid", Some("a wetted wall")),
        ("inlet", Some("an inlet")),
        ("outlet", Some("an outlet")),
    ] {
        let radiating = source.replacen(
            "    interface wetted {",
            &format!(
                "    load surroundings {{\n        thermal.radiation {{\n            target = geometry.cell.region.{face}\n            ambient_temperature = 293.15 K\n            emissivity = 0.9\n        }}\n    }}\n    interface wetted {{"
            ),
            1,
        );
        assert_ne!(radiating, source);
        let report = check_variant(&temp, &format!("cht-radiation-{face}.fea"), &radiating);
        let Some(kind) = refused_as else {
            assert_eq!(report["status"], "valid", "{report}");
            continue;
        };
        assert_eq!(report["status"], "invalid", "{report}");
        let sentence = format!(
            "Radiation load `surroundings` acts on `{face}`, which is {kind}. In a study that solves flow and heat together, `thermal.radiation` acts only on outside faces of solids."
        );
        assert!(
            report["diagnostics"].to_string().contains(&sentence),
            "{face}: {report}"
        );
    }
}

/// A linear structural study cannot open, close or slide a contact, so an authored contact
/// interface is an error in both `check` and `run`, never a silently ignored member.
#[test]
fn linear_structural_check_rejects_a_contact_interface() {
    let temp = TempDir::new().unwrap();
    let examples = repository_fixture(&temp).join("docs/simulation/examples");
    let source = fs::read_to_string(examples.join("structural-transient.fea")).unwrap();
    let contact = source.replacen(
        "    signal pulse",
        "    interface landing {\n contact.frictionless {\n primary = geometry.bracket.region.load_face\n secondary = geometry.bracket.region.support\n }\n }\n    signal pulse",
        1,
    );
    assert_ne!(contact, source);
    let checked = check_variant(&temp, "transient-contact.fea", &contact);
    assert_eq!(checked["status"], "invalid", "{checked}");
    let diagnostics = checked["diagnostics"].to_string();
    assert!(
        diagnostics.contains("fea.admission.structural_interface")
            && diagnostics.contains("interface `landing` declares contact"),
        "{diagnostics}"
    );
}

/// G17: a fluid–structure study couples through its declared interfaces. With every wetted
/// face a rigid wall and no interface, `runmat check` reports the run's
/// `fea.admission.interface` rule.
#[test]
fn fsi_check_requires_a_declared_fluid_structure_interface() {
    let temp = TempDir::new().unwrap();
    let examples = repository_fixture(&temp).join("docs/simulation/examples");
    let source = fs::read_to_string(examples.join("fsi-compliant-tube.fea")).unwrap();
    let start = source.find("    interface wetted {").unwrap();
    let end = start + source[start..].find("\n    }\n").unwrap() + "\n    }\n".len();
    let rigid = check_variant(
        &temp,
        "fsi-no-interface.fea",
        &format!(
            "{}    constraint bore_wall {{ fluid.no_slip_wall {{ target = geometry.tube.region.bore }} }}\n{}",
            &source[..start],
            &source[end..]
        ),
    );
    assert_eq!(rigid["status"], "invalid", "{rigid}");
    let diagnostics = rigid["diagnostics"].to_string();
    assert!(
        diagnostics.contains("fea.admission.interface")
            && diagnostics
                .contains("fluid–structure interaction needs a declared fluid–structure interface"),
        "{diagnostics}"
    );
}

// witness: FEA-COUPLING-CHAIN-001/thermal_to_prestress_to_modal @ thermoelastic/tet4/public_study;
//   coverage: partial; boundary: The thermal-prestress example runs thermal steady, then
//   thermomechanical preload, then prestressed modal from `runmat run`; no reference values.
// witness: FEA-PUBLIC-STUDIES-001/chained_and_coupled_studies_run @
//   thermoelastic/canonical_tetrahedra/public_study; coverage: partial;
//   boundary: Local public chained run only; remote execution is a separate case.
#[test]
fn thermal_prestress_example_runs_its_three_step_chain() {
    let temp = TempDir::new().unwrap();
    let payload = run_example_witness(&temp, "thermal-prestress", "");
    assert_eq!(
        payload["step_run_ids"].as_array().unwrap().len(),
        3,
        "{payload}"
    );
}

// witness: FEA-EM-FREQUENCY-001/multi_frequency_study @ harmonic_maxwell/edge_elements/public_study;
//   coverage: partial; boundary: The induction-gear example runs three authored frequencies with
//   a current-driven coil terminal from `runmat run`, one case per frequency, to a completed,
//   numerically acceptable run; no skin-depth reference is asserted here.
#[test]
fn induction_gear_example_runs_its_three_frequency_harmonic_study() {
    let temp = TempDir::new().unwrap();
    let payload = run_example_witness(&temp, "em-induction-gear-harmonic", "");
    assert_eq!(
        payload["step_run_ids"].as_array().unwrap().len(),
        3,
        "{payload}"
    );
}

/// A transient recovers reactions per node. An output of the reactions grouped by constraint is
/// refused before the solve, and the nodal one is accepted.
#[test]
fn check_rejects_a_constraint_reaction_output_on_a_transient() {
    let temp = TempDir::new().unwrap();
    let source = fs::read_to_string(
        repository_fixture(&temp).join("docs/simulation/examples/structural-transient.fea"),
    )
    .unwrap();
    let study = |location: &str| {
        source.replace(
            "analysis.response.field.node.displacement",
            &format!("analysis.response.field.{location}.reaction_force"),
        )
    };
    let nodal = check_variant(&temp, "transient-node-reaction.fea", &study("node"));
    assert_eq!(nodal["status"], "valid", "{nodal}");
    let grouped = check_variant(
        &temp,
        "transient-constraint-reaction.fea",
        &study("constraint"),
    );
    assert_eq!(grouped["status"], "invalid", "{grouped}");
}
