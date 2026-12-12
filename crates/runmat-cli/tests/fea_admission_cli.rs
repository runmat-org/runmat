//! Public-entrypoint regression tests for offline local FEA. The OCCT-gated test runs one small
//! study; the plain-script test starts no numerical solve.
use std::{fs, process::Command};
#[path = "support/local_offline.rs"]
mod local_offline;

#[test]
fn plain_script_needs_no_session_or_server() {
    let project = tempfile::tempdir().unwrap();
    fs::write(
        project.path().join("plain.m"),
        "if false\n  unused = fea.run(\"not-executed.fea\");\nend\ndisp(7);\n",
    )
    .unwrap();
    for disable_jit in [false, true] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_runmat"));
        local_offline::configure(&mut command, project.path());
        if disable_jit {
            command.arg("--no-jit");
        }
        let output = command
            .current_dir(project.path())
            .arg("plain.m")
            .env("RUNMAT_ORG_ID", "invalid-local-test-selector")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "disable_jit={disable_jit}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains('7'));
        assert!(!project.path().join("signed-out-cli/remote.json").exists());
    }
}

/// A port that was free a moment ago and has no listener: any connection attempt fails.
fn closed_local_port_url() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    format!("http://127.0.0.1:{port}")
}

#[test]
#[cfg(feature = "occt-native")]
fn signed_out_local_fea_runs_offline_with_no_server_reachable() {
    // Local simulation needs no sign-in, organization or RunMat Server
    // (nallana, 2026-12-11). The server URL points at a closed port, so a
    // lease or admission request would fail the run.
    let project = tempfile::tempdir().unwrap();
    let server = closed_local_port_url();
    fs::create_dir_all(project.path().join("signed-out-cli")).unwrap();
    fs::write(
        project.path().join("signed-out-cli/remote.json"),
        format!(r#"{{"credential_store":"file","server_url":"{server}"}}"#),
    )
    .unwrap();
    fs::write(
        project.path().join("study.fea"),
        r#"
geometry part {
    construct {
        feature body = box(width = 1 m, depth = 0.5 m, height = 0.25 m)
        result = feature.body
    }
}
mesh volume on geometry.part {
    tetrahedra {
        order = linear
        target_size = 0.1 m
        maximum_deviation = 0.01 m
    }
}
model structure {}
study static {
    geometry = geometry.part
    mesh = mesh.volume
    model = model.structure
    analysis solve {
        structural static {}
    }
    output displacement = analysis.solve.field.node.displacement
}
"#,
    )
    .unwrap();
    for (label, org_env, org_arg) in [
        ("signed out", None, None),
        ("invalid RUNMAT_ORG_ID", Some("invalid-local-test-selector"), None),
        ("--org", None, Some("org_00000000000000000000000000000001")),
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_runmat"));
        local_offline::configure(&mut command, project.path());
        command
            .current_dir(project.path())
            .env("RUNMAT_SERVER_URL", &server)
            .args(["run", "study.fea", "--json"]);
        if let Some(org) = org_env {
            command.env("RUNMAT_ORG_ID", org);
        }
        if let Some(org) = org_arg {
            command.args(["--org", org]);
        }
        let output = command.output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{label}: {stderr}");
        assert!(!stderr.contains("RM.FEA."), "{label}: {stderr}");
        assert!(stdout.contains("displacement"), "{label}: {stdout}");
        if org_arg.is_some() {
            assert!(
                stderr.contains("--org is not needed for local runs"),
                "{label}: {stderr}"
            );
        }
    }
}
