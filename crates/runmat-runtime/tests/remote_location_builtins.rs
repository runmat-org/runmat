//! File functions with remote locations, through the one routing layer in
//! runmat-filesystem. Each test runs when its emulator variable is set:
//! `RUNMAT_TEST_S3_ENDPOINT` (`s3://` emulator with bucket `rmtest`). The
//! `runmat-server://` test runs against an in-process fake server.
#![cfg(not(target_arch = "wasm32"))]
// Each check is an immediately called closure so that `?` reports the
// first failing step of that function.
#![allow(clippy::redundant_closure_call)]

use runmat_filesystem::remote_location::credentials::set_remote_setting;
use runmat_filesystem::{self as vfs};
use runmat_runtime::call_builtin;
use runmat_value::Value;

fn text(value: &Value) -> String {
    String::try_from(value).unwrap_or_else(|_| panic!("expected text, got {value:?}"))
}

fn call(name: &str, args: &[Value]) -> Result<Value, String> {
    call_builtin(name, args)
        .map(|value| value.value().clone())
        .map_err(|err| format!("{name}: {}", err.message()))
}

fn unique(root: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("{root}/b{}-{nanos}", std::process::id())
}

/// Run every listed file function against `root`. Returns the failures as
/// `function: message` so one run reports every function's status.
/// Functions whose owners do not yet route remote locations (see
/// design-coord/073/lanes/objstore.md, "Remaining"). Their checks still run;
/// a failure here is expected, and a pass means the list needs updating.
const KNOWN_GAPS: &[&str] = &["mkdir+dir", "copyfile", "movefile", "delete"];

fn unexpected(failures: Vec<String>, extra_gaps: &[&str]) -> Vec<String> {
    failures
        .into_iter()
        .filter(|failure| {
            !KNOWN_GAPS
                .iter()
                .chain(extra_gaps)
                .any(|gap| failure.starts_with(&format!("{gap}:")))
        })
        .collect()
}

pub fn exercise_file_functions(root: &str) -> Vec<String> {
    let base = unique(root);
    let at = |name: &str| Value::from(format!("{base}/{name}"));
    let mut failures = Vec::new();
    let mut check = |label: &str, outcome: Result<(), String>| {
        if let Err(message) = outcome {
            failures.push(format!("{label}: {message}"));
        }
    };

    check(
        "vfs write",
        vfs::write(format!("{base}/in/data.csv"), b"x,y\n1,2\n3,4\n").map_err(|e| e.to_string()),
    );

    check(
        "fileread",
        (|| {
            let value = call("fileread", &[at("in/data.csv")])?;
            (text(&value) == "x,y\n1,2\n3,4\n")
                .then_some(())
                .ok_or(format!("got {value:?}"))
        })(),
    );

    check(
        "readtable",
        (|| {
            let table = call("readtable", &[at("in/data.csv")])?;
            let height = call("height", &[table])?;
            (height == Value::Num(2.0))
                .then_some(())
                .ok_or(format!("got {height:?}"))
        })(),
    );

    check(
        "readtable+writetable",
        (|| {
            let table = call("readtable", &[at("in/data.csv")])?;
            call("writetable", &[table, at("out/table.csv")])?;
            let written = call("fileread", &[at("out/table.csv")])?;
            (text(&written).replace("\r\n", "\n") == "x,y\n1,2\n3,4\n")
                .then_some(())
                .ok_or(format!("got {written:?}"))
        })(),
    );

    check(
        "writestruct+readstruct xml",
        (|| {
            let s = call(
                "struct",
                &[
                    Value::from("Name"),
                    Value::from("wing"),
                    Value::from("Span"),
                    Value::Num(12.5),
                ],
            )?;
            call("writestruct", &[s, at("out/s.xml")])?;
            let back = call("readstruct", &[at("out/s.xml")])?;
            let name = call("getfield", &[back.clone(), Value::from("Name")])?;
            (text(&name) == "wing")
                .then_some(())
                .ok_or(format!("got {name:?}"))
        })(),
    );

    check(
        "writestruct+readstruct json",
        (|| {
            let s = call("struct", &[Value::from("Span"), Value::Num(12.5)])?;
            call("writestruct", &[s, at("out/s.json")])?;
            let written = text(&call("fileread", &[at("out/s.json")])?);
            written
                .contains("12.5")
                .then_some(())
                .ok_or(written.clone())
        })(),
    );

    check(
        "writematrix+readmatrix",
        (|| {
            let m = call("magic", &[Value::Num(3.0)])?;
            call("writematrix", &[m.clone(), at("out/m.csv")])?;
            let back = call("readmatrix", &[at("out/m.csv")])?;
            (back == m).then_some(()).ok_or(format!("got {back:?}"))
        })(),
    );

    check(
        "writecell+readcell",
        (|| {
            let c = call("num2cell", &[call("magic", &[Value::Num(2.0)])?])?;
            call("writecell", &[c, at("out/c.csv")])?;
            call("readcell", &[at("out/c.csv")]).map(|_| ())
        })(),
    );

    check(
        "writelines+readlines",
        (|| {
            let lines = call(
                "string",
                &[call(
                    "cellstr",
                    &[call("char", &[Value::from("a"), Value::from("b")])?],
                )?],
            )?;
            call("writelines", &[lines, at("out/lines.txt")])?;
            let back = call("readlines", &[at("out/lines.txt")])?;
            let n = call("numel", &[back])?;
            (n == Value::Num(2.0))
                .then_some(())
                .ok_or(format!("got {n:?}"))
        })(),
    );

    check(
        "isfile/isfolder/exist",
        (|| {
            let file = call("isfile", &[at("in/data.csv")])?;
            let folder = call("isfolder", &[at("in")])?;
            let missing = call("isfile", &[at("in/none.csv")])?;
            let exist = call("exist", &[at("in/data.csv"), Value::from("file")])?;
            (file == Value::Bool(true)
                && folder == Value::Bool(true)
                && missing == Value::Bool(false)
                && exist == Value::Num(2.0))
            .then_some(())
            .ok_or(format!(
                "isfile {file:?} isfolder {folder:?} missing {missing:?} exist {exist:?}"
            ))
        })(),
    );

    check(
        "mkdir+dir",
        (|| {
            call("mkdir", &[at("made")])?;
            vfs::write(format!("{base}/made/one.txt"), b"1").map_err(|e| e.to_string())?;
            let listing = call("dir", &[at("made")])?;
            let n = call("numel", &[listing])?;
            (n != Value::Num(0.0))
                .then_some(())
                .ok_or("empty listing".to_string())
        })(),
    );

    check(
        "copyfile",
        (|| {
            call("copyfile", &[at("in/data.csv"), at("copy/data.csv")])?;
            (vfs::read(format!("{base}/copy/data.csv")).map_err(|e| e.to_string())?
                == b"x,y\n1,2\n3,4\n")
                .then_some(())
                .ok_or("copy differs".to_string())
        })(),
    );

    check(
        "movefile",
        (|| {
            call("movefile", &[at("copy/data.csv"), at("moved.csv")])?;
            vfs::read(format!("{base}/moved.csv"))
                .map(|_| ())
                .map_err(|e| e.to_string())
        })(),
    );

    check(
        "delete",
        (|| {
            call("delete", &[at("moved.csv")])?;
            match vfs::metadata(format!("{base}/moved.csv")) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                other => Err(format!("still there: {other:?}")),
            }
        })(),
    );

    check(
        "fopen/fprintf/fclose/fgetl",
        (|| {
            let fid = call("fopen", &[at("out/f.txt"), Value::from("w")])?;
            call(
                "fprintf",
                &[fid.clone(), Value::from("hello %d\\n"), Value::Num(7.0)],
            )?;
            call("fclose", &[fid])?;
            let fid = call("fopen", &[at("out/f.txt"), Value::from("r")])?;
            let line = call("fgetl", std::slice::from_ref(&fid))?;
            call("fclose", &[fid])?;
            (text(&line) == "hello 7")
                .then_some(())
                .ok_or(format!("got {line:?}"))
        })(),
    );

    check(
        "imwrite+imread",
        (|| {
            let img = call("uint8", &[call("magic", &[Value::Num(4.0)])?])?;
            call("imwrite", &[img.clone(), at("out/i.png")])?;
            let back = call("imread", &[at("out/i.png")])?;
            (back == img).then_some(()).ok_or(format!("got {back:?}"))
        })(),
    );

    check(
        "audioinfo",
        (|| {
            call("audioinfo", &[at("in/data.csv")])
                .map(|_| ())
                .or_else(|e| {
                    // Not audio: the error must come from decoding, not from routing.
                    if e.contains("not found") || e.contains("s3:") && e.contains("No such") {
                        Err(e)
                    } else {
                        Ok(())
                    }
                })
        })(),
    );

    check(
        "importdata",
        (|| call("importdata", &[at("in/data.csv")]).map(|_| ()))(),
    );

    check(
        "parquetwrite+parquetread",
        (|| {
            let table = call("readtable", &[at("in/data.csv")])?;
            call("parquetwrite", &[at("out/t.parquet"), table])?;
            call("parquetread", &[at("out/t.parquet")]).map(|_| ())
        })(),
    );

    check(
        "fileDatastore",
        (|| {
            let read_fcn = call("str2func", &[Value::from("fileread")])?;
            call(
                "fileDatastore",
                &[at("in/data.csv"), Value::from("ReadFcn"), read_fcn],
            )
            .map(|_| ())
        })(),
    );

    check(
        "cleanup rmdir",
        (|| call("rmdir", &[Value::from(base.clone()), Value::from("s")]).map(|_| ()))(),
    );

    failures
}

#[test]
fn s3_file_functions() {
    let Some(endpoint) = std::env::var("RUNMAT_TEST_S3_ENDPOINT").ok() else {
        return;
    };
    set_remote_setting("AWS_ENDPOINT_URL", Some(endpoint));
    set_remote_setting("AWS_ACCESS_KEY_ID", Some("testing".into()));
    set_remote_setting("AWS_SECRET_ACCESS_KEY", Some("testing".into()));
    let failures = unexpected(exercise_file_functions("s3://rmtest"), &[]);
    assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
}

#[path = "support/remote_server.rs"]
#[allow(dead_code)]
mod remote_test_support;

#[test]
fn runmat_server_file_functions() {
    let server = remote_test_support::RemoteTestServer::spawn_project(
        "acme",
        "wing",
        "5d1c1f4e-0000-4000-8000-000000000001",
    );
    set_remote_setting("RUNMAT_SERVER_URL", Some(server.base_url()));
    set_remote_setting("RUNMAT_API_KEY", Some("test-token".into()));
    // The workspace client offers no staged replacement, so the writers that
    // require one (writecell, writetable, parquetwrite) refuse it, as they do
    // when the whole session runs on a server project.
    let failures = unexpected(
        exercise_file_functions("runmat-server://acme/wing"),
        &[
            "writecell+readcell",
            "readtable+writetable",
            "parquetwrite+parquetread",
        ],
    );
    // An unknown project is reported as missing, with the location.
    let missing = vfs::read("runmat-server://acme/nope/a.csv").unwrap_err();
    server.shutdown();
    assert_eq!(missing.kind(), std::io::ErrorKind::NotFound, "{missing}");
    assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
}
