//! `runmat-server://` file locations in the browser (worker, synchronous
//! requests). Runs when `RUNMAT_TEST_BROWSER_SERVER_URL` was set at build
//! time to a CORS-enabled project server for `acme/wing`, such as the one
//! `remote_location_builtins::serve_project_for_browser_tests` starts.
#![cfg(target_arch = "wasm32")]

use std::rc::Rc;
use std::sync::Arc;

use runmat_filesystem::remote_location::credentials::set_remote_setting;
use runmat_filesystem::{self as vfs, MemoryFsProvider};
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::execution::RuntimeExecutionService;
use runmat_value::Value;
use wasm_bindgen_test::{wasm_bindgen_test, wasm_bindgen_test_configure};

wasm_bindgen_test_configure!(run_in_worker);

const SERVER: Option<&str> = option_env!("RUNMAT_TEST_BROWSER_SERVER_URL");

fn text(value: &Value) -> String {
    String::try_from(value).unwrap_or_else(|_| format!("{value:?}"))
}

async fn call(context: &RuntimeContext, name: &str, args: &[Value]) -> Result<Value, String> {
    runmat_runtime::call_builtin_async_in_context(context, name, args)
        .await
        .map(|value| value.value().clone())
        .map_err(|err| format!("{name}: {}", err.message()))
}

/// Each function in the browser against one project: the outcome per label.
async fn exercise(context: &RuntimeContext, base: &str) -> Vec<(&'static str, Result<(), String>)> {
    let at = |name: &str| Value::from(format!("{base}/{name}"));
    let mut results = Vec::new();
    let expect = |value: Value, wanted: &str| -> Result<(), String> {
        (text(&value) == wanted)
            .then_some(())
            .ok_or(format!("got {value:?}"))
    };

    let lines = Value::StringArray(
        runmat_value::StringArray::new(vec!["x,y".into(), "1,2".into()], vec![2, 1]).unwrap(),
    );
    results.push((
        "mkdir",
        call(context, "mkdir", &[Value::from(base.to_owned())])
            .await
            .map(|_| ()),
    ));
    results.push((
        "writelines",
        call(context, "writelines", &[lines, at("in/data.csv")])
            .await
            .map(|_| ()),
    ));
    results.push((
        "fileread",
        match call(context, "fileread", &[at("in/data.csv")]).await {
            Ok(value) => expect(value, "x,y\n1,2\n"),
            Err(err) => Err(err),
        },
    ));
    results.push((
        "readlines",
        call(context, "readlines", &[at("in/data.csv")])
            .await
            .map(|_| ()),
    ));
    results.push((
        "isfile",
        match call(context, "isfile", &[at("in/data.csv")]).await {
            Ok(Value::Bool(true)) => Ok(()),
            other => Err(format!("got {other:?}")),
        },
    ));
    results.push((
        "isfolder",
        match call(context, "isfolder", &[at("in")]).await {
            Ok(Value::Bool(true)) => Ok(()),
            other => Err(format!("got {other:?}")),
        },
    ));
    results.push((
        "exist",
        match call(context, "exist", &[at("in/data.csv")]).await {
            Ok(Value::Num(n)) if n == 2.0 => Ok(()),
            other => Err(format!("got {other:?}")),
        },
    ));
    results.push((
        "readtable",
        match call(context, "readtable", &[at("in/data.csv")]).await {
            Ok(table) => match call(context, "height", &[table]).await {
                Ok(Value::Num(n)) if n == 1.0 => Ok(()),
                other => Err(format!("height {other:?}")),
            },
            Err(err) => Err(err),
        },
    ));
    results.push((
        "readmatrix",
        async {
            call(context, "writelines", &[Value::from("1,2"), at("in/m.csv")]).await?;
            let matrix = call(context, "readmatrix", &[at("in/m.csv")]).await?;
            let size = call(context, "numel", &[matrix]).await?;
            (size == Value::Num(2.0))
                .then_some(())
                .ok_or(format!("numel {size:?}"))
        }
        .await,
    ));
    results.push((
        "readcell",
        call(context, "readcell", &[at("in/data.csv")])
            .await
            .map(|_| ()),
    ));
    results.push((
        "writematrix",
        async {
            let matrix =
                Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
            call(context, "writematrix", &[matrix, at("out/m.csv")]).await?;
            let value = call(context, "fileread", &[at("out/m.csv")]).await?;
            expect(Value::from(text(&value).replace("\r\n", "\n")), "1,2\n")
        }
        .await,
    ));
    results.push((
        "writetable",
        async {
            let table = call(context, "readtable", &[at("in/data.csv")]).await?;
            call(context, "writetable", &[table, at("out/t.csv")]).await?;
            let value = call(context, "fileread", &[at("out/t.csv")]).await?;
            expect(
                Value::from(text(&value).replace("\r\n", "\n")),
                "x,y\n1,2\n",
            )
        }
        .await,
    ));
    results.push((
        "writecell",
        async {
            let cell = call(context, "readcell", &[at("in/data.csv")]).await?;
            call(context, "writecell", &[cell, at("out/c.csv")])
                .await
                .map(|_| ())
        }
        .await,
    ));
    results.push((
        "fopen+fprintf+fgetl",
        async {
            let fid = call(context, "fopen", &[at("out/f.txt"), Value::from("w")]).await?;
            call(context, "fprintf", &[fid.clone(), Value::from("hello\n")]).await?;
            call(context, "fclose", &[fid]).await?;
            let fid = call(context, "fopen", &[at("out/f.txt"), Value::from("r")]).await?;
            let line = call(context, "fgetl", &[fid.clone()]).await?;
            call(context, "fclose", &[fid]).await?;
            expect(line, "hello")
        }
        .await,
    ));
    results.push((
        "dir",
        match call(context, "dir", &[at("in")]).await {
            Ok(Value::Struct(entry))
                if entry.fields.get("name").map(text).as_deref() == Some("data.csv") =>
            {
                Ok(())
            }
            Ok(Value::StructArray(array))
                if array.clone().into_elements().iter().any(|entry| {
                    entry.fields.get("name").map(text).as_deref() == Some("data.csv")
                }) =>
            {
                Ok(())
            }
            other => Err(format!("got {other:?}")),
        },
    ));
    results.push((
        "copyfile",
        async {
            call(
                context,
                "copyfile",
                &[at("in/data.csv"), at("copy/data.csv")],
            )
            .await?;
            let value = call(context, "fileread", &[at("copy/data.csv")]).await?;
            expect(value, "x,y\n1,2\n")
        }
        .await,
    ));
    results.push((
        "movefile",
        async {
            call(context, "movefile", &[at("copy/data.csv"), at("moved.csv")]).await?;
            match call(context, "isfile", &[at("copy/data.csv")]).await? {
                Value::Bool(false) => Ok(()),
                other => Err(format!("source still there: {other:?}")),
            }
        }
        .await,
    ));
    results.push((
        "delete",
        async {
            call(context, "delete", &[at("moved.csv")]).await?;
            match call(context, "isfile", &[at("moved.csv")]).await? {
                Value::Bool(false) => Ok(()),
                other => Err(format!("still there: {other:?}")),
            }
        }
        .await,
    ));
    results.push((
        "rmdir",
        call(
            context,
            "rmdir",
            &[Value::from(base.to_owned()), Value::from("s")],
        )
        .await
        .map(|_| ()),
    ));
    results
}

/// Functions that do not pass in the browser yet (see
/// design-coord/073/lanes/objstore.md, round 3). Their checks still run.
const BROWSER_GAPS: &[&str] = &[];

#[wasm_bindgen_test]
async fn runmat_server_file_functions_in_the_browser() {
    let Some(server) = SERVER else {
        return;
    };
    let _local = vfs::replace_provider(Arc::new(MemoryFsProvider::new()));
    set_remote_setting("RUNMAT_SERVER_URL", Some(server.to_owned()));
    set_remote_setting("RUNMAT_API_KEY", Some("test-token".into()));
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let base = format!(
        "runmat-server://acme/wing/browser-{}",
        js_sys::Date::now() as u64
    );
    let results = exercise(&context, &base).await;
    let mut unexpected = Vec::new();
    for (label, outcome) in &results {
        wasm_bindgen_test::console_log!("{label}: {outcome:?}");
        if let Err(message) = outcome {
            if !BROWSER_GAPS.contains(label) {
                unexpected.push(format!("{label}: {message}"));
            }
        }
    }
    // An unknown project is reported as missing.
    let missing = vfs::read_async("runmat-server://acme/nope/a.csv")
        .await
        .unwrap_err();
    assert_eq!(missing.kind(), std::io::ErrorKind::NotFound, "{missing}");
    assert!(
        unexpected.is_empty(),
        "failures:\n{}",
        unexpected.join("\n")
    );
}
