//! The browser host can release a breakpoint in an actual saved-file request.
use futures::future::{select, Either};
use wasm_bindgen::{closure::Closure, JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::wasm_bindgen_test;

use super::{init_options, shared};

#[wasm_bindgen_test(async)]
async fn saved_file_breakpoint_waits_for_the_browser_input_promise() {
    const PATH: &str = "/browserDebugger.m";
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let fs = shared::test_fs_provider();
    let write: js_sys::Function = js_sys::Reflect::get(&fs, &"writeFile".into())
        .unwrap()
        .dyn_into()
        .unwrap();
    let script = b"value = 41;\nvalue = value + 1;\nassert(value == 42);\n";
    let bytes = js_sys::Uint8Array::from(script.as_slice());
    let written = write.call2(&fs, &PATH.into(), bytes.as_ref()).unwrap();
    JsFuture::from(js_sys::Promise::resolve(&written))
        .await
        .unwrap();
    runtime.set_fs_provider(fs).unwrap();

    let (reached, waiting) = futures::channel::oneshot::channel();
    let mut reached = Some(reached);
    let handler = Closure::<dyn FnMut(JsValue) -> JsValue>::new(move |request| {
        assert_eq!(
            js_sys::Reflect::get(&request, &"prompt".into())
                .unwrap()
                .as_string()
                .as_deref(),
            Some("Paused at line 2\nK>> "),
        );
        assert_eq!(
            js_sys::Reflect::get(&request, &"kind".into())
                .unwrap()
                .as_string()
                .as_deref(),
            Some("line"),
        );
        js_sys::Promise::new(&mut |resolve, _| {
            assert!(reached
                .take()
                .expect("only one debugger prompt")
                .send(resolve)
                .is_ok());
        })
        .into()
    });
    runtime.set_input_handler(handler.as_ref().clone()).unwrap();
    let registered = shared::execute_script_with_runtime(
        &runtime,
        "dbstop in '/browserDebugger.m' at 2 if value == 41;\nB = dbstatus;\nassert(B.line == 2);",
    )
    .await;
    assert!(registered.error.is_none(), "{:?}", registered.error);

    let execute = || {
        let source = js_sys::Object::new();
        js_sys::Reflect::set(&source, &"kind".into(), &"path".into()).unwrap();
        js_sys::Reflect::set(&source, &"path".into(), &PATH.into()).unwrap();
        let request = js_sys::Object::new();
        js_sys::Reflect::set(&request, &"source".into(), source.as_ref()).unwrap();
        runtime.execute_request_js(request.into())
    };
    let Either::Left((Ok(release), pending)) = select(waiting, Box::pin(execute())).await else {
        panic!("saved-file execution completed before it reached the breakpoint");
    };
    release.call1(&JsValue::NULL, &"dbcont".into()).unwrap();
    let outcome: shared::ExecPayload =
        serde_wasm_bindgen::from_value(pending.await.unwrap()).unwrap();
    assert!(outcome.error.is_none(), "{:?}", outcome.error);

    let cleared =
        shared::execute_script_with_runtime(&runtime, "dbclear all; assert(isempty(dbstatus));")
            .await;
    assert!(cleared.error.is_none(), "{:?}", cleared.error);
    runtime.set_input_handler(JsValue::NULL).unwrap();
    let outcome: shared::ExecPayload =
        serde_wasm_bindgen::from_value(execute().await.unwrap()).unwrap();
    assert!(outcome.error.is_none(), "{:?}", outcome.error);
    runtime.dispose();
}
