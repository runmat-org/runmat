//! Input registrations belong to their session across replacement and reset.
use std::cell::Cell;
use std::rc::Rc;

use wasm_bindgen::{closure::Closure, JsValue};
use wasm_bindgen_test::wasm_bindgen_test;

use super::shared;

#[wasm_bindgen_test(async)]
async fn input_handlers_remain_with_their_session_when_peers_clear_dispose_and_reset() {
    let options = || {
        let options = js_sys::Object::new();
        js_sys::Reflect::set(&options, &"enableGpu".into(), &JsValue::FALSE).unwrap();
        js_sys::Reflect::set(&options, &"fsProvider".into(), &shared::test_fs_provider()).unwrap();
        options.into()
    };
    let old = runmat_wasm::init_runmat(options()).await.unwrap();
    let old_calls = Rc::new(Cell::new(0));
    let calls = Rc::clone(&old_calls);
    let old_handler = Closure::<dyn FnMut(JsValue) -> JsValue>::new(move |_| {
        calls.set(calls.get() + 1);
        js_sys::Promise::resolve(&JsValue::from_str("old")).into()
    });
    old.set_input_handler(old_handler.as_ref().clone()).unwrap();

    let next = runmat_wasm::init_runmat(options()).await.unwrap();
    let next_calls = Rc::new(Cell::new(0));
    let calls = Rc::clone(&next_calls);
    let next_handler = Closure::<dyn FnMut(JsValue) -> JsValue>::new(move |_| {
        calls.set(calls.get() + 1);
        js_sys::Promise::resolve(&JsValue::from_str("6*7")).into()
    });
    next.set_input_handler(next_handler.as_ref().clone())
        .unwrap();

    let result =
        shared::execute_script_with_runtime(&old, "assert(strcmp(input('Old: ','s'),'old'));")
            .await;
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(old_calls.get(), 1);
    assert_eq!(next_calls.get(), 0);

    old.set_input_handler(JsValue::NULL).unwrap();
    let result = shared::execute_script_with_runtime(&next, "assert(input('Number: ')==42);").await;
    assert!(result.error.is_none(), "{:?}", result.error);

    // Exact app sequence: replacement handler installed, old session disposed,
    // then a script reset before the following command-window execution.
    old.set_input_handler(old_handler.as_ref().clone()).unwrap();
    old.dispose();
    next.reset_session().unwrap();
    let result = shared::execute_script_with_runtime(
        &next,
        "assert(strcmp(input('String: ','s'),'6*7')); assert(input('Number: ')==42);",
    )
    .await;
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(next_calls.get(), 3);
    next.dispose();
}

#[wasm_bindgen_test(async)]
async fn question_dialogs_use_the_selected_host_after_filesystem_replacement_and_reset() {
    use runmat_runtime::context::{QuestionDialogRequest, QuestionDialogResponse};

    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &"enableGpu".into(), &JsValue::FALSE).unwrap();
    js_sys::Reflect::set(&options, &"fsProvider".into(), &shared::test_fs_provider()).unwrap();
    let runtime = runmat_wasm::init_runmat(options.into()).await.unwrap();
    let calls = Rc::new(Cell::new(0));
    let observed = Rc::clone(&calls);
    let handler = Closure::<dyn FnMut(JsValue, web_sys::AbortSignal) -> JsValue>::new(
        move |request: JsValue, signal: web_sys::AbortSignal| {
            let request: QuestionDialogRequest = serde_wasm_bindgen::from_value(request).unwrap();
            assert_eq!(request.lines, ["Proceed?"]);
            assert_eq!(request.title, "Results");
            assert_eq!(request.buttons, ["Start", "Later"]);
            assert_eq!(request.default_button, Some(1));
            assert!(!signal.aborted());
            let outcome = if observed.get() == 0 {
                QuestionDialogResponse::Button { index: 1 }
            } else {
                QuestionDialogResponse::Dismissed
            };
            observed.set(observed.get() + 1);
            js_sys::Promise::resolve(&serde_wasm_bindgen::to_value(&outcome).unwrap()).into()
        },
    );
    runtime
        .set_question_dialog_handler(handler.as_ref().clone())
        .unwrap();
    runtime.set_fs_provider(shared::test_fs_provider()).unwrap();
    let chosen = shared::execute_script_with_runtime(
        &runtime,
        "assert(strcmp(questdlg('Proceed?','Results','Start','Later','Later'),'Later'));",
    )
    .await;
    assert!(chosen.error.is_none(), "{:?}", chosen.error);

    runtime.reset_session().unwrap();
    let dismiss = shared::execute_script_with_runtime(&runtime,
        "result=questdlg('Proceed?','Results','Start','Later','Later'); assert(ischar(result) && isempty(result));").await;
    assert!(dismiss.error.is_none(), "{:?}", dismiss.error);
    assert_eq!(calls.get(), 2);
    // Cancel an actual suspended script, then retire the browser request.
    let (started, wait_for_dialog) = futures::channel::oneshot::channel();
    let mut started = Some(started);
    let pending = Closure::<dyn FnMut(JsValue, web_sys::AbortSignal) -> JsValue>::new(
        move |_, signal: web_sys::AbortSignal| {
            let promise = js_sys::Promise::new(&mut |resolve, _| {
                started
                    .take()
                    .unwrap()
                    .send((signal.clone(), resolve))
                    .unwrap();
            });
            promise.into()
        },
    );
    runtime
        .set_question_dialog_handler(pending.as_ref().clone())
        .unwrap();
    use futures::future::{select, Either};
    let run = Box::pin(shared::execute_script_with_runtime(
        &runtime,
        "questdlg('Wait');",
    ));
    let (signal, resolve, run) = match select(run, wait_for_dialog).await {
        Either::Left((result, _)) => {
            panic!("question completed before presentation: {:?}", result.error)
        }
        Either::Right((Ok((signal, resolve)), run)) => (signal, resolve, run),
        Either::Right((Err(error), _)) => panic!("presenter never started: {error}"),
    };
    runtime.cancel_execution();
    assert!(run.await.error.is_some());
    assert!(signal.aborted());
    resolve
        .call1(
            &JsValue::UNDEFINED,
            &serde_wasm_bindgen::to_value(&QuestionDialogResponse::Dismissed).unwrap(),
        )
        .unwrap();

    runtime.set_question_dialog_handler(JsValue::NULL).unwrap();
    let refuse = shared::execute_script_with_runtime(&runtime, "questdlg('No presenter');").await;
    assert!(refuse.error.is_some());
    runtime.dispose();
}
