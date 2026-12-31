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
    use runmat_runtime::context::{
        InputDialogRequest, InputDialogResponse, QuestionDialogRequest, QuestionDialogResponse,
    };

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
    let input_calls = Rc::new(Cell::new(0));
    let observed = Rc::clone(&input_calls);
    let input_handler = Closure::<dyn FnMut(JsValue, web_sys::AbortSignal) -> JsValue>::new(
        move |request: JsValue, signal: web_sys::AbortSignal| {
            assert_eq!(
                js_sys::Reflect::get(&request, &"window_style".into())
                    .unwrap()
                    .as_string()
                    .as_deref(),
                Some("modal")
            );
            assert_eq!(
                js_sys::Reflect::get(&request, &"interpreter".into())
                    .unwrap()
                    .as_string()
                    .as_deref(),
                Some("plain")
            );
            let request: InputDialogRequest = serde_wasm_bindgen::from_value(request).unwrap();
            assert_eq!(request.title, "Inputs");
            assert_eq!(request.fields.len(), 2);
            assert_eq!(request.fields[0].prompt, "Name");
            assert_eq!(request.fields[0].rows, 2);
            assert_eq!(request.fields[0].columns, Some(12));
            assert_eq!(request.fields[0].default_value, "alpha");
            assert_eq!(request.fields[1].default_value, "42");
            assert!(request.defaults_provided);
            assert!(!request.resize);
            assert!(!signal.aborted());
            let response = match observed.get() {
                0 => serde_wasm_bindgen::to_value(&InputDialogResponse::Submitted {
                    values: vec!["edited\nline two".into(), "43".into()],
                })
                .unwrap(),
                1 => serde_wasm_bindgen::to_value(&InputDialogResponse::Default).unwrap(),
                2 => serde_wasm_bindgen::to_value(&InputDialogResponse::Dismissed).unwrap(),
                _ => {
                    let invalid = js_sys::Object::new();
                    js_sys::Reflect::set(&invalid, &"kind".into(), &"default".into()).unwrap();
                    js_sys::Reflect::set(&invalid, &"values".into(), &js_sys::Array::new())
                        .unwrap();
                    invalid.into()
                }
            };
            observed.set(observed.get() + 1);
            js_sys::Promise::resolve(&response).into()
        },
    );
    runtime
        .set_input_dialog_handler(input_handler.as_ref().clone())
        .unwrap();
    runtime.set_fs_provider(shared::test_fs_provider()).unwrap();
    let chosen = shared::execute_script_with_runtime(
        &runtime,
        "assert(strcmp(questdlg('Proceed?','Results','Start','Later','Later'),'Later'));",
    )
    .await;
    assert!(chosen.error.is_none(), "{:?}", chosen.error);
    let submitted = shared::execute_script_with_runtime(&runtime,
        "answer=inputdlg({'Name','Code'},'Inputs',[2 12;1 8],{'alpha','42'}); assert(iscell(answer) && isequal(size(answer),[2 1])); assert(isequal(answer{1},['edited  ';'line two']) && strcmp(answer{2},'43'));").await;
    assert!(submitted.error.is_none(), "{:?}", submitted.error);

    runtime.reset_session().unwrap();
    let dismiss = shared::execute_script_with_runtime(&runtime,
        "result=questdlg('Proceed?','Results','Start','Later','Later'); assert(ischar(result) && isempty(result));").await;
    assert!(dismiss.error.is_none(), "{:?}", dismiss.error);
    assert_eq!(calls.get(), 2);
    let defaults = shared::execute_script_with_runtime(&runtime,
        "answer=inputdlg({'Name','Code'},'Inputs',[2 12;1 8],{'alpha','42'}); assert(strcmp(answer{1},'alpha') && strcmp(answer{2},'42'));").await;
    assert!(defaults.error.is_none(), "{:?}", defaults.error);
    let dismissed = shared::execute_script_with_runtime(&runtime,
        "answer=inputdlg({'Name','Code'},'Inputs',[2 12;1 8],{'alpha','42'}); assert(iscell(answer) && isempty(answer));").await;
    assert!(dismissed.error.is_none(), "{:?}", dismissed.error);
    let invalid = shared::execute_script_with_runtime(
        &runtime,
        "inputdlg({'Name','Code'},'Inputs',[2 12;1 8],{'alpha','42'});",
    )
    .await;
    assert!(
        invalid.error.is_some(),
        "unknown response fields must be rejected"
    );
    assert_eq!(input_calls.get(), 4);
    // Cancel an actual suspended script, then retire the browser request.
    for dialog in ["question", "input", "list"] {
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
        if dialog == "list" {
            runtime
                .set_list_dialog_handler(pending.as_ref().clone())
                .unwrap();
        } else if dialog == "input" {
            runtime
                .set_input_dialog_handler(pending.as_ref().clone())
                .unwrap();
        } else {
            runtime
                .set_question_dialog_handler(pending.as_ref().clone())
                .unwrap();
        }
        use futures::future::{select, Either};
        let run = Box::pin(shared::execute_script_with_runtime(
            &runtime,
            if dialog == "list" {
                "listdlg('ListString',{'Wait'});"
            } else if dialog == "input" {
                "inputdlg('Wait');"
            } else {
                "questdlg('Wait');"
            },
        ));
        let (signal, resolve, run) = match select(run, wait_for_dialog).await {
            Either::Left((result, _)) => {
                panic!("question completed before presentation: {:?}", result.error)
            }
            Either::Right((Ok((signal, resolve)), run)) => (signal, resolve, run),
            Either::Right((Err(error), _)) => panic!("presenter never started: {error}"),
        };
        assert!(runtime.set_list_dialog_handler(JsValue::NULL).is_err());
        assert!(runtime.set_input_dialog_handler(JsValue::NULL).is_err());
        assert!(runtime.set_question_dialog_handler(JsValue::NULL).is_err());
        runtime.cancel_execution();
        assert!(run.await.error.is_some());
        assert!(signal.aborted());
        resolve
            .call1(
                &JsValue::UNDEFINED,
                &serde_wasm_bindgen::to_value(&QuestionDialogResponse::Dismissed).unwrap(),
            )
            .unwrap();
        if dialog == "list" {
            runtime.set_list_dialog_handler(JsValue::NULL).unwrap();
        } else if dialog == "input" {
            runtime.set_input_dialog_handler(JsValue::NULL).unwrap();
        } else {
            runtime.set_question_dialog_handler(JsValue::NULL).unwrap();
        }
    }

    runtime.set_question_dialog_handler(JsValue::NULL).unwrap();
    runtime.set_input_dialog_handler(JsValue::NULL).unwrap();
    let refuse = shared::execute_script_with_runtime(&runtime, "questdlg('No presenter');").await;
    assert!(refuse.error.is_some());
    let refuse_input =
        shared::execute_script_with_runtime(&runtime, "inputdlg('No presenter');").await;
    assert!(refuse_input.error.is_some());
    runtime.dispose();
}

/// No navigator, OS clipboard, real clipboard text or user permission is used.
#[wasm_bindgen_test(async)]
async fn clipboard_uses_fake_selected_host_and_shared_request_retirement() {
    use runmat_runtime::context::{ClipboardRequest, ClipboardResponse};
    use std::cell::RefCell;
    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &"enableGpu".into(), &JsValue::FALSE).unwrap();
    let runtime = runmat_wasm::init_runmat(options.into()).await.unwrap();
    let text = Rc::new(RefCell::new(None::<String>));
    let mode = Rc::new(Cell::new(0));
    let fake_text = Rc::clone(&text);
    let selected_mode = Rc::clone(&mode);
    let handler = Closure::<dyn FnMut(JsValue, web_sys::AbortSignal) -> JsValue>::new(
        move |request: JsValue, signal: web_sys::AbortSignal| {
            assert!(!signal.aborted());
            let request: ClipboardRequest = serde_wasm_bindgen::from_value(request).unwrap();
            if selected_mode.get() == 1 {
                let denied = js_sys::Error::new("private fake text must not appear in diagnostics");
                denied.set_name("NotAllowedError");
                return js_sys::Promise::reject(&denied).into();
            }
            if selected_mode.get() == 3 {
                let invalid = js_sys::Object::new();
                js_sys::Reflect::set(&invalid, &"kind".into(), &"text".into()).unwrap();
                js_sys::Reflect::set(
                    &invalid,
                    &"text".into(),
                    &js_sys::JsString::from_char_code(&[0xd800]),
                )
                .unwrap();
                return js_sys::Promise::resolve(&invalid).into();
            }
            let response = if selected_mode.get() == 2 {
                ClipboardResponse::Written
            } else {
                match request {
                    ClipboardRequest::WriteText { text } => {
                        fake_text.replace(Some(text));
                        ClipboardResponse::Written
                    }
                    ClipboardRequest::ReadText => ClipboardResponse::Text {
                        text: fake_text.borrow().clone(),
                    },
                }
            };
            let response = serde::Serialize::serialize(
                &response,
                &serde_wasm_bindgen::Serializer::new().serialize_missing_as_null(true),
            )
            .unwrap();
            js_sys::Promise::resolve(&response).into()
        },
    );
    runtime
        .set_clipboard_handler(handler.as_ref().clone())
        .unwrap();
    runtime.set_fs_provider(shared::test_fs_provider()).unwrap();
    let copied = shared::execute_script_with_runtime(&runtime,
        "clipboard('copy','FAKE_CLIPBOARD'); answer=clipboard('paste'); assert(ischar(answer) && strcmp(answer,'FAKE_CLIPBOARD'));").await;
    assert!(copied.error.is_none(), "{:?}", copied.error);
    // clipboard.html: numeric data is copied as its mat2str text.
    let numeric = shared::execute_script_with_runtime(&runtime,
        "clipboard('copy',[1 2;3 4]); assert(strcmp(clipboard('paste'),'[1 2;3 4]')); clipboard('copy',pi); assert(strcmp(clipboard('paste'),'3.14159265358979')); clipboard('copy',[true false]); assert(strcmp(clipboard('paste'),'[true false]')); clipboard('copy','FAKE_CLIPBOARD');").await;
    assert!(numeric.error.is_none(), "{:?}", numeric.error);
    let peer_options = js_sys::Object::new();
    js_sys::Reflect::set(&peer_options, &"enableGpu".into(), &JsValue::FALSE).unwrap();
    let peer = runmat_wasm::init_runmat(peer_options.into()).await.unwrap();
    peer.set_clipboard_handler(handler.as_ref().clone())
        .unwrap();
    peer.set_clipboard_handler(JsValue::NULL).unwrap();
    peer.dispose();
    runtime.reset_session().unwrap();
    let retained = shared::execute_script_with_runtime(
        &runtime,
        "assert(strcmp(clipboard('paste'),'FAKE_CLIPBOARD'));",
    )
    .await;
    assert!(retained.error.is_none(), "{:?}", retained.error);
    text.replace(None);
    let empty = shared::execute_script_with_runtime(
        &runtime,
        "answer=clipboard('paste'); assert(ischar(answer) && isempty(answer));",
    )
    .await;
    assert!(empty.error.is_none(), "{:?}", empty.error);
    mode.set(1);
    let denied = shared::execute_script_with_runtime(&runtime,
        "caught=false; try; clipboard('paste'); catch err; caught=strcmp(err.identifier,'RunMat:host:ClipboardPermissionDenied') && ~contains(err.message,'private'); end; assert(caught);").await;
    assert!(denied.error.is_none(), "{:?}", denied.error);
    mode.set(2);
    let mismatch = shared::execute_script_with_runtime(&runtime,
        "caught=false; try; clipboard('paste'); catch err; caught=strcmp(err.identifier,'RunMat:clipboard:InvalidHostResponse'); end; assert(caught);").await;
    assert!(mismatch.error.is_none(), "{:?}", mismatch.error);
    mode.set(3);
    let invalid_unicode = shared::execute_script_with_runtime(&runtime,
        "caught=false; try; clipboard('paste'); catch err; caught=strcmp(err.identifier,'RunMat:host:ClipboardFailed'); end; assert(caught);").await;
    assert!(
        invalid_unicode.error.is_none(),
        "{:?}",
        invalid_unicode.error
    );

    let (started, waiting) = futures::channel::oneshot::channel();
    let mut started = Some(started);
    let pending = Closure::<dyn FnMut(JsValue, web_sys::AbortSignal) -> JsValue>::new(
        move |_, signal: web_sys::AbortSignal| {
            js_sys::Promise::new(&mut |resolve, _| {
                started
                    .take()
                    .unwrap()
                    .send((signal.clone(), resolve))
                    .unwrap();
            })
            .into()
        },
    );
    runtime
        .set_clipboard_handler(pending.as_ref().clone())
        .unwrap();
    let run = Box::pin(shared::execute_script_with_runtime(
        &runtime,
        "clipboard('paste');",
    ));
    let (signal, resolve, run) = match futures::future::select(run, waiting).await {
        futures::future::Either::Right((Ok((signal, resolve)), run)) => (signal, resolve, run),
        _ => panic!("fake clipboard did not suspend"),
    };
    assert!(runtime.set_clipboard_handler(JsValue::NULL).is_err());
    runtime.cancel_execution();
    assert!(run.await.error.is_some());
    assert!(signal.aborted());
    resolve
        .call1(
            &JsValue::UNDEFINED,
            &serde_wasm_bindgen::to_value(&ClipboardResponse::Text {
                text: Some("late fake".into()),
            })
            .unwrap(),
        )
        .unwrap();
    runtime.set_clipboard_handler(JsValue::NULL).unwrap();
    let absent = shared::execute_script_with_runtime(&runtime, "clipboard('paste');").await;
    assert!(absent.error.is_some());
    runtime.dispose();
}

#[wasm_bindgen_test(async)]
async fn list_dialog_keeps_row_identity_and_is_scoped_to_the_selected_session() {
    use runmat_runtime::context::{ListDialogRequest, ListDialogResponse};
    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &"enableGpu".into(), &JsValue::FALSE).unwrap();
    let runtime = runmat_wasm::init_runmat(options.into()).await.unwrap();
    let calls = Rc::new(Cell::new(0));
    let observed = Rc::clone(&calls);
    let handler = Closure::<dyn FnMut(JsValue, web_sys::AbortSignal) -> JsValue>::new(
        move |request: JsValue, signal: web_sys::AbortSignal| {
            let request: ListDialogRequest = serde_wasm_bindgen::from_value(request).unwrap();
            assert_eq!(request.items, ["A", "B", "A"]);
            assert_eq!(request.initial, [1]);
            assert!(request.multiple);
            assert!(!signal.aborted());
            let response = match observed.get() {
                0 => ListDialogResponse::Selected {
                    indices: vec![0, 2],
                },
                1 => ListDialogResponse::Dismissed,
                _ => ListDialogResponse::Selected { indices: vec![3] },
            };
            observed.set(observed.get() + 1);
            js_sys::Promise::resolve(&serde_wasm_bindgen::to_value(&response).unwrap()).into()
        },
    );
    runtime
        .set_list_dialog_handler(handler.as_ref().clone())
        .unwrap();
    runtime.set_fs_provider(shared::test_fs_provider()).unwrap();
    runtime.reset_session().unwrap();
    let query = "[rows,ok]=listdlg('ListString',{'A','B','A'},'InitialValue',2);";
    for check in [
        "assert(ok && isequal(rows,[1 3]));",
        "assert(~ok && isempty(rows));",
    ] {
        let result =
            shared::execute_script_with_runtime(&runtime, &format!("{query}{check}")).await;
        assert!(result.error.is_none(), "{:?}", result.error);
    }
    assert!(shared::execute_script_with_runtime(&runtime, query)
        .await
        .error
        .is_some());
    runtime.set_list_dialog_handler(JsValue::NULL).unwrap();
    assert!(shared::execute_script_with_runtime(&runtime, query)
        .await
        .error
        .is_some());
    assert_eq!(calls.get(), 3);
    runtime.dispose();
    assert!(runtime.set_list_dialog_handler(JsValue::NULL).is_err());
}
