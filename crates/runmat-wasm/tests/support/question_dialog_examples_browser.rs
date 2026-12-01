//! The R2026a questdlg examples on the browser session's selected host.
use std::cell::RefCell;
use std::rc::Rc;

use wasm_bindgen::{closure::Closure, JsValue};
use wasm_bindgen_test::wasm_bindgen_test;

use super::shared;

#[wasm_bindgen_test(async)]
async fn questdlg_documented_examples_answer_through_the_browser_host() {
    use runmat_runtime::context::{
        QuestionDialogInterpreter, QuestionDialogRequest, QuestionDialogResponse,
    };

    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &"enableGpu".into(), &JsValue::FALSE).unwrap();
    js_sys::Reflect::set(&options, &"fsProvider".into(), &shared::test_fs_provider()).unwrap();
    let runtime = runmat_wasm::init_runmat(options.into()).await.unwrap();
    let requests = Rc::new(RefCell::new(Vec::<QuestionDialogRequest>::new()));
    let observed = Rc::clone(&requests);
    let handler = Closure::<dyn FnMut(JsValue, web_sys::AbortSignal) -> JsValue>::new(
        move |request: JsValue, _signal: web_sys::AbortSignal| {
            let request: QuestionDialogRequest = serde_wasm_bindgen::from_value(request).unwrap();
            // The dessert question picks Cake; the TeX question is closed.
            let outcome = if request.title == "Dessert Menu" {
                QuestionDialogResponse::Button { index: 1 }
            } else {
                QuestionDialogResponse::Dismissed
            };
            observed.borrow_mut().push(request);
            js_sys::Promise::resolve(&serde_wasm_bindgen::to_value(&outcome).unwrap()).into()
        },
    );
    runtime
        .set_question_dialog_handler(handler.as_ref().clone())
        .unwrap();
    let dessert = shared::execute_script_with_runtime(
        &runtime,
        r#"
answer = questdlg('Would you like a dessert?', ...
    'Dessert Menu', ...
    'Ice cream','Cake','No thank you','No thank you');
switch answer
    case 'Ice cream'
        dessert = 1;
    case 'Cake'
        dessert = 2;
    case 'No thank you'
        dessert = 0;
end
assert(dessert == 2);
"#,
    )
    .await;
    assert!(dessert.error.is_none(), "{:?}", dessert.error);
    let tex = shared::execute_script_with_runtime(
        &runtime,
        r#"
opts.Interpreter = 'tex';
opts.Default = 'Don''t know';
quest = 'Is \Sigma(\alpha - \beta) < 0?';
answer = questdlg(quest, 'Boundary Condition', 'Yes', 'No', 'Don''t know', opts);
assert(ischar(answer) && isequal(size(answer), [0 0]));
"#,
    )
    .await;
    assert!(tex.error.is_none(), "{:?}", tex.error);
    let requests = requests.borrow();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].buttons, ["Ice cream", "Cake", "No thank you"]);
    assert_eq!(requests[0].default_button, Some(2));
    assert_eq!(requests[0].interpreter, QuestionDialogInterpreter::Plain);
    assert_eq!(requests[1].lines, [r"Is \Sigma(\alpha - \beta) < 0?"]);
    assert_eq!(requests[1].default_button, Some(2));
    assert_eq!(requests[1].interpreter, QuestionDialogInterpreter::Tex);
    runtime.set_question_dialog_handler(JsValue::NULL).unwrap();
    runtime.dispose();
}
