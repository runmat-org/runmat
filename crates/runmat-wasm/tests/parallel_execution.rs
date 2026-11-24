#![cfg(target_arch = "wasm32")]

use js_sys::{Object, Reflect};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::wasm_bindgen_test;

#[path = "support/browser_parallel.rs"]
mod browser_parallel;
use browser_parallel::source_request;

// parfor, SPMD and worker-failure programs need fresh physical Web Workers.
// They run in the Desktop selected-program e2e (e2e/execution/selected-program.spec.ts),
// which drives the product's own Worker host.

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[wasm_bindgen_test]
async fn browser_scheduler_messages_use_the_installed_session_handler() {
    let options = Object::new();
    Reflect::set(&options, &JsValue::from_str("enableGpu"), &JsValue::FALSE).unwrap();
    let runtime = runmat_wasm::init_runmat(options.into()).await.unwrap();
    // Documented contract (MathWorks Answers 130554): without a handler the
    // message is discarded; setSchedulerMessageHandler(@fcn) passes each
    // formatted message to fcn.
    let source = r#"
global scheduler_seen
scheduler_seen = {};
dctSchedulerMessage(4,'No handler %d',1);
assert(isempty(scheduler_seen));
setSchedulerMessageHandler(@record_scheduler_message);
dctSchedulerMessage(6,'%s: %d','job',17);
dctSchedulerMessage(1,'plain');
assert(isequal(scheduler_seen,{'job: 17','plain'}));
caught = false;
try
  setSchedulerMessageHandler(42);
catch err
  caught = strcmp(err.identifier,'RunMat:setSchedulerMessageHandler:InvalidInput');
end
assert(caught);
caught = false;
try
  dctSchedulerMessage(-1,'bad level');
catch err
  caught = ~isempty(err.identifier);
end
assert(caught);
answer = numel(scheduler_seen);
function record_scheduler_message(message)
  global scheduler_seen
  scheduler_seen{end+1} = message;
end
"#;
    let payload = runtime
        .execute_request_js(source_request("browser-scheduler-messages.m", source, 1))
        .await
        .expect("browser scheduler message request completes");
    assert_no_error(&payload, "browser scheduler messages");
}

/// Language errors arrive in the payload, not as a rejected promise.
fn assert_no_error(payload: &JsValue, label: &str) {
    let error = Reflect::get(payload, &JsValue::from_str("error")).unwrap();
    assert!(
        error.is_undefined() || error.is_null(),
        "{label} failed: {:?}",
        js_sys::JSON::stringify(&error)
    );
}
