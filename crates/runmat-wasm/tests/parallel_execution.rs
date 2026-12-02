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

/// The browser session opens no listening ports: pctconfig() reports
/// portrange 0 and an empty hostname, and changing a setting is refused
/// after validation, leaving the settings unchanged.
#[wasm_bindgen_test]
async fn browser_pctconfig_reports_and_refuses_settings() {
    let options = Object::new();
    Reflect::set(&options, &JsValue::from_str("enableGpu"), &JsValue::FALSE).unwrap();
    let runtime = runmat_wasm::init_runmat(options.into()).await.unwrap();
    let source = r#"
config = pctconfig();
assert(isstruct(config) && isequal(fieldnames(config), {'portrange'; 'hostname'}));
assert(isequal(config.portrange, 0));
assert(ischar(config.hostname) && isempty(config.hostname));
caught = '';
message = '';
try
  pctconfig('hostname', 'fdm4', 'portrange', [21000 22000]);
catch err
  caught = err.identifier;
  message = err.message;
end
assert(strcmp(caught, 'RunMat:pctconfig:UnavailableInBrowser'), caught);
assert(contains(message, 'not yet available in the browser in this release'), message);
caught = '';
try
  pctconfig('portrange', [3 2]);
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:pctconfig:InvalidPortRange'), caught);
config = pctconfig();
assert(isequal(config.portrange, 0) && isempty(config.hostname));
answer = 1;
"#;
    let payload = runtime
        .execute_request_js(source_request("browser-pctconfig.m", source, 1))
        .await
        .expect("browser pctconfig request completes");
    assert_no_error(&payload, "browser pctconfig");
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

/// minibatchqueue preprocessing admits through the selected execution
/// service's callback batches, the owner parfor and the numerical solvers
/// use. A browser session that cannot open a worker pool here refuses
/// 'parallel' and DispatchInBackground=true when `next` runs MiniBatchFcn,
/// with RunMat:Execution:ParallelCallbackUnavailable, leaves the observation
/// available, and runs 'background' and 'serial' in the client session.
#[wasm_bindgen_test]
async fn browser_minibatchqueue_worker_environments_use_the_callback_batch_owner() {
    let options = Object::new();
    Reflect::set(&options, &JsValue::from_str("enableGpu"), &JsValue::FALSE).unwrap();
    let runtime = runmat_wasm::init_runmat(options.into()).await.unwrap();
    let source = r#"
ds = arrayDatastore([1;2;3;4]);
q = minibatchqueue(ds, MiniBatchSize=2, MiniBatchFcn=@double2, ...
    PreprocessingEnvironment="serial", OutputAsDlarray=false);
assert(isequal(next(q), single([2;4])));
% background runs on the client when no pool is open.
q = minibatchqueue(ds, MiniBatchSize=2, MiniBatchFcn=@double2, ...
    PreprocessingEnvironment="background", OutputAsDlarray=false);
assert(isequal(next(q), single([2;4])));
q1 = minibatchqueue(ds, MiniBatchSize=2, MiniBatchFcn=@double2, ...
    PreprocessingEnvironment="parallel", OutputAsDlarray=false);
q2 = minibatchqueue(ds, MiniBatchSize=2, MiniBatchFcn=@double2, ...
    DispatchInBackground=true, OutputAsDlarray=false);
assert(strcmp(q2.PreprocessingEnvironment, 'parallel'));
refused = 0;
for q = {q1, q2}
  try
    next(q{1});
  catch err
    assert(strcmp(err.identifier, 'RunMat:Execution:ParallelCallbackUnavailable'), err.identifier);
    assert(hasdata(q{1}));
    refused = refused + 1;
  end
end
assert(refused == 2);
answer = refused;
function y = double2(x)
  y = 2*cat(1, x{:});
end
"#;
    let payload = runtime
        .execute_request_js(source_request(
            "browser-minibatchqueue-workers.m",
            source,
            1,
        ))
        .await
        .expect("browser minibatchqueue request completes");
    assert_no_error(&payload, "browser minibatchqueue worker environments");
}
