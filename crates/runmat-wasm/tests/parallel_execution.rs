#![cfg(target_arch = "wasm32")]

use js_sys::{Object, Reflect};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::wasm_bindgen_test;

#[path = "support/browser_parallel.rs"]
mod browser_parallel;
use browser_parallel::{execution_host, source_request};

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[wasm_bindgen_test]
async fn browser_scheduler_executes_compiler_bound_parfor_regions() {
    let (host, _closures) = execution_host();
    let options = Object::new();
    Reflect::set(&options, &JsValue::from_str("executionHost"), &host).unwrap();
    Reflect::set(&options, &JsValue::from_str("enableGpu"), &JsValue::FALSE).unwrap();
    let runtime = runmat_wasm::init_runmat(options.into()).await.unwrap();
    let source = r#"
pool = parpool(2);
values = zeros(1, 2);
task_seen = zeros(1, 2);
worker_seen = zeros(1, 2);
parallel_random = zeros(1, 2);
total = 0;
rng(41);
parfor (index = 1:2, 2)
  values(index) = index * 2;
  parallel_random(index) = rand();
  task = getCurrentTask();
  worker = getCurrentWorker();
  task_seen(index) = task.ID == task.ID;
  worker_seen(index) = worker.ID == worker.ID;
  total = total + index;
end
rng(41);
serial_random = zeros(1, 2);
for index = 1:2
  serial_random(index) = rand();
end
if sum(values) ~= 6 || total ~= 3 || sum(task_seen) ~= 2 || sum(worker_seen) ~= 2 || any(parallel_random ~= serial_random)
  error("RunMat:parallel:BrowserDifferential", "browser parfor result mismatch");
end
answer = pool.NumWorkers;
"#;
    let payload = runtime
        .execute_request_js(source_request("browser-parfor.m", source, 1))
        .await
        .expect("browser parfor executes through the worker host boundary");
    assert_no_error(&payload, "browser parfor");
}

#[wasm_bindgen_test]
async fn browser_runtime_executes_typed_spmd_cooperatively() {
    let (host, _closures) = execution_host();
    let options = Object::new();
    Reflect::set(&options, &JsValue::from_str("executionHost"), &host).unwrap();
    Reflect::set(&options, &JsValue::from_str("enableGpu"), &JsValue::FALSE).unwrap();
    let runtime = runmat_wasm::init_runmat(options.into()).await.unwrap();
    let source = r#"
pool = parpool(2);
shared = uint64([1, 0x0020000000000001u64, 3, 4]);
spmd(2)
  rank = spmdIndex();
  exact = uint64(0x0020000000000001u64) + uint64(rank);
  total = spmdPlus(uint16(rank));
  local = uint64([2 * rank - 1, 2 * rank]);
  codist = codistributor1d(uint32(2), uint64([2, 2]), uint64([1, 4]));
  built = codistributed.build(local, codist, "noCommunication");
  replicated = codistributed(shared, codist);
  designated = codistributed(uint64([10 * rank + 1, 10 * rank + 2]), uint32(2));
  redistributed = redistribute(replicated, codistributor2dbc(uint32([1, 2]), uint64(1), "row", uint64([1, 4])));
  localPart = getLocalPart(built);
  ownedIndices = globalIndices(built, uint32(2));
end
values = exact{:};
sums = total{[1, 2]};
assembled = gather(built);
replicatedValues = gather(replicated);
designatedValues = gather(designated);
redistributedValues = gather(redistributed);
resolvedCodist = getCodistributor(redistributed);
parts = localPart{:};
indices = ownedIndices{:};
if values(1) ~= uint64(0x0020000000000002u64) || values(2) ~= uint64(0x0020000000000003u64)
  error("RunMat:parallel:BrowserSpmdValue", "browser SPMD lost an exact rank value");
end
if sums(1) ~= uint16(3) || sums(2) ~= uint16(3)
  error("RunMat:parallel:BrowserSpmdCollective", "browser SPMD collective result mismatch");
end
if any(assembled ~= uint64([1, 2, 3, 4])) || any(parts ~= assembled) || any(indices ~= uint64([1, 2, 3, 4]))
  error("RunMat:parallel:BrowserDistributedBuild", "browser distributed build or local ownership mismatch");
end
if any(replicatedValues ~= shared)
  error("RunMat:parallel:BrowserReplicatedInput", "browser replicated construction lost its exact value");
end
if any(designatedValues ~= uint64([21, 22]))
  error("RunMat:parallel:BrowserDesignatedInput", "browser designated-rank construction selected the wrong value");
end
if any(redistributedValues ~= shared) || ~isComplete(resolvedCodist) || ~iscodistributed(redistributed)
  error("RunMat:parallel:BrowserRedistribution", "browser redistribution or codistributor inspection mismatch");
end
answer = pool.NumWorkers;
"#;
    let payload = runtime
        .execute_request_js(source_request("browser-spmd.m", source, 1))
        .await
        .expect("browser SPMD executes through the cooperative typed runtime");
    assert_no_error(&payload, "browser SPMD");
}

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
