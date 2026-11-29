#![cfg(target_arch = "wasm32")]

use runmat_wasm::init_runmat;
use serde::Deserialize;
use wasm_bindgen::JsValue;
use wasm_bindgen_test::wasm_bindgen_test;

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExecPayload {
    value_text: Option<String>,
    error: Option<ExecError>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExecError {
    message: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GpuStatusPayload {
    requested: bool,
    active: bool,
    error: Option<String>,
}

fn init_options(enable_gpu: bool) -> JsValue {
    let options = js_sys::Object::new();
    js_sys::Reflect::set(
        &options,
        &JsValue::from_str("enableGpu"),
        &JsValue::from_bool(enable_gpu),
    )
    .expect("set enableGpu");
    options.into()
}

fn execute_request(script: &str) -> JsValue {
    let source = js_sys::Object::new();
    js_sys::Reflect::set(
        &source,
        &JsValue::from_str("kind"),
        &JsValue::from_str("text"),
    )
    .expect("set source kind");
    js_sys::Reflect::set(
        &source,
        &JsValue::from_str("name"),
        &JsValue::from_str("gpu_device_test.m"),
    )
    .expect("set source name");
    js_sys::Reflect::set(
        &source,
        &JsValue::from_str("text"),
        &JsValue::from_str(script),
    )
    .expect("set source text");

    let request = js_sys::Object::new();
    js_sys::Reflect::set(&request, &JsValue::from_str("source"), source.as_ref())
        .expect("set request source");
    request.into()
}

/// The R2026a `parallel.gpu.GPUDevice` and `gpuDeviceTable` reference pages.
/// This file runs alone so its WASM instance is initialized with WebGPU.
#[wasm_bindgen_test(async)]
async fn gpu_device_reports_the_r2026a_property_set_in_browser() {
    let runtime = init_runmat(init_options(true))
        .await
        .expect("initialize wasm runtime");
    let gpu_status: GpuStatusPayload =
        serde_wasm_bindgen::from_value(runtime.gpu_status().expect("gpu status"))
            .expect("deserialize gpu status");
    assert!(
        gpu_status.requested && gpu_status.active,
        "GPUDevice check needs an active WebGPU adapter: {:?}",
        gpu_status.error
    );
    let payload: ExecPayload = serde_wasm_bindgen::from_value(
        runtime
            .execute_request_js(execute_request(
                r#"
d = gpuDevice;
assert(ischar(d.Name) && d.Index == 1 && d.DeviceSelected && d.DeviceAvailable && d.DeviceSupported);
assert(startsWith(d.UUID, 'GPU-') && numel(d.UUID) == 40, d.UUID);
assert(strcmp(d.ComputeMode, 'Default') && strcmp(d.CachePolicy, 'balanced'));
d.CachePolicy = 'minimum';
assert(strcmp(d.CachePolicy, 'minimum'), d.CachePolicy);
% WebGPU devices compute in single precision.
x = gpuArray(single(1:8)) + single(1);
assert(isequal(gather(x), single(2:9)), 'arrays still compute with no buffer cache');
d.CachePolicy = "Maximum";
assert(strcmp(gpuDevice().CachePolicy, 'maximum'), 'the policy belongs to the device');
caught = '';
try
  d.CachePolicy = 'fast';
catch err
  caught = err.identifier;
end
assert(strcmp(caught, 'RunMat:gpuDevice:InvalidCachePolicy'), caught);
d.CachePolicy = 'balanced';
assert(strcmp(d.DriverModel, 'N/A') && ischar(d.GraphicsDriverVersion));
assert(islogical(d.KernelExecutionTimeout) && islogical(d.SupportsDouble));
assert(ischar(d.ComputeCapability) && isnan(d.ToolkitVersion) && isnan(d.ClockRateKHz));
assert(isnan(d.MultiprocessorCount) && isnan(d.SingleDoubleRatio));
assert(isnan(d.TotalMemory) || d.TotalMemory > 0);
assert(isequal(size(d.MaxThreadBlockSize), [1 3]) && all(d.MaxThreadBlockSize >= 1));
assert(isequal(size(d.MaxGridSize), [1 3]) && d.MaxThreadsPerBlock >= 64 && d.MaxShmemPerBlock >= 1);
assert(isscalar(d.SIMDWidth));
assert(isdatetime(d.LastAccessed) && ~ismissing(d.LastAccessed), 'check 1');
t = gpuDeviceTable(["Index" "UUID" "MaxGridSize" "LastAccessed" "ComputeMode"]);
assert(isequal(string(t.Properties.VariableNames), ["Index" "UUID" "MaxGridSize" "LastAccessed" "ComputeMode"]), 'check 2');
assert(height(t) >= 1 && size(t.MaxGridSize, 2) == 3 && isdatetime(t.LastAccessed), 'check 3');
assert(t.UUID(1) == string(d.UUID), 'check 4');
e = gpuDeviceTable({});
assert(width(e) == 0 && height(e) == height(t), 'check 5');
caught = '';
try
  gpuDeviceTable("NotAProperty");
catch err
  caught = err.identifier;
end
assert(~isempty(caught), 'check 6');
"#,
            ))
            .await
            .expect("execute GPUDevice script"),
    )
    .expect("deserialize execution payload");
    if let Some(err) = payload.error {
        panic!("GPUDevice browser script failed: {}", err.message);
    }
    let _ = payload.value_text;
}
