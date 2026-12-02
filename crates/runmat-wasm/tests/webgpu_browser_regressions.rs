#![cfg(target_arch = "wasm32")]
//! Browser regressions that run with GPU acceleration enabled. A WASM
//! instance keeps the acceleration settings of its first session (see
//! `runtime/gpu.rs`), so these tests run in their own test binary, apart from
//! the CPU sessions of `symptom_browser_regressions`.

use wasm_bindgen_test::wasm_bindgen_test;

// This target uses only the session and stdout helpers.
#[allow(dead_code)]
#[path = "support/symptom_regressions_shared.rs"]
#[allow(dead_code)]
mod shared;
#[path = "support/browser_canvas.rs"]
mod browser_canvas;

use browser_canvas::*;

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[wasm_bindgen_test(async)]
async fn image_normalize_vecdim_workload_completes_with_webgpu() {
    let runtime = runmat_wasm::init_runmat(init_options(true))
        .await
        .expect("initialize wasm runtime");
    let gpu_status: GpuStatusPayload =
        serde_wasm_bindgen::from_value(runtime.gpu_status().expect("gpu status"))
            .expect("deserialize gpu status");
    if !gpu_status.active {
        if is_runtime_webgpu_adapter_unavailable(&gpu_status) {
            web_sys::console::warn_1(
                &format!(
                    "Skipping image normalize vecdim WebGPU check: requested={}, active={}, error={:?}",
                    gpu_status.requested, gpu_status.active, gpu_status.error
                )
                .into(),
            );
            return;
        }
        panic!(
            "image normalize vecdim WebGPU check expected active GPU: requested={}, active={}, error={:?}",
            gpu_status.requested, gpu_status.active, gpu_status.error
        );
    }

    let script = r#"
rng(0); B=2; H=4; W=5;
gain=single(1.0123); bias=single(-0.02); gamma=single(1.8); eps0=single(1e-6);

imgs = rand(B, H, W, 'single');
mu = mean(imgs, [2 3]);
sigma = sqrt(mean((imgs - mu).^2, [2 3]) + eps0);
out = ((imgs - mu) ./ sigma) * gain + bias;
out = out .^ gamma;
mse = mean(abs(out - imgs).^2, 'all');

fprintf('RESULT_ok MSE=%.6e\n', double(mse));
"#;

    let payload = shared::execute_script_with_runtime(&runtime, script).await;
    if let Some(err) = payload.error {
        panic!(
            "image normalize vecdim wasm execution failed: {} (gpu requested={}, active={}, gpu error={:?})",
            err.message, gpu_status.requested, gpu_status.active, gpu_status.error
        );
    }
    let stdout_text = shared::stdout_text(&payload);
    assert!(
        stdout_text.contains("RESULT_ok MSE="),
        "image normalize vecdim workload produced unexpected stdout: {stdout_text:?}"
    );
}

#[wasm_bindgen_test(async)]
async fn image_normalize_vecdim_clamped_benchmark_shape_completes_with_webgpu() {
    let runtime = runmat_wasm::init_runmat(init_options(true))
        .await
        .expect("initialize wasm runtime");
    let gpu_status: GpuStatusPayload =
        serde_wasm_bindgen::from_value(runtime.gpu_status().expect("gpu status"))
            .expect("deserialize gpu status");
    if !gpu_status.active {
        if is_runtime_webgpu_adapter_unavailable(&gpu_status) {
            web_sys::console::warn_1(
                &format!(
                    "Skipping clamped image normalize vecdim WebGPU check: requested={}, active={}, error={:?}",
                    gpu_status.requested, gpu_status.active, gpu_status.error
                )
                .into(),
            );
            return;
        }
        panic!(
            "clamped image normalize vecdim WebGPU check expected active GPU: requested={}, active={}, error={:?}",
            gpu_status.requested, gpu_status.active, gpu_status.error
        );
    }

    let script = r#"
rng(0); B=2; H=4; W=5;
gain=single(1.0123); bias=single(-0.02); gamma=single(1.8); eps0=single(1e-6);

imgs = rand(B, H, W, 'single');
mu = single(mean(imgs, [2 3], 'native'));
sigma = single(sqrt(mean((imgs - mu).^2, [2 3], 'native') + eps0));
out = single(((imgs - mu) ./ sigma) * gain + bias);
out = max(out, single(0));
out = single(out .^ gamma);
err = out - imgs;
mse = mean(err .* err, 'all');

fprintf('RESULT_ok MSE=%.6e\n', double(mse));
"#;

    let payload = shared::execute_script_with_runtime(&runtime, script).await;
    if let Some(err) = payload.error {
        panic!(
            "clamped image normalize vecdim wasm execution failed: {} (gpu requested={}, active={}, gpu error={:?})",
            err.message, gpu_status.requested, gpu_status.active, gpu_status.error
        );
    }
    let stdout_text = shared::stdout_text(&payload);
    assert!(
        stdout_text.contains("RESULT_ok MSE="),
        "clamped image normalize vecdim workload produced unexpected stdout: {stdout_text:?}"
    );
    assert!(
        !stdout_text.contains("MSE=NaN"),
        "clamped image normalize vecdim workload should produce finite stdout: {stdout_text:?}"
    );
}

#[wasm_bindgen_test(async)]
async fn surface_animation_loop_presents_without_runtime_error() {
    let runtime = runmat_wasm::init_runmat(init_options(true))
        .await
        .expect("initialize wasm runtime");
    let canvas = create_canvas(640, 480);
    let (blank_nonzero, blank_colors) = rendered_pixel_stats(&canvas).await;
    assert_eq!(blank_nonzero, 0, "new canvas should start transparent");
    assert_eq!(
        blank_colors, 1,
        "new canvas should have one transparent color"
    );
    let surface_id = match runmat_wasm::create_plot_surface(canvas.clone().into()).await {
        Ok(surface_id) => surface_id,
        Err(err) => {
            let message = js_error_text(&err);
            if is_canvas_webgpu_unavailable(&message) {
                web_sys::console::warn_1(
                    &format!(
                        "Skipping surface animation presentation check: browser has no canvas-compatible WebGPU adapter ({message})"
                    )
                    .into(),
                );
                return;
            }
            panic!("create plot surface: {message}");
        }
    };

    let script = r#"
XRange = -2:0.02:2;
YRange = -2:0.02:2;
T = 2/30;
FPS = 30;
dT = 1/FPS;
noise = 1.0;

[X, Y] = meshgrid(XRange, YRange);

for t = 0:dT:T
    R = sqrt(X.^2 + Y.^2);
    Z = sin(t*R) ./ R + rand(size(R)) * noise;
    surf(X, Y, Z);
    pause(dT);
end

disp(1);
"#;

    let payload = shared::execute_script_with_runtime(&runtime, script).await;
    if let Some(err) = payload.error {
        panic!("surf animation loop wasm execution failed: {}", err.message);
    }
    let stdout_text = shared::stdout_text(&payload);
    assert!(
        stdout_text.split_whitespace().any(|token| token == "1"),
        "surf animation loop produced unexpected stdout: {stdout_text:?}"
    );
    runmat_wasm::present_surface(surface_id).expect("present bound plot surface");
    let (nonzero_pixels, sampled_colors) = rendered_pixel_stats(&canvas).await;
    assert!(
        nonzero_pixels > (canvas.width() as usize * canvas.height() as usize) / 2,
        "surf animation rendered too few nonzero pixels: {nonzero_pixels}"
    );
    assert!(
        sampled_colors >= 8,
        "surf animation rendered insufficient color variation: {sampled_colors}"
    );
}
