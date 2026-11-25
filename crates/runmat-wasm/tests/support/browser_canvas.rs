#![cfg(target_arch = "wasm32")]
#![allow(dead_code)]
//! Browser test helpers shared by the symptom and WebGPU regression suites:
//! session options, canvases and pixel statistics.

use serde::Deserialize;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::HtmlCanvasElement;

use super::shared;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GpuStatusPayload {
    pub(crate) requested: bool,
    pub(crate) active: bool,
    pub(crate) error: Option<String>,
}

pub(crate) fn init_options(enable_gpu: bool) -> JsValue {
    let options = js_sys::Object::new();
    js_sys::Reflect::set(
        &options,
        &JsValue::from_str("enableGpu"),
        &JsValue::from_bool(enable_gpu),
    )
    .expect("set enableGpu");
    js_sys::Reflect::set(
        &options,
        &JsValue::from_str("fsProvider"),
        &shared::test_fs_provider(),
    )
    .expect("set fsProvider");
    options.into()
}

pub(crate) fn create_canvas(width: u32, height: u32) -> HtmlCanvasElement {
    let document = web_sys::window()
        .expect("browser window")
        .document()
        .expect("browser document");
    let canvas = document
        .create_element("canvas")
        .expect("create canvas element")
        .dyn_into::<HtmlCanvasElement>()
        .expect("created element is a canvas");
    canvas.set_width(width);
    canvas.set_height(height);
    canvas
}

/// Count nonzero pixels and sampled colors of the presented canvas. The
/// canvas is encoded with `toDataURL` in the calling task, before any await:
/// under headless SwiftShader WebGPU, `drawImage` from a WebGPU canvas reads
/// zeros, and the canvas keeps the frame only until the presenting task ends.
pub(crate) async fn rendered_pixel_stats(canvas: &HtmlCanvasElement) -> (usize, usize) {
    let url = canvas.to_data_url().expect("encode the presented canvas");
    let decode = js_sys::Function::new_with_args(
        "url",
        r#"
        const image = new Image();
        image.src = url;
        return image.decode().then(() => {
            const copy = document.createElement('canvas');
            copy.width = image.width;
            copy.height = image.height;
            const context = copy.getContext('2d');
            context.drawImage(image, 0, 0);
            const data = context.getImageData(0, 0, copy.width, copy.height).data;
            let nonzero = 0;
            const seen = new Set();
            for (let i = 0, pixel = 0; i < data.length; i += 4, pixel += 1) {
                if (data[i] || data[i + 1] || data[i + 2] || data[i + 3]) {
                    nonzero += 1;
                }
                if (pixel % 64 === 0) {
                    seen.add(`${data[i]},${data[i + 1]},${data[i + 2]},${data[i + 3]}`);
                }
            }
            return [nonzero, seen.size];
        });
        "#,
    );
    let promise = decode
        .call1(&JsValue::NULL, &url.into())
        .expect("decode the canvas PNG")
        .dyn_into::<js_sys::Promise>()
        .expect("decode returns a promise");
    let stats = js_sys::Array::from(&JsFuture::from(promise).await.expect("decoded PNG"));
    (
        stats.get(0).as_f64().unwrap_or(0.0) as usize,
        stats.get(1).as_f64().unwrap_or(0.0) as usize,
    )
}

pub(crate) fn js_error_text(value: &JsValue) -> String {
    if let Some(message) = value.as_string() {
        return message;
    }
    if let Some(error) = value.dyn_ref::<js_sys::Error>() {
        return String::from(error.message());
    }
    js_sys::JSON::stringify(value)
        .ok()
        .and_then(|json| json.as_string())
        .unwrap_or_else(|| format!("{value:?}"))
}

pub(crate) fn is_canvas_webgpu_unavailable(message: &str) -> bool {
    message.contains("no compatible WebGPU adapter was found")
}

pub(crate) fn is_runtime_webgpu_adapter_unavailable(status: &GpuStatusPayload) -> bool {
    status
        .error
        .as_deref()
        .map(is_canvas_webgpu_unavailable)
        .unwrap_or(false)
}
