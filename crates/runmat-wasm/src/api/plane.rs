//! Flat drawings (boards, schematics, drawing sheets) on a page's canvas.
//!
//! The page calls this on its own thread, so a drag, the picture it moves and what lies under the
//! pointer are worked out in one frame.

use super::plot::{parse_web_canvas, shared_webgpu_context};
use crate::wire::errors::js_error;
use runmat_plot::plane_scene::cpu::CpuPainter;
use runmat_plot::plane_scene::frame::{zoom_limits, Placed, View};
use runmat_plot::plane_scene::plane::Plane;
use runmat_plot::plane_scene::surface::PlaneSurface;
use runmat_plot::plane_scene::text::font::PlaneFont;
use runmat_plot::plane_scene::text::picture::Picture;
use wasm_bindgen::prelude::*;

enum Painter {
    Gpu(Box<PlaneSurface>),
    Cpu(Box<CpuPainter>),
}

/// A drawing on one canvas.
#[wasm_bindgen]
pub struct PlaneCanvas {
    plane: Plane,
    painter: Painter,
}

fn plane() -> Result<Plane, JsValue> {
    PlaneFont::parse(runmat_plot::ui_font_data::INTER_REGULAR)
        .map(Plane::new)
        .ok_or_else(|| js_error("The drawing font could not be read"))
}

/// The font drawings are lettered in, as a TrueType file. A line that needs the page's fonts for some
/// of its letters is drawn with this one for the rest.
#[wasm_bindgen(js_name = planeFont)]
pub fn plane_font() -> Vec<u8> {
    runmat_plot::ui_font_data::INTER_REGULAR.to_vec()
}

/// The least and most points per millimeter a view zooms to, for a drawing that fits at `fit`.
#[wasm_bindgen(js_name = planeZoomLimits)]
pub fn plane_zoom_limits(fit: f64) -> Vec<f64> {
    zoom_limits(fit).to_vec()
}

/// The top left of a view (`x, y, zoom`) once its box on the page went from `from` to `to`, each as
/// `[top, width, height, window width, window height]`.
#[wasm_bindgen(js_name = keepPlaneOnPage)]
pub fn keep_plane_on_page(
    x: f64,
    y: f64,
    zoom: f64,
    from: &[f64],
    to: &[f64],
) -> Result<Vec<f64>, JsValue> {
    let placed = |b: &[f64]| match *b {
        [top, width, height, across, down] => Ok(Placed {
            top,
            width,
            height,
            window: [across, down],
        }),
        _ => Err(js_error("A box on the page is five numbers")),
    };
    let view = View {
        x,
        y,
        zoom,
        size: [0, 0],
        ratio: 1.0,
    };
    let kept = view.kept_on_page(&placed(from)?, &placed(to)?);
    Ok(vec![kept.x, kept.y])
}

/// Opens a canvas for drawing with the graphics card. The error says why it can't be used; the
/// canvas is then free for `planeOnProcessor`'s pictures.
#[wasm_bindgen(js_name = openPlane)]
pub async fn open_plane(canvas: JsValue) -> Result<PlaneCanvas, JsValue> {
    let surface = PlaneSurface::open(parse_web_canvas(canvas)?, shared_webgpu_context())
        .await
        .map_err(|error| js_error(&error.to_string()))?;
    Ok(PlaneCanvas {
        plane: plane()?,
        painter: Painter::Gpu(Box::new(surface)),
    })
}

/// A drawing painted on the processor; each `draw` returns its pixels.
#[wasm_bindgen(js_name = planeOnProcessor)]
pub fn plane_on_processor() -> Result<PlaneCanvas, JsValue> {
    Ok(PlaneCanvas {
        plane: plane()?,
        painter: Painter::Cpu(Box::default()),
    })
}

#[wasm_bindgen]
impl PlaneCanvas {
    /// `webgpu`, or `cpu_reference` for the processor.
    #[wasm_bindgen(getter)]
    pub fn renderer(&self) -> String {
        match self.painter {
            Painter::Gpu(_) => "webgpu",
            Painter::Cpu(_) => "cpu_reference",
        }
        .into()
    }

    /// Takes an edit (`runmat_types::plane::SceneEdit` as JSON).
    pub fn edit(&mut self, edit: &str) -> Result<(), JsValue> {
        let edit = serde_json::from_str(edit).map_err(|e| js_error(&e.to_string()))?;
        self.plane.edit(edit);
        match &mut self.painter {
            Painter::Gpu(surface) => surface.painter().take_drawing(&self.plane),
            Painter::Cpu(painter) => painter.take_drawing(&self.plane),
        }
        Ok(())
    }

    /// Takes what is hovered, selected and shown (`plane_scene::state::State` as JSON).
    pub fn show(&mut self, state: &str) -> Result<(), JsValue> {
        let state = serde_json::from_str(state).map_err(|e| js_error(&e.to_string()))?;
        self.plane.show(state);
        match &mut self.painter {
            Painter::Gpu(surface) => surface.painter().take_raised(&self.plane),
            Painter::Cpu(painter) => painter.take_raised(&self.plane),
        }
        Ok(())
    }

    /// The lines the view needs the page to draw first, as `[{text, size}]`: the font has no letters
    /// for them, or they were drawn for another zoom.
    pub fn wanted(&self, x: f64, y: f64, zoom: f64, width: u32, height: u32, ratio: f64) -> String {
        let view = View {
            x,
            y,
            zoom,
            size: [width, height],
            ratio,
        };
        serde_json::to_string(&self.plane.wanted(&view)).unwrap_or_default()
    }

    /// Takes a line the page drew: how much of each pixel its letters cover.
    #[allow(clippy::too_many_arguments)]
    pub fn picture(
        &mut self,
        text: &str,
        size: f32,
        width: u32,
        height: u32,
        left: f32,
        baseline: f32,
        run: f32,
        ink: Vec<u8>,
    ) -> Result<(), JsValue> {
        if width == 0 || height == 0 || ink.len() != width as usize * height as usize {
            return Err(js_error("A picture needs one byte for each of its pixels"));
        }
        let picture = Picture {
            size,
            width,
            height,
            origin: [left, baseline],
            run,
            ink,
        };
        match &mut self.painter {
            Painter::Gpu(surface) => surface.painter().take_picture(text, &picture),
            Painter::Cpu(painter) => painter.restart(),
        }
        self.plane.pictures.insert(text.into(), picture);
        Ok(())
    }

    /// Draws the view: the drawing's point at the top left, points per millimeter, device pixels
    /// across and down, and device pixels per point. The processor moves its last picture there and
    /// paints what that leaves empty, at one pixel to a point; `sharpen` then finishes it.
    pub fn draw(
        &mut self,
        x: f64,
        y: f64,
        zoom: f64,
        width: u32,
        height: u32,
        ratio: f64,
    ) -> Result<(), JsValue> {
        let view = View {
            x,
            y,
            zoom,
            size: [width, height],
            ratio,
        };
        match &mut self.painter {
            Painter::Gpu(surface) => surface
                .draw(&self.plane, &view)
                .map_err(|e| js_error(&e.to_string())),
            Painter::Cpu(painter) => {
                painter.moving(&self.plane, &view);
                Ok(())
            }
        }
    }

    /// Paints the next rows of the view on the processor, at every device pixel. True once the
    /// whole view is sharp, which the graphics card's always is.
    #[allow(clippy::too_many_arguments)]
    pub fn sharpen(
        &mut self,
        x: f64,
        y: f64,
        zoom: f64,
        width: u32,
        height: u32,
        ratio: f64,
        rows: u32,
    ) -> bool {
        let view = View {
            x,
            y,
            zoom,
            size: [width, height],
            ratio,
        };
        match &mut self.painter {
            Painter::Gpu(_) => true,
            Painter::Cpu(painter) => painter.sharpen(&self.plane, &view, rows),
        }
    }

    /// How many pixels the processor's picture is across and down.
    #[wasm_bindgen(js_name = pictureSize)]
    pub fn picture_size(&self) -> Vec<u32> {
        match &self.painter {
            Painter::Cpu(painter) => painter.shown().map_or(Vec::new(), |p| p.view.size.to_vec()),
            Painter::Gpu(_) => Vec::new(),
        }
    }

    /// The processor's picture: red, green, blue and opacity bytes, row by row from the top.
    pub fn pixels(&self) -> Option<js_sys::Uint8ClampedArray> {
        match &self.painter {
            Painter::Cpu(painter) => painter.shown().map(|p| p.bytes().into()),
            Painter::Gpu(_) => None,
        }
    }

    /// The items at a point, best pick first, as places in the drawing's list.
    pub fn at(&mut self, x: f64, y: f64, slop: f64) -> Vec<u32> {
        self.plane.at(x, y, slop)
    }
}
