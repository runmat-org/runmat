//! SVG Icon files rendered to the same bounded raster icon as PNG, JPEG and
//! GIF files.
//!
//! The SVG is drawn at its own size, scaled down to the renderer bound when it
//! is larger. Text inside the SVG uses the UI font (Inter) for every family,
//! so it lays out the same on every host. An SVG may embed images as `data:`
//! URLs; references to other files are not followed, so an Icon reads only the
//! one file the workspace selected.

use std::sync::{Arc, OnceLock};

use resvg::{tiny_skia, usvg};
use runmat_plot::plots::figure::UiTableRasterIcon;

use super::icon_file::{bounded_size, fit_to_renderer_bound};
use crate::builtins::plotting::plotting_error_with_source;
use crate::BuiltinResult;

const UI_FAMILY: &str = "Inter";

fn fonts() -> Arc<usvg::fontdb::Database> {
    static FONTS: OnceLock<Arc<usvg::fontdb::Database>> = OnceLock::new();
    FONTS
        .get_or_init(|| {
            let mut fonts = usvg::fontdb::Database::new();
            for face in runmat_plot::ui_font_data::faces() {
                fonts.load_font_data(face.to_vec());
            }
            fonts.set_serif_family(UI_FAMILY);
            fonts.set_sans_serif_family(UI_FAMILY);
            fonts.set_cursive_family(UI_FAMILY);
            fonts.set_fantasy_family(UI_FAMILY);
            fonts.set_monospace_family(UI_FAMILY);
            Arc::new(fonts)
        })
        .clone()
}

fn options() -> usvg::Options<'static> {
    usvg::Options {
        resources_dir: None,
        font_family: UI_FAMILY.to_string(),
        fontdb: fonts(),
        image_href_resolver: usvg::ImageHrefResolver {
            resolve_data: usvg::ImageHrefResolver::default_data_resolver(),
            resolve_string: Box::new(|_, _| None),
        },
        ..usvg::Options::default()
    }
}

/// Render one SVG file's bytes to straight-alpha RGBA within the renderer
/// bound.
pub(super) fn render(bytes: &[u8]) -> BuiltinResult<UiTableRasterIcon> {
    let svg_error = |source| {
        plotting_error_with_source(
            "addStyle",
            "addStyle: could not read the SVG Icon file",
            source,
        )
    };
    let tree = usvg::Tree::from_data(bytes, &options()).map_err(svg_error)?;
    let size = tree.size();
    let (width, height) = bounded_size(f64::from(size.width()), f64::from(size.height()));
    let mut pixmap = tiny_skia::Pixmap::new(width, height).ok_or_else(|| {
        crate::builtins::plotting::plotting_error(
            "addStyle",
            "addStyle: the SVG Icon file has no drawable size",
        )
    })?;
    let transform = tiny_skia::Transform::from_scale(
        width as f32 / size.width(),
        height as f32 / size.height(),
    );
    resvg::render(&tree, transform, &mut pixmap.as_mut());
    let mut rgba = Vec::with_capacity(pixmap.pixels().len() * 4);
    for pixel in pixmap.pixels() {
        let color = pixel.demultiply();
        rgba.extend_from_slice(&[color.red(), color.green(), color.blue(), color.alpha()]);
    }
    let image = image::RgbaImage::from_raw(width, height, rgba).ok_or_else(|| {
        crate::builtins::plotting::plotting_error(
            "addStyle",
            "addStyle: the SVG Icon file has no drawable size",
        )
    })?;
    fit_to_renderer_bound(image)
}

#[cfg(test)]
#[path = "icon_svg_tests.rs"]
mod tests;
