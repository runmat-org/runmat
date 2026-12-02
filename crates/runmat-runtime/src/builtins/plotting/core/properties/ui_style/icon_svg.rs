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
mod tests {
    use super::render;

    fn pixel(icon: &runmat_plot::plots::figure::UiTableRasterIcon, x: usize, y: usize) -> [u8; 4] {
        let width = icon.size()[0];
        let at = (y * width + x) * 4;
        icon.rgba8()[at..at + 4].try_into().unwrap()
    }

    #[test]
    fn svg_icons_render_at_their_size_within_the_bound() {
        let check = br##"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32"><circle cx="16" cy="16" r="14" fill="#16a34a"/></svg>"##;
        let icon = render(check).unwrap();
        assert_eq!(icon.size(), [32, 32]);
        assert_eq!(pixel(&icon, 16, 16), [0x16, 0xa3, 0x4a, 255]);
        assert_eq!(
            pixel(&icon, 0, 0)[3],
            0,
            "outside the circle stays transparent"
        );

        let wide = br#"<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="500"><rect width="1000" height="500" fill="red"/></svg>"#;
        let icon = render(wide).unwrap();
        assert_eq!(
            icon.size(),
            [128, 64],
            "larger SVGs scale down to the bound"
        );
        assert_eq!(pixel(&icon, 64, 32), [255, 0, 0, 255]);
    }

    #[test]
    fn svg_icon_text_uses_the_ui_font() {
        let text = br##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="28"><rect width="48" height="28" fill="#000000"/><text x="24" y="20" text-anchor="middle" font-family="sans-serif" font-size="16" fill="#ffffff">SVG</text></svg>"##;
        let icon = render(text).unwrap();
        let lit = icon
            .rgba8()
            .chunks_exact(4)
            .filter(|pixel| pixel[0] > 200)
            .count();
        assert!(lit > 20, "the text glyphs are drawn ({lit} light pixels)");
    }

    #[test]
    fn svg_icons_follow_no_file_references_and_reject_malformed_files() {
        let linked = br#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="8" height="8"><image width="8" height="8" xlink:href="/etc/hosts"/></svg>"#;
        let icon = render(linked).unwrap();
        assert!(icon.rgba8().chunks_exact(4).all(|pixel| pixel[3] == 0));
        assert!(render(b"<svg").is_err());
        assert!(render(b"not an svg").is_err());
    }
}
