//! Texture leases for prepared table and button icon images in the shared
//! overlay.

use crate::plots::figure::{UiTableIcon, UiTablePresentation, UiTableRasterIcon};
use crate::plots::Figure;
use egui::epaint::{mutex::RwLock, TextureManager};
use egui::{ColorImage, Context, TextureHandle, TextureId, TextureOptions};
use std::sync::{Arc, Weak};

#[derive(Default)]
pub(super) struct TableIconTextures {
    manager: Weak<RwLock<TextureManager>>,
    entries: Vec<(Arc<UiTableRasterIcon>, TextureHandle)>,
}

impl TableIconTextures {
    pub(super) fn prepare(&mut self, ctx: &Context, figure: Option<&Figure>) {
        const MAX_IMAGES: usize = UiTablePresentation::MAX_COMPONENTS
            * UiTablePresentation::MAX_STYLE_LAYERS
            + crate::plots::app_control::MAX_APP_CONTROLS_PER_FIGURE;
        let manager = ctx.tex_manager();
        let owner = Arc::downgrade(&manager);
        if !Weak::ptr_eq(&self.manager, &owner) {
            self.entries.clear();
            self.manager = owner;
        }

        let max_side = ctx.input(|input| input.max_texture_side);
        let button_icons = figure
            .into_iter()
            .flat_map(|figure| figure.app_control_frames())
            .filter_map(|frame| match &frame.icon {
                Some(UiTableIcon::Raster(image)) => Some(image),
                _ => None,
            });
        let images = figure
            .into_iter()
            .flat_map(|figure| figure.ui_tables())
            .flat_map(UiTablePresentation::raster_icons)
            .chain(button_icons)
            .filter(|image| image.size().into_iter().all(|side| side <= max_side))
            .take(MAX_IMAGES)
            .collect::<Vec<_>>();
        self.entries
            .retain(|(image, _)| images.iter().any(|selected| Arc::ptr_eq(selected, image)));
        for image in images {
            if self.find(image).is_none() {
                let texture = ctx.load_texture(
                    "RunMat table icon",
                    ColorImage::from_rgba_unmultiplied(image.size(), image.rgba8()),
                    TextureOptions::LINEAR,
                );
                self.entries.push((Arc::clone(image), texture));
            }
        }
    }

    pub(super) fn texture(
        &self,
        ctx: &Context,
        image: &Arc<UiTableRasterIcon>,
    ) -> Option<TextureId> {
        if !Weak::ptr_eq(&self.manager, &Arc::downgrade(&ctx.tex_manager())) {
            return None;
        }
        self.find(image)
    }

    fn find(&self, image: &Arc<UiTableRasterIcon>) -> Option<TextureId> {
        self.entries
            .iter()
            .find(|(selected, _)| Arc::ptr_eq(selected, image))
            .map(|(_, texture)| texture.id())
    }
}
