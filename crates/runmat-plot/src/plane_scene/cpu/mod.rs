//! Draws on the processor, for a machine with no usable graphics card (`cpu_reference`).
//!
//! It paints the same draws from the same shapes. A whole view takes too long to paint for every
//! frame of a drag, so while the view moves the last picture slides and scales with it and only what
//! comes into view is painted ([`CpuPainter::moving`]). Once it stops, the host has it painted sharp
//! a few rows at a time ([`CpuPainter::sharpen`]).

mod outline;
mod sheet;
mod slide;

use super::frame::{Source, View};
use super::plane::Plane;
use outline::Outlines;
use sheet::Sheet;

/// A painted view.
#[derive(Clone, Debug)]
pub struct Picture {
    /// What the pixels show, to the exact place each was painted for.
    pub view: View,
    pixels: Vec<u32>,
}

impl Picture {
    fn new(view: View) -> Self {
        let [w, h] = view.size.map(|v| v as usize);
        Self {
            view,
            pixels: vec![0; w * h],
        }
    }

    /// Red, green, blue and opacity bytes, row by row from the top.
    pub fn bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.pixels)
    }
}

/// Paints a plane and keeps the last picture of it.
#[derive(Default)]
pub struct CpuPainter {
    sheet: Sheet,
    drawing: Outlines,
    raised: Outlines,
    shown: Option<Picture>,
    /// The sharp picture in the making and how many of its rows are painted.
    next: Option<(Picture, u32)>,
}

impl CpuPainter {
    /// Takes the drawing's shapes after an edit.
    pub fn take_drawing(&mut self, plane: &Plane) {
        let batches = plane.drawing.batches().map(|(_, batch, _)| batch);
        self.drawing.follow(&plane.drawing.buffers, batches);
        self.take_raised(plane);
    }

    /// Takes the shapes drawn over the rest after a change of what is shown.
    pub fn take_raised(&mut self, plane: &Plane) {
        self.raised
            .follow(&plane.raised_buffers, plane.raised_batches());
        self.next = None;
    }

    /// Leaves an unfinished sharp picture, which something new belongs in.
    pub fn restart(&mut self) {
        self.next = None;
    }

    /// The last picture finished.
    pub fn shown(&self) -> Option<&Picture> {
        self.shown.as_ref()
    }

    /// Paints the whole view at once.
    pub fn paint(&mut self, plane: &Plane, view: &View) -> &Picture {
        self.next = None;
        while !self.sharpen(plane, view, view.size[1]) {}
        self.shown.as_ref().expect("a finished picture is shown")
    }

    /// Paints the next `rows` rows of the view sharp. True when that finished it: it is then the
    /// picture [`Self::shown`] gives.
    pub fn sharpen(&mut self, plane: &Plane, view: &View, rows: u32) -> bool {
        let begun = self.next.take().filter(|(p, _)| p.view == *view);
        let (mut picture, done) = begun.unwrap_or_else(|| (Picture::new(*view), 0));
        let [w, h] = view.size;
        let end = (done + rows.max(1)).min(h);
        self.part(plane, &mut picture, [0, done, w, end]);
        if end < h {
            self.next = Some((picture, end));
            return false;
        }
        self.shown = Some(picture);
        true
    }

    /// The view on its way: the last picture moved to it at one pixel to a point, with what that
    /// leaves empty painted.
    pub fn moving(&mut self, plane: &Plane, view: &View) -> &Picture {
        self.next = None;
        let rough = View {
            size: view
                .size
                .map(|v| ((f64::from(v) / view.ratio).round() as u32).max(1)),
            ratio: 1.0,
            ..*view
        };
        let (mut picture, [x0, y0, x1, y1]) = match self.shown.take() {
            Some(last) => slide::slide(&last, &rough),
            None => (Picture::new(rough), [0; 4]),
        };
        let [w, h] = rough.size;
        for empty in [
            [0, 0, w, y0],
            [0, y1, w, h],
            [0, y0, x0, y1],
            [x1, y0, w, y1],
        ] {
            self.part(plane, &mut picture, empty);
        }
        self.shown.insert(picture)
    }

    /// Paints the part of a picture between left, top, right and bottom.
    fn part(&mut self, plane: &Plane, picture: &mut Picture, [x0, y0, x1, y1]: [u32; 4]) {
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let view = picture.view.part([x0, y0, x1, y1]);
        let frame = plane.frame(&view);
        let [w, h] = view.size.map(|v| v as usize);
        let at = [x0 as usize, y0 as usize];
        let wide = picture.view.size[0] as usize;
        let back = sheet::packed(frame.background);
        for row in picture.pixels[at[1] * wide..][..h * wide].chunks_exact_mut(wide) {
            row[at[0]..at[0] + w].fill(back);
        }
        self.sheet.fit([w, h]);
        for draw in &frame.draws {
            if let Some((text, placed)) = &draw.picture {
                if let Some(hosted) = plane.pictures.get(text) {
                    let out = (&mut picture.pixels[..], at, wide);
                    sheet::ink(out, [w, h], hosted, placed, draw.color);
                }
                continue;
            }
            let shapes = match draw.source {
                Source::Raised => (&plane.raised_buffers, &self.raised),
                _ => (&plane.drawing.buffers, &self.drawing),
            };
            self.sheet.shapes(plane, shapes, &frame, draw);
            let out = (&mut picture.pixels[..], at, wide);
            self.sheet.pour(out, draw, frame.hatch);
        }
    }
}
