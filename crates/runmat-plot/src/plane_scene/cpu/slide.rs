//! Moves a picture to another view of the same drawing.

use super::sheet::blend;
use super::Picture;
use crate::plane_scene::frame::View;

/// The picture as `to` shows it, and which part of that (left, top, right, bottom) it fills. A view
/// moved without a change of size moves by whole pixels, so the picture stays as sharp as it was;
/// the result says which view it shows exactly.
pub(super) fn slide(last: &Picture, to: &View) -> (Picture, [u32; 4]) {
    let from = &last.view;
    let grown = from.scale() / to.scale();
    let (at, was) = (to.zero(), from.zero());
    let mut view = *to;
    let mut starts = [0.0; 2];
    for k in 0..2 {
        // Where the new picture's first pixel is in the last one.
        starts[k] = (0.5 - at[k]) * grown + was[k] - 0.5;
    }
    let level = (grown - 1.0).abs() < 1e-9;
    if level {
        starts = starts.map(f64::round);
        view.x = (starts[0] - was[0]) / to.scale();
        view.y = (was[1] - starts[1]) / to.scale();
    }
    let mut out = Picture::new(view);
    let steps = [0, 1].map(|k| Steps::new(starts[k], grown, from.size[k], view.size[k]));
    let [across, down] = &steps;
    let filled = [across.first, down.first, across.last, down.last];
    if across.first >= across.last || down.first >= down.last {
        return (out, [0; 4]);
    }
    let (wide, w) = (from.size[0] as usize, view.size[0] as usize);
    let (x0, x1) = (across.first as usize, across.last as usize);
    let source = |row: usize| &last.pixels[row * wide..][..wide];
    if level {
        for y in down.first as usize..down.last as usize {
            let start = across.at[x0].0 as usize;
            let row = &source(down.at[y].0 as usize)[start..start + x1 - x0];
            out.pixels[y * w + x0..y * w + x1].copy_from_slice(row);
        }
        return (out, filled);
    }
    // Two rows of the last picture, already stretched across, that the next row lies between.
    let mut held = [(usize::MAX, vec![0; w]), (usize::MAX, vec![0; w])];
    let stretch = |row: usize, into: &mut (usize, Vec<u32>)| {
        let row_pixels = source(row);
        for (pixel, (i, share)) in into.1[x0..x1].iter_mut().zip(&across.at[x0..x1]) {
            let i = *i as usize;
            *pixel = blend(row_pixels[i], row_pixels[(i + 1).min(wide - 1)], *share);
        }
        into.0 = row;
    };
    for y in down.first as usize..down.last as usize {
        let (row, share) = down.at[y];
        let (row, under) = (
            row as usize,
            (row as usize + 1).min(from.size[1] as usize - 1),
        );
        if held[0].0 != row {
            held.swap(0, 1);
        }
        for (k, want) in [row, under].into_iter().enumerate() {
            if held[k].0 != want {
                stretch(want, &mut held[k]);
            }
        }
        let pixels = &mut out.pixels[y * w + x0..y * w + x1];
        for (pixel, (a, b)) in pixels
            .iter_mut()
            .zip(held[0].1[x0..x1].iter().zip(&held[1].1[x0..x1]))
        {
            *pixel = blend(*a, *b, share);
        }
    }
    (out, filled)
}

/// Along one side of the new picture: each pixel's place in the last one, as the pixel before it and
/// how far on to the next in 256ths.
struct Steps {
    at: Vec<(u32, u32)>,
    /// The first pixel the last picture reaches, and the one past the last.
    first: u32,
    last: u32,
}

impl Steps {
    fn new(start: f64, step: f64, held: u32, size: u32) -> Self {
        let end = f64::from(held) - 1.0;
        let place = |i: u32| start + f64::from(i) * step;
        let reached = |i: &u32| (0.0..=end).contains(&place(*i));
        let first = (0..size).find(reached).unwrap_or(size);
        let last = (first..size).rev().find(reached).map_or(first, |i| i + 1);
        let at = (0..size).map(|i| {
            let p = place(i).clamp(0.0, end);
            (p as u32, (p.fract() * 256.0) as u32)
        });
        Self {
            at: at.collect(),
            first,
            last,
        }
    }
}
