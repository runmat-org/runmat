//! The squares a drawing is cut into, so a view draws only what is near it and an edit makes only
//! what is near the change again.
//!
//! A square's side is a power of two in millimeters and its corners are multiples of its side, so an
//! edit that moves the drawing's edge leaves the squares where they are.

use super::frame::Place;
use super::pick::item_box;
use runmat_types::plane::{Bounds, Item, Shape};
use std::collections::HashMap;

/// The smallest squares: at least half this many, and at most this many, along the drawing's longer side.
const ALONG: f64 = 32.0;

/// The number of the place that shapes given in device pixels are measured from.
pub const SCREEN: u32 = 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Tile {
    /// Its side is two to this power, in millimeters.
    size: i32,
    y: i32,
    x: i32,
}

/// The power of two that is `length` or the next above it.
fn power(length: f64) -> i32 {
    length.clamp(1e-6, 1e12).log2().ceil() as i32
}

impl Tile {
    fn side(&self) -> f64 {
        f64::from(self.size).exp2()
    }

    /// Its middle, which its shapes are measured from.
    pub fn origin(&self) -> [f64; 2] {
        [self.x, self.y].map(|v| (f64::from(v) + 0.5) * self.side())
    }

    /// Whether its shapes can show in the window: they reach up to half its side past it.
    pub fn seen(&self, [x0, y0, x1, y1]: [f64; 4]) -> bool {
        let ([x, y], side) = (self.origin(), self.side());
        x + side >= x0 && x - side <= x1 && y + side >= y0 && y - side <= y1
    }
}

/// Which tile each shape goes in, and the numbers the shapes know their tiles by.
#[derive(Default)]
pub struct Tiles {
    /// The size of the smallest tiles.
    least: i32,
    numbers: HashMap<Tile, u32>,
    /// By number less one: the tile, and how many hold it.
    held: Vec<(Tile, u32)>,
    free: Vec<u32>,
}

impl Tiles {
    pub fn new(least: i32) -> Self {
        Self {
            least,
            ..Self::default()
        }
    }

    /// The size of the smallest tiles for a drawing with these bounds.
    pub fn least(b: &Bounds) -> i32 {
        power((b.max_x - b.min_x).max(b.max_y - b.min_y) / ALONG)
    }

    pub fn is(&self, least: i32) -> bool {
        self.least == least
    }

    /// The tile the box's middle is in, of the smallest tiles as large as the box.
    pub fn of(&self, [x0, y0, x1, y1]: [f64; 4]) -> Tile {
        let size = power((x1 - x0).max(y1 - y0)).max(self.least);
        let side = f64::from(size).exp2();
        let at = |low: f64, high: f64| ((low + high) / 2.0 / side).floor() as i32;
        Tile {
            size,
            y: at(y0, y1),
            x: at(x0, x1),
        }
    }

    /// Whether a tile is larger than the smallest.
    pub fn large(&self, tile: &Tile) -> bool {
        tile.size > self.least
    }

    /// The tile's number, which stays its own until it is let go as often as it was held.
    pub fn hold(&mut self, tile: Tile) -> u32 {
        if let Some(number) = self.numbers.get(&tile) {
            self.held[*number as usize - 1].1 += 1;
            return *number;
        }
        let number = self.free.pop().unwrap_or(self.held.len() as u32 + 1);
        match self.held.get_mut(number as usize - 1) {
            Some(held) => *held = (tile, 1),
            None => self.held.push((tile, 1)),
        }
        self.numbers.insert(tile, number);
        number
    }

    pub fn release(&mut self, number: u32) {
        let (tile, holders) = &mut self.held[number as usize - 1];
        *holders -= 1;
        if *holders == 0 {
            self.numbers.remove(tile);
            self.free.push(number);
        }
    }

    /// Every number's place on a view that has the drawing's zero at `zero`.
    pub fn places(&self, zero: [f64; 2], scale: f64) -> Vec<Place> {
        let screen = Place {
            at: [0.0; 2],
            scale: 1.0,
            up: -1.0,
        };
        let tiles = self.held.iter().map(|(tile, _)| {
            let at = tile.origin();
            Place {
                at: [
                    (zero[0] + at[0] * scale) as f32,
                    (zero[1] - at[1] * scale) as f32,
                ],
                scale: scale as f32,
                up: 1.0,
            }
        });
        std::iter::once(screen).chain(tiles).collect()
    }
}

/// The box an item's ink stays in. Text can be turned, so its box goes the whole line around its anchor.
pub fn reach(item: &Item) -> [f64; 4] {
    match &item.shape {
        Shape::Text(t) => {
            let r = (t.text.chars().count() + 1) as f64 * t.size;
            [t.x - r, t.y - r, t.x + r, t.y + r]
        }
        _ => item_box(item),
    }
}
