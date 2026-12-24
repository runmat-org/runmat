use super::coverage::pixel_coverage;
use super::font::{Curve, PlaneFont};
use super::layout::{place, Line, CHARACTER_WIDTH};
use runmat_types::plane::TextAnchor as Anchor;

fn inter() -> PlaneFont {
    PlaneFont::parse(crate::ui_font_data::INTER_REGULAR).expect("the shipped font reads")
}

fn line(text: &str) -> Line<'_> {
    Line {
        text,
        size: 2.0,
        anchor: Anchor::Start,
        rotation: 0.0,
        mirrored: false,
    }
}

/// `outline` scaled to `px` pixels an em, its origin at `at`, seen from pixel (`x`, `y`).
fn seen(outline: &[Curve], px: f32, at: [f32; 2], x: i32, y: i32) -> Vec<Curve> {
    outline
        .iter()
        .map(|c| c.map(|p| [p[0] * px + at[0] - x as f32, p[1] * px + at[1] - y as f32]))
        .collect()
}

/// From 9 to 24 px, a pixel's coverage is the area its letter really covers. The letters as the
/// font draws them, overlaps and all, are the reference.
#[test]
fn coverage_is_the_covered_area() {
    let mut font = inter();
    let raw = ttf_parser::Face::parse(crate::ui_font_data::INTER_REGULAR, 0).expect("font");
    let letters = ('!'..='~').chain('¡'..='ſ').chain("ΩμΔπ°±×÷≤≥–—•→".chars());
    let mut wrong = Vec::new();
    for c in letters.filter(|c| raw.glyph_index(*c).is_some()) {
        let slot = font.slot(c).expect("letter");
        let outline = font.outline(slot).to_vec();
        let drawn = super::font::raw_outline(&raw, c);
        // Level at every size, and turned a quarter and by 30 degrees.
        for (px, turn) in [
            (9.0_f32, 0.0_f32),
            (12.0, 0.0),
            (17.0, 0.0),
            (24.0, 0.0),
            (12.0, 90.0),
            (12.0, 30.0),
        ] {
            let (sin, cos) = turn.to_radians().sin_cos();
            let turned = |curves: &[Curve]| -> Vec<Curve> {
                let point = |p: [f32; 2]| [p[0] * cos - p[1] * sin, p[0] * sin + p[1] * cos];
                curves.iter().map(|c| c.map(point)).collect()
            };
            let (outline, drawn) = (turned(&outline), turned(&drawn));
            let at = [1.3 + px * sin, px * 0.3];
            let mut worst = 0.0_f32;
            let side = (px * 1.5) as i32;
            for y in 0..side {
                let row = covered(&seen(&drawn, px, at, 0, y), side as usize);
                for x in 0..side {
                    let exact = pixel_coverage(seen(&outline, px, at, x, y));
                    worst = worst.max((exact - row[x as usize]).abs());
                }
            }
            if worst >= 0.03 {
                wrong.push(format!("{c} at {px} px turned {turn} by {worst:.3}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join(", "));
}

/// The share of each pixel of the row from 0 to 1 inside the outline, from 64 level lines measured
/// along their length.
fn covered(curves: &[Curve], pixels: usize) -> Vec<f32> {
    const N: usize = 64;
    let mut out = vec![0.0; pixels];
    let mut chords: Vec<[[f32; 2]; 2]> = Vec::new();
    for [a, b, c] in curves {
        let mut from = *a;
        for k in 1..=32 {
            let t = k as f32 / 32.0;
            let s = 1.0 - t;
            let to = [0, 1].map(|i| s * s * a[i] + 2.0 * s * t * b[i] + t * t * c[i]);
            if from[1].min(to[1]) < 1.0 && from[1].max(to[1]) > 0.0 {
                chords.push([from, to]);
            }
            from = to;
        }
    }
    for j in 0..N {
        let y = (j as f32 + 0.5) / N as f32;
        let mut marks: Vec<(f32, i32)> = Vec::new();
        for [from, to] in &chords {
            if (from[1] <= y) != (to[1] <= y) {
                let x = from[0] + (y - from[1]) / (to[1] - from[1]) * (to[0] - from[0]);
                marks.push((x, if to[1] > from[1] { 1 } else { -1 }));
            }
        }
        marks.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut wind = 0;
        for pair in marks.windows(2) {
            wind += pair[0].1;
            if wind != 0 {
                for (x, share) in out.iter_mut().enumerate() {
                    let inside = |v: f32| (v - x as f32).clamp(0.0, 1.0);
                    *share += (inside(pair[1].0) - inside(pair[0].0)) / N as f32;
                }
            }
        }
    }
    out
}

/// The bars of a plus and the two halves of a brace leave one outline, without the parts inside.
#[test]
fn overlapping_pieces_merge() {
    let mut font = inter();
    let raw = ttf_parser::Face::parse(crate::ui_font_data::INTER_REGULAR, 0).expect("font");
    for c in "+#}DK4t".chars() {
        let slot = font.slot(c).expect("letter");
        let area = |curves: &[Curve]| {
            let around = |[a, _, b]: &Curve| (b[1] - a[1]) * (a[0] + b[0]) / 2.0;
            curves.iter().map(around).sum::<f32>().abs()
        };
        assert!(
            area(font.outline(slot)) < area(&super::font::raw_outline(&raw, c)) - 1e-3,
            "{c}"
        );
    }
}

#[test]
fn a_line_with_a_missing_letter_goes_to_the_host() {
    let mut font = inter();
    for text in ["抵抗 10k", "电阻", "저항", "مقاومة"] {
        assert!(place(&mut font, &line(text)).is_none(), "{text}");
    }
    for text in ["R1 10 kΩ", "Αντίσταση", "Резистор", "Widerstand ±5 %"] {
        assert!(place(&mut font, &line(text)).is_some(), "{text}");
    }
}

fn pair(font: &mut PlaneFont, left: char, right: char) -> f32 {
    let [l, r] = [left, right].map(|c| font.slot(c).expect("letter"));
    font.kern(l, r)
}

#[test]
fn close_pairs_kern() {
    let mut font = inter();
    assert!(pair(&mut font, 'A', 'V') < 0.0);
    assert_eq!(pair(&mut font, 'H', 'H'), 0.0);
}

/// Capitals run wider than the layout's character width, so the line condenses to it.
#[test]
fn wide_lines_condense() {
    let mut font = inter();
    let text = "MOUNTING HOLE GND";
    let placed = place(&mut font, &line(text)).expect("letters");
    let last = placed.last().expect("letters");
    let end = last.at[0] + f64::from(font.glyph(last.slot).advance) * last.axes[0];
    let limit = text.len() as f64 * 2.0 * CHARACTER_WIDTH;
    assert!((end - limit).abs() < 1e-6, "{end} against {limit}");
    assert!(last.axes[0] < last.axes[3]);
    let narrow = place(&mut font, &line("illi")).expect("letters");
    assert_eq!(narrow[0].axes, [2.0, 0.0, 0.0, 2.0]);
}

#[test]
fn a_line_turns_and_mirrors_about_its_anchor() {
    let mut font = inter();
    let level = place(&mut font, &line("R1")).expect("letters");
    let turned = place(
        &mut font,
        &Line {
            rotation: 90.0,
            ..line("R1")
        },
    )
    .expect("letters");
    let mirrored = place(
        &mut font,
        &Line {
            mirrored: true,
            ..line("R1")
        },
    )
    .expect("letters");
    assert!((turned[1].at[1] - level[1].at[0]).abs() < 1e-9 && turned[1].at[0].abs() < 1e-9);
    assert!((mirrored[1].at[0] + level[1].at[0]).abs() < 1e-9);
    let ended = place(
        &mut font,
        &Line {
            anchor: Anchor::End,
            ..line("R1")
        },
    )
    .expect("letters");
    let centered = place(
        &mut font,
        &Line {
            anchor: Anchor::Middle,
            ..line("R1")
        },
    )
    .expect("letters");
    assert!((ended[0].at[0] - 2.0 * centered[0].at[0]).abs() < 1e-9);
}
