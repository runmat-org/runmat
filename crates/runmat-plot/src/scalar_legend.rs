//! Size and place of a geometry scene's scalar legend (its color-bar panel). The overlay that
//! draws the legend and the poster renderers that keep the result clear of it share this one
//! layout.

use crate::geometry_scene::{GeometrySceneScalarLegend, ScalarColorScale, ScalarRangeSource};

impl GeometrySceneScalarLegend {
    /// A legend from `minimum` to `maximum` of the field's extremes, with no limit or note.
    pub fn of_data(label: String, unit: String, minimum: f64, maximum: f64) -> Self {
        Self {
            label,
            unit,
            minimum,
            maximum,
            limit: None,
            note: None,
            range_source: ScalarRangeSource::Data,
            below: None,
            above: None,
            precision: None,
            scale: ScalarColorScale::Sequential,
        }
    }

    /// Where zero falls along the bar of a signed quantity whose range has values on both sides
    /// of it, 0 at the left end and 1 at the right.
    pub fn zero_position(&self) -> Option<f64> {
        (self.scale == ScalarColorScale::Diverging && self.minimum < 0.0 && self.maximum > 0.0)
            .then(|| -self.minimum / (self.maximum - self.minimum))
    }

    /// How the legend's numbers are written: the study's significant digits, else the
    /// precision its range needs.
    pub fn number_precision(&self) -> crate::legend_text::LegendPrecision {
        use crate::legend_text::LegendPrecision;
        match self.precision {
            Some(digits) => LegendPrecision::significant(self.minimum, self.maximum, digits),
            None => LegendPrecision::for_range(self.minimum, self.maximum),
        }
    }

    /// The overflow lines of a fixed range the field leaves (the highest first), such as
    /// "▲ 14.2 MPa above the range".
    pub fn overflow_lines(&self) -> Vec<String> {
        let precision = self.number_precision();
        [(self.above, true), (self.below, false)]
            .into_iter()
            .filter_map(|(value, above)| {
                value.map(|value| {
                    crate::legend_text::overflow_line(value, &self.unit, above, precision)
                })
            })
            .collect()
    }

    /// Text lines under the range: one per overflow and one for the note.
    pub fn note_lines(&self) -> usize {
        usize::from(self.above.is_some())
            + usize::from(self.below.is_some())
            + usize::from(self.note.is_some())
    }

    /// The note as the legend draws it on a plot `plot_width` points wide at `font_scale`:
    /// wrapped to the panel's width, one string per line. Empty without a note.
    pub fn note_rows(&self, plot_width: f32, font_scale: f32) -> Vec<String> {
        let panel = ScalarLegendPanel::for_plot(plot_width, font_scale, 0);
        self.note
            .as_deref()
            .map(|note| wrap_note(note, panel.width, panel.label_points))
            .unwrap_or_default()
    }

    /// The range's two ends as the legend prints them, lowest first.
    pub fn range_ends(&self) -> [String; 2] {
        let precision = self.number_precision();
        [self.minimum, self.maximum]
            .map(|end| crate::legend_text::with_unit(precision.format(end), &self.unit))
    }

    /// Whether the two ends don't fit side by side under the bar on a plot `plot_width` points
    /// wide at `font_scale`: the highest is then drawn on a line of its own. `text_width` is the
    /// drawn width of a text at a size in points.
    pub fn stacks_range_ends(
        &self,
        plot_width: f32,
        font_scale: f32,
        text_width: &dyn Fn(&str, f32) -> f32,
    ) -> bool {
        let panel = ScalarLegendPanel::for_plot(plot_width, font_scale, 0);
        let [lowest, highest] = self
            .range_ends()
            .map(|end| text_width(&end, panel.label_points));
        lowest + highest + RANGE_GAP_EM * panel.label_points > panel.width
    }

    /// Text lines under the range's first line on a plot `plot_width` points wide at
    /// `font_scale`: the highest end when it has its own line, one per overflow and the note's
    /// wrapped lines. `text_width` is as for [`Self::stacks_range_ends`].
    pub fn lines_under_range(
        &self,
        plot_width: f32,
        font_scale: f32,
        text_width: &dyn Fn(&str, f32) -> f32,
    ) -> usize {
        usize::from(self.stacks_range_ends(plot_width, font_scale, text_width))
            + usize::from(self.above.is_some())
            + usize::from(self.below.is_some())
            + self.note_rows(plot_width, font_scale).len()
    }

    /// The label as the legend draws it on a plot `plot_width` points wide at `font_scale`: one
    /// line when it fits between the plot's edges, else two, broken before its "amplitude", at a
    /// " · " or after a comma. A line that is still too wide loses its middle, so the quantity's
    /// name keeps its end and a frequency stays whole. `text_width` is as for
    /// [`Self::stacks_range_ends`].
    pub fn title_rows(
        &self,
        plot_width: f32,
        font_scale: f32,
        text_width: &dyn Fn(&str, f32) -> f32,
    ) -> Vec<String> {
        let panel = ScalarLegendPanel::for_plot(plot_width, font_scale, 0);
        let width = (plot_width - panel.pad).max(0.0);
        let fits = |text: &str| text_width(text, panel.label_points) <= width;
        if fits(&self.label) {
            return vec![self.label.clone()];
        }
        let breaks: Vec<(&str, &str)> = self
            .label
            .match_indices(" amplitude")
            .map(|(at, _)| (&self.label[..at], &self.label[at + 1..]))
            .chain(
                self.label
                    .match_indices(TITLE_SEPARATOR)
                    .map(|(at, _)| (&self.label[..at], &self.label[at + TITLE_SEPARATOR.len()..])),
            )
            .chain(
                self.label
                    .match_indices(", ")
                    .map(|(at, _)| (&self.label[..=at], &self.label[at + 2..])),
            )
            .collect();
        let chosen = breaks
            .iter()
            .find(|(first, second)| fits(first) && fits(second))
            .or(breaks.first());
        match chosen {
            Some((first, second)) => vec![
                shorten_in_the_middle(first, &fits),
                shorten_in_the_middle(second, &fits),
            ],
            None => vec![shorten_in_the_middle(&self.label, &fits)],
        }
    }

    /// Lines the legend takes beyond its smallest layout (one title line, the bar and the range):
    /// a second title line and the lines under the range.
    pub fn extra_lines(
        &self,
        plot_width: f32,
        font_scale: f32,
        text_width: &dyn Fn(&str, f32) -> f32,
    ) -> usize {
        self.title_rows(plot_width, font_scale, text_width).len() - 1
            + self.lines_under_range(plot_width, font_scale, text_width)
    }
}

/// Separates the parts of a legend's title: the quantity, the frequency or the time.
const TITLE_SEPARATOR: &str = " · ";

/// `text`, or its start and end around "…" when it doesn't fit.
fn shorten_in_the_middle(text: &str, fits: &dyn Fn(&str) -> bool) -> String {
    if fits(text) {
        return text.to_owned();
    }
    let characters: Vec<char> = text.chars().collect();
    (0..characters.len())
        .rev()
        .map(|kept| {
            let start: String = characters[..kept / 2].iter().collect();
            let end: String = characters[characters.len() - (kept - kept / 2)..]
                .iter()
                .collect();
            format!("{start}…{end}")
        })
        .find(|shortened| fits(shortened))
        .unwrap_or_else(|| "…".to_owned())
}

/// Drawn width of a line of legend text, `points` high, in an image exported at
/// `pixels_per_point`: glyphs are placed on whole pixels, so the width depends on the density.
#[cfg(feature = "egui-overlay")]
pub fn exported_text_width(text: &str, points: f32, pixels_per_point: f32) -> f32 {
    crate::overlay::ui_font::plot_text_width(text, points, pixels_per_point)
}

/// The color of a signed `value` on a bar from `minimum` to `maximum`: blue below zero, neutral
/// gray at zero and red above it. The strength is the share of the larger end's size, so equal
/// amounts above and below zero are equally strong. Values outside the bar take its end colors.
pub fn diverging_color(value: f64, minimum: f64, maximum: f64) -> [f32; 3] {
    const NEUTRAL: [f32; 3] = [0.86, 0.86, 0.86];
    const BELOW: [[f32; 3]; 2] = [[0.36, 0.58, 0.92], [0.10, 0.20, 0.72]];
    const ABOVE: [[f32; 3]; 2] = [[0.95, 0.55, 0.38], [0.76, 0.06, 0.12]];
    let peak = minimum.abs().max(maximum.abs());
    if peak <= 0.0 {
        return NEUTRAL;
    }
    let share = (value.max(minimum).min(maximum) / peak).clamp(-1.0, 1.0) as f32;
    let [middle, end] = if share < 0.0 { BELOW } else { ABOVE };
    let (from, to, amount) = match share.abs() * 2.0 {
        first if first <= 1.0 => (NEUTRAL, middle, first),
        second => (middle, end, second - 1.0),
    };
    std::array::from_fn(|channel| from[channel] + (to[channel] - from[channel]) * amount)
}

/// `note` broken at spaces into lines no wider than `width` points in text `text_points` high.
/// Widths are estimated at the widest average glyph of the proportional font (0.6 em), so a
/// line never runs past the panel; a word longer than a line keeps a line of its own.
pub fn wrap_note(note: &str, width: f32, text_points: f32) -> Vec<String> {
    let per_line = ((width / (0.6 * text_points.max(1.0))).floor() as usize).max(1);
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in note.split_whitespace() {
        let fits = line.chars().count() + 1 + word.chars().count() <= per_line;
        if !line.is_empty() && !fits {
            lines.push(std::mem::take(&mut line));
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

/// Gap kept free between two range ends that stand side by side, in em.
const RANGE_GAP_EM: f32 = 0.5;

/// Size of the legend's label and range values, in points, before the overlay's font scale.
pub const LABEL_POINTS: f32 = 11.0;

/// The font scale the image exporter draws its overlay at.
pub const EXPORT_FONT_SCALE: f32 = 1.25;

/// The legend panel in the top-right corner of a plot, in points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarLegendPanel {
    /// Gap between the plot's top and right edges and the panel.
    pub pad: f32,
    pub width: f32,
    pub height: f32,
    /// The panel's background reaches this far past the panel on every side.
    pub halo: f32,
    /// Top of the color bar below the top of the panel.
    pub bar_offset: f32,
    pub bar_height: f32,
    /// Size of the label and of the range values.
    pub label_points: f32,
    /// Height of the text lines under the range: the overflow lines of a fixed range and the
    /// note, each one line.
    pub note_height: f32,
}

impl ScalarLegendPanel {
    /// One text line under the range, in points before the font scale.
    pub const LINE_POINTS: f32 = 16.0;

    /// The panel for a plot `plot_width` points wide drawn at `font_scale`, with `note_lines`
    /// text lines under the range ([`GeometrySceneScalarLegend::note_lines`]).
    ///
    /// [`GeometrySceneScalarLegend::note_lines`]: GeometrySceneScalarLegend::note_lines
    pub fn for_plot(plot_width: f32, font_scale: f32, note_lines: usize) -> Self {
        let scale = font_scale.max(0.75);
        let note_height = Self::LINE_POINTS * scale * note_lines as f32;
        Self {
            pad: 12.0 * scale,
            width: (plot_width * 0.34).clamp(190.0, 300.0),
            height: 56.0 * scale + note_height,
            halo: 6.0 * scale,
            bar_offset: 23.0 * scale,
            bar_height: 7.0 * scale,
            label_points: LABEL_POINTS * scale,
            note_height,
        }
    }
}

/// What the legend covers of an exported image whose plot fills the image (a geometry scene
/// without a title).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LegendFootprint {
    /// Height of the label text, in pixels.
    pub label_px: f32,
    /// Share of the image width covered from its right edge, background included.
    pub width_share: f32,
    /// Share of the image height covered from its top edge, background included.
    pub height_share: f32,
}

/// The legend's footprint in an exported `width_px` × `height_px` image drawn at
/// `pixels_per_point`, with `note_lines` text lines under the range.
pub fn exported_footprint(
    width_px: u32,
    height_px: u32,
    pixels_per_point: f32,
    note_lines: usize,
) -> LegendFootprint {
    // The exporter lays its overlay out in points of this size.
    let ppp = pixels_per_point.max(0.5);
    let (width, height) = (width_px.max(1) as f32, height_px.max(1) as f32);
    let panel = ScalarLegendPanel::for_plot(width / ppp, EXPORT_FONT_SCALE, note_lines);
    LegendFootprint {
        label_px: panel.label_points * ppp,
        width_share: ((panel.pad + panel.width + panel.halo) * ppp / width).min(1.0),
        height_share: ((panel.pad + panel.height + panel.halo) * ppp / height).min(1.0),
    }
}

/// The pixels per point at which an exported legend's labels are `label_px` pixels tall.
pub fn export_pixels_per_point_for_label(label_px: f32) -> f32 {
    label_px / (LABEL_POINTS * EXPORT_FONT_SCALE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_footprint_follows_the_pixels_per_point() {
        let ppp = export_pixels_per_point_for_label(18.75);
        let footprint = exported_footprint(1200, 750, ppp, 0);
        assert!((footprint.label_px - 18.75).abs() < 1e-4);
        // A 1200 px poster at that density is 880 points wide: the panel is at its widest.
        let panel = ScalarLegendPanel::for_plot(1200.0 / ppp, EXPORT_FONT_SCALE, 0);
        assert_eq!(panel.width, 0.34 * 1200.0 / ppp);
        assert!(footprint.width_share > 0.3 && footprint.width_share < 0.45);
        assert!(footprint.height_share > 0.1 && footprint.height_share < 0.25);
        let noted = exported_footprint(1200, 750, ppp, 1);
        assert!(noted.height_share > footprint.height_share);
        assert_eq!(noted.width_share, footprint.width_share);
        // A fixed range that the result leaves on both sides adds two lines above the note.
        let overflowing = exported_footprint(1200, 750, ppp, 3);
        assert!(overflowing.height_share > noted.height_share);
    }
}

#[cfg(test)]
mod note_wrap_tests {
    use super::*;

    /// At a large text scale the note wraps to the panel's width instead of running left over
    /// the plot, and the panel grows by the extra lines.
    #[test]
    fn a_long_note_wraps_to_the_panel_width_at_large_text_scales() {
        let mut legend =
            GeometrySceneScalarLegend::of_data("Displacement".into(), "mm".into(), 0.0, 1.0);
        legend.note = Some(
            "Assessment: peak displacement 0.84 mm is within the 1 mm limit at the load case"
                .into(),
        );
        for scale in [1.0_f32, 1.3, 1.6, 2.0] {
            let panel = ScalarLegendPanel::for_plot(960.0, scale, 0);
            let rows = legend.note_rows(960.0, scale);
            assert!(!rows.is_empty());
            for row in &rows {
                let estimate = row.chars().count() as f32 * 0.6 * panel.label_points;
                assert!(
                    estimate <= panel.width + 1e-3,
                    "{scale}: `{row}` is {estimate} of {}",
                    panel.width
                );
            }
            assert_eq!(rows.join(" "), legend.note.clone().unwrap());
            assert_eq!(
                legend.lines_under_range(960.0, scale, &|_, _| 0.0),
                rows.len()
            );
        }
        assert!(legend.note_rows(960.0, 1.6).len() > legend.note_rows(960.0, 1.0).len());
    }
}

#[cfg(all(test, feature = "egui-overlay"))]
mod title_tests {
    use super::*;

    fn rows(label: &str, plot_width: f32) -> Vec<String> {
        let width = |text: &str, points: f32| exported_text_width(text, points, 2.0);
        let legend = GeometrySceneScalarLegend::of_data(label.into(), "m".into(), 0.0, 4.4e-4);
        let rows = legend.title_rows(plot_width, 1.0, &width);
        let panel = ScalarLegendPanel::for_plot(plot_width, 1.0, 0);
        for row in &rows {
            assert!(
                width(row, panel.label_points) <= plot_width - panel.pad,
                "{row}"
            );
        }
        assert_eq!(
            legend.extra_lines(plot_width, 1.0, &width),
            rows.len() - 1,
            "{label}"
        );
        rows
    }

    #[test]
    fn a_title_that_fits_keeps_its_line() {
        let title = "structural.displacement amplitude · 80.00 Hz";
        assert_eq!(rows(title, 480.0), [title]);
        assert_eq!(
            rows("Displacement magnitude", 212.0),
            ["Displacement magnitude"]
        );
    }

    #[test]
    fn a_wide_title_breaks_between_its_parts() {
        assert_eq!(
            rows("structural.displacement amplitude · 80.00 Hz", 212.0),
            ["structural.displacement", "amplitude · 80.00 Hz"]
        );
        assert_eq!(
            rows("structural.velocity magnitude · 0.006000 s", 212.0),
            ["structural.velocity magnitude", "0.006000 s"]
        );
        assert_eq!(
            rows("Peak von Mises stress, nodal average", 160.0),
            ["Peak von Mises stress,", "nodal average"]
        );
    }

    #[test]
    fn a_part_wider_than_the_plot_loses_its_middle_and_the_frequency_stays() {
        let shown = rows(
            "structural.integration_point_displacement_of_the_support amplitude · 80.00 Hz",
            212.0,
        );
        assert_eq!(shown.len(), 2);
        assert!(shown[0].starts_with("structural.") && shown[0].ends_with("_support"));
        assert!(shown[0].contains('…'));
        assert_eq!(shown[1], "amplitude · 80.00 Hz");
        let single = rows(
            "structural.integration_point_displacement_of_the_support",
            212.0,
        );
        assert_eq!(single.len(), 1);
        assert!(single[0].contains('…'));
    }
}

#[cfg(all(test, feature = "egui-overlay"))]
mod range_end_tests {
    use super::*;

    fn legend(unit: &str, minimum: f64, maximum: f64) -> GeometrySceneScalarLegend {
        GeometrySceneScalarLegend::of_data("Field".into(), unit.into(), minimum, maximum)
    }

    /// Whatever the unit, plot width, text scale and pixel density: ends that fit stand side by
    /// side as they always have, and only ends that would run into each other take a line each.
    #[test]
    fn only_range_ends_that_do_not_fit_take_a_line_each() {
        let ranges = [
            (0.0, 0.25),
            (-12.345, 98.7),
            (300.001, 300.004),
            (1.859_379_419e-5, 1.859_379_419e-5 * (1.0 + 2e-14)),
            (-1.859_379_419e-5, -1.859_379_419e-5 * (1.0 - 1.5e-9)),
            (-1e-12, 1e-12),
            (499_999.0, 500_000.0),
        ];
        let units = [
            "",
            "m",
            "MPa",
            "degC",
            "um",
            "C/m^2",
            "W/(mm*K)",
            "J/(kg*K)",
            "kg/(m*(s^2))",
        ];
        let (mut side_by_side, mut stacked) = (0, 0);
        for density in [1.0, 2.0] {
            let context = crate::overlay::ui_font::overlay_context();
            context.set_pixels_per_point(density);
            for _ in 0..2 {
                let _ = context.run(egui::RawInput::default(), |_| {});
            }
            let drawn = |text: &str, points: f32| {
                context.fonts(|fonts| {
                    fonts
                        .layout_no_wrap(
                            text.into(),
                            egui::FontId::proportional(points),
                            egui::Color32::WHITE,
                        )
                        .size()
                        .x
                })
            };
            for (unit, (minimum, maximum)) in units
                .iter()
                .flat_map(|unit| ranges.iter().map(move |range| (*unit, *range)))
            {
                let legend = legend(unit, minimum, maximum);
                let shown = legend.range_ends();
                for (width, scale) in [(280.0, 1.0), (450.0, 1.0), (1200.0, 1.0), (960.0, 1.25)] {
                    let panel = ScalarLegendPanel::for_plot(width, scale, 0);
                    let ends = [0, 1].map(|end| drawn(&shown[end], panel.label_points));
                    let case = format!("{shown:?} at {width}: {ends:?} of {}", panel.width);
                    let fits = ends[0] + ends[1] + RANGE_GAP_EM * panel.label_points <= panel.width;
                    assert_eq!(
                        legend.stacks_range_ends(width, scale, &drawn),
                        !fits,
                        "{case}"
                    );
                    assert_eq!(
                        legend.lines_under_range(width, scale, &drawn),
                        usize::from(!fits)
                    );
                    // A picture's layout reserves the same lines as its drawing takes.
                    let reserved =
                        |text: &str, points: f32| exported_text_width(text, points, density);
                    assert_eq!(
                        legend.stacks_range_ends(width, scale, &reserved),
                        !fits,
                        "{case}"
                    );
                    if fits {
                        side_by_side += 1;
                    } else {
                        stacked += 1;
                        assert!(ends.iter().all(|end| *end <= panel.width), "{case}");
                    }
                }
            }
        }
        assert!(
            side_by_side > stacked && stacked > 0,
            "{side_by_side} {stacked}"
        );
    }

    /// Ordinary legends keep their text and their panel: the ends as printed before constant
    /// fields and long ends were treated specially, side by side in the narrowest panel.
    #[test]
    fn ordinary_legends_are_unchanged() {
        for (unit, minimum, maximum, lowest, highest) in [
            ("MPa", 0.0, 184.0, "0 MPa", "184 MPa"),
            ("MPa", 0.0123, 17.7349, "0 MPa", "18 MPa"),
            ("mm", -0.123, 0.456, "-0.12 mm", "0.46 mm"),
            ("degC", 56.8142, 63.3974, "56.8 °C", "63.4 °C"),
            ("K", 300.001, 300.004, "300.0010 K", "300.0040 K"),
            ("Pa", 2.1e7, 3.38e8, "2.1e7 Pa", "3.4e8 Pa"),
            ("m", 0.0, 1.234e-5, "0 m", "1.2e-5 m"),
            ("V", 0.0, 1000.0, "0 V", "1000 V"),
            ("C/m^2", 0.0, 1.859e-5, "0 C/m²", "1.9e-5 C/m²"),
        ] {
            let legend = legend(unit, minimum, maximum);
            assert_eq!(legend.range_ends(), [lowest, highest]);
            for density in [1.0, 2.0] {
                let width = |text: &str, points: f32| exported_text_width(text, points, density);
                assert_eq!(legend.lines_under_range(280.0, 1.0, &width), 0);
            }
        }
    }
}

#[cfg(test)]
mod diverging_tests {
    use super::*;

    /// Zero is gray wherever it falls, and +50 MPa is as strong a red as -50 MPa is a blue on a
    /// bar that is not centered on zero.
    #[test]
    fn a_signed_bar_is_gray_at_zero_and_equally_strong_on_both_sides() {
        let gray = diverging_color(0.0, -50.0, 100.0);
        assert!(gray[0] == gray[1] && gray[1] == gray[2]);
        let [low, high] = [-50.0, 50.0].map(|value| diverging_color(value, -50.0, 100.0));
        assert!(low[2] > low[0] + 0.3, "{low:?} is not blue");
        assert!(high[0] > high[2] + 0.3, "{high:?} is not red");
        // Half the larger end is the middle stop on either side.
        assert_eq!(low, [0.36, 0.58, 0.92]);
        assert_eq!(high, [0.95, 0.55, 0.38]);
        // Outside the bar the end colors hold.
        assert_eq!(diverging_color(-80.0, -50.0, 100.0), low);
        // A field of zeros is neutral, not an error.
        assert_eq!(diverging_color(0.0, 0.0, 0.0), gray);
    }

    #[test]
    fn a_signed_bar_marks_zero_only_when_its_range_holds_it() {
        let mut legend =
            GeometrySceneScalarLegend::of_data("Stress XY".into(), "MPa".into(), -50.0, 150.0);
        assert_eq!(legend.zero_position(), None);
        legend.scale = ScalarColorScale::Diverging;
        assert_eq!(legend.zero_position(), Some(0.25));
        legend.minimum = 10.0;
        assert_eq!(legend.zero_position(), None);
    }
}
