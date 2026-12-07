//! A UIAxes with `Color` unset fills its plot box with the app's container background, in 2-D
//! and 3-D, so it matches the uifigure's panels in both palettes. Runs with
//! `RUNMAT_PLOT_FORCE_GPU_TESTS=1`, like the other headless render tests.

use glam::Vec4;
use runmat_plot::plots::line::LineStyle;
use runmat_plot::plots::{Figure, Line3Plot, LinePlot};
use runmat_plot::styling::{PlotThemeConfig, ThemeVariant};

const W: u32 = 800;
const H: u32 = 400;

fn gpu_tests_on() -> bool {
    std::env::var("RUNMAT_PLOT_FORCE_GPU_TESTS").as_deref() == Ok("1")
}

/// Two app axes side by side: a 2-D line on the left, a 3-D line on the right.
fn app_figure() -> Figure {
    let mut figure = Figure::new();
    let flat = figure.add_ui_axes();
    figure.set_axes_position(flat, [40.0, 40.0, 320.0, 320.0]);
    let deep = figure.add_ui_axes();
    figure.set_axes_position(deep, [440.0, 40.0, 320.0, 320.0]);
    let red = Vec4::new(0.9, 0.1, 0.1, 1.0);
    figure.add_line_plot_on_axes(
        LinePlot::new(vec![0.0, 1.0], vec![0.0, 0.1])
            .unwrap()
            .with_style(red, 1.0, LineStyle::Solid),
        flat,
    );
    figure.add_line3_plot_on_axes(
        Line3Plot::new(vec![0.0, 1.0], vec![0.0, 0.0], vec![0.0, 0.1])
            .unwrap()
            .with_style(red, 1.0, LineStyle::Solid),
        deep,
    );
    figure.set_axes_view(deep, -35.0, 38.0);
    figure
}

/// The share of pixels in the middle of a box (device pixels, top-left origin) that show
/// `color` within one step per channel.
fn share_of(rgba: &[u8], [x0, y0, x1, y1]: [u32; 4], color: [u8; 3]) -> f64 {
    let mut hits = 0usize;
    let mut total = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let i = ((y * W + x) * 4) as usize;
            total += 1;
            if (0..3).all(|c| rgba[i + c].abs_diff(color[c]) <= 1) {
                hits += 1;
            }
        }
    }
    hits as f64 / total as f64
}

#[tokio::test]
async fn ui_axes_fill_with_the_app_container_background_in_2d_and_3d() {
    if !gpu_tests_on() {
        eprintln!("skipping; set RUNMAT_PLOT_FORCE_GPU_TESTS=1 for the GPU render");
        return;
    }
    let mut context = runmat_plot::export::native_surface::create_headless_context(W, H)
        .await
        .unwrap();
    for variant in [ThemeVariant::ModernDark, ThemeVariant::ClassicLight] {
        let theme = PlotThemeConfig {
            variant,
            ..Default::default()
        };
        // The color app panels and grid layouts paint when BackgroundColor is unset.
        let container = theme.container_background_srgb();
        context.set_theme_config(theme);
        let rgba = context
            .render_to_rgba(&app_figure(), None, None)
            .await
            .unwrap();
        // Middle of each plot box, clear of the tick labels and titles.
        for (name, region) in [("2-D", [120, 120, 280, 280]), ("3-D", [520, 120, 680, 280])] {
            let share = share_of(&rgba, region, container);
            assert!(
                share > 0.9,
                "{variant:?} {name} UIAxes: only {:.0}% of its plot box shows the container background {container:?}",
                share * 100.0
            );
        }
    }
}
