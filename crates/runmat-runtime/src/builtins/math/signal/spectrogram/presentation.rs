//! Zero-output spectrogram presentation: MATLAB draws the power spectral
//! density in dB over frequency (x axis, the default 'xaxis' location) and
//! time when no output is requested. Numerical forms never enter here.
use super::*;
use crate::builtins::math::signal::common::spectrum_axes::{frequency_axis, time_axis};
use crate::builtins::plotting::state::{
    current_figure_handle, presentation_unavailable, register_surface_handle, render_active_plot,
    with_render_cause, PlotRenderOptions,
};
use runmat_plot::plots::{ColorMap, ShadingMode, SurfacePlot};

pub(super) fn plot_spectrogram(
    evaluation: &SpectrogramEvaluation,
    options: &SpectrogramOptions,
) -> BuiltinResult<()> {
    let rows = evaluation.f.len();
    let cols = evaluation.t.len();
    if evaluation.ps.len() != rows * cols {
        return Err(spectrogram_error(&SPECTROGRAM_ERROR_INTERNAL));
    }
    // 10*log10(abs(P) + eps), one row per frequency and one column per
    // segment time, built before any figure state changes.
    let decibels = (0..rows)
        .map(|row| {
            (0..cols)
                .map(|col| 10.0 * (evaluation.ps[row + col * rows].abs() + f64::EPSILON).log10())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let sampled = matches!(options.units, FrequencyUnits::Hz(_));
    let x_axis = frequency_axis(&evaluation.f, sampled);
    let y_axis = time_axis(&evaluation.t, sampled);
    let frequency = evaluation.f.iter().map(|f| f * x_axis.scale).collect();
    let time = evaluation.t.iter().map(|t| t * y_axis.scale).collect();
    let surface = SurfacePlot::new(frequency, time, decibels)
        .map_err(|cause| spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INTERNAL, cause))?
        .with_colormap(ColorMap::Parula)
        .with_shading(ShadingMode::None)
        .with_flatten_z(true)
        .with_image_mode(true);
    let opts = PlotRenderOptions {
        title: "",
        x_label: &x_axis.label,
        y_label: &y_axis.label,
        grid: Some(false),
        axis_equal: Some(false),
    };
    let figure_handle = current_figure_handle();
    let mut surface = Some(surface);
    let index = std::rc::Rc::new(std::cell::RefCell::new(None));
    let published = std::rc::Rc::clone(&index);
    let presentation = render_active_plot(BUILTIN_NAME, opts, move |figure, axes| {
        let plot = figure.add_surface_plot_on_axes(
            surface.take().expect("spectrogram surface consumed once"),
            axes,
        );
        figure.set_axes_colorbar_enabled(axes, true);
        *published.borrow_mut() = Some((axes, plot));
        Ok(())
    });
    if let Some((axes, plot)) = *index.borrow() {
        register_surface_handle(figure_handle, axes, plot);
    }
    match presentation {
        Ok(_) => Ok(()),
        Err(error) if presentation_unavailable(&error) => Ok(()),
        Err(error) => Err(with_render_cause(
            spectrogram_error_with_detail(&SPECTROGRAM_ERROR_INTERNAL, error.message()),
            error,
        )),
    }
}
