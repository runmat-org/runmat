//! Zero-output periodogram presentation: MATLAB plots the estimate in dB
//! against frequency when no output is requested. Numerical forms never
//! enter here.
use super::*;
use crate::builtins::math::signal::common::spectrum_axes::{density_label, frequency_axis};
use crate::builtins::plotting::state::{
    current_figure_handle, presentation_unavailable, register_line_handle, render_active_plot,
    with_render_cause, PlotRenderOptions,
};
use runmat_plot::plots::line::LinePlot;

pub(super) fn plot_periodogram(
    evaluation: &PeriodogramEvaluation,
    options: &PeriodogramOptions,
) -> BuiltinResult<()> {
    // Build every line before touching figure state, so an invalid line
    // cannot publish a partial estimate.
    let rows = evaluation.f.len();
    if evaluation.pxx.len() != rows * evaluation.columns {
        return Err(periodogram_error(&PERIODOGRAM_ERROR_INTERNAL));
    }
    let sampled = matches!(options.frequency_units, FrequencyUnits::Hz(_));
    let x_axis = frequency_axis(&evaluation.f, sampled);
    let frequency: Vec<f64> = evaluation.f.iter().map(|f| f * x_axis.scale).collect();
    let mut plots = Vec::with_capacity(evaluation.columns);
    for column in 0..evaluation.columns {
        let decibels = evaluation.pxx[column * rows..(column + 1) * rows]
            .iter()
            .map(|power| 10.0 * power.log10())
            .collect();
        let plot = LinePlot::new(frequency.clone(), decibels)
            .map_err(|cause| periodogram_error_with_detail(&PERIODOGRAM_ERROR_INTERNAL, cause))?
            .with_label(format!("Channel {}", column + 1));
        plots.push(plot);
    }
    let opts = PlotRenderOptions {
        title: match options.scale {
            SpectrumScale::Psd => "Periodogram Power Spectral Density Estimate",
            SpectrumScale::Power => "Periodogram Power Spectrum Estimate",
        },
        x_label: &x_axis.label,
        y_label: match options.scale {
            SpectrumScale::Psd => density_label(sampled),
            SpectrumScale::Power => "Power (dB)",
        },
        grid: Some(true),
        axis_equal: Some(false),
    };
    let figure = current_figure_handle();
    let handles = std::rc::Rc::new(std::cell::RefCell::new(Vec::with_capacity(plots.len())));
    let captured = std::rc::Rc::clone(&handles);
    let presentation = render_active_plot(BUILTIN_NAME, opts, move |figure, axes| {
        for plot in plots {
            let index = figure.add_line_plot_on_axes(plot, axes);
            captured.borrow_mut().push((axes, index));
        }
        Ok(())
    });
    for &(axes, index) in handles.borrow().iter() {
        register_line_handle(figure, axes, index);
    }
    match presentation {
        Ok(_) => Ok(()),
        Err(error) if presentation_unavailable(&error) => Ok(()),
        Err(error) => Err(with_render_cause(
            periodogram_error_with_detail(&PERIODOGRAM_ERROR_INTERNAL, error.message()),
            error,
        )),
    }
}
