//! Pre-effect Welch line preparation and figure publication.
use super::*;
use crate::builtins::math::signal::common::spectrum_axes::{density_label, frequency_axis};
use crate::builtins::plotting::state::{
    current_figure_handle, presentation_unavailable, register_line_handle, render_active_plot,
    select_axes_for_figure, with_render_cause, PlotRenderOptions,
};
use runmat_plot::plots::line::LinePlot;

pub(super) struct PreparedWelchPlot {
    plots: Vec<LinePlot>,
    parent: Option<(crate::builtins::plotting::state::FigureHandle, usize)>,
    scale: SpectrumScale,
    sampled: bool,
    x_label: String,
}

pub(super) async fn prepare_pwelch_plot(
    evaluation: &PwelchEvaluation,
    bounds: Option<&[f64]>,
    options: &PwelchOptions,
    parent: Option<(crate::builtins::plotting::state::FigureHandle, usize)>,
    cooperation: &mut SignalCooperation,
) -> BuiltinResult<PreparedWelchPlot> {
    let rows = evaluation.f.len();
    if evaluation.pxx.len() != checked_output_elements(rows, evaluation.columns)? {
        return Err(pwelch_error(&PWELCH_ERROR_INTERNAL));
    }
    let sampled = options.fs.is_some();
    let x_axis = frequency_axis(&evaluation.f, sampled);
    let mut plots = Vec::new();
    let series = checked_output_elements(evaluation.columns, if bounds.is_some() { 3 } else { 1 })?;
    plots
        .try_reserve_exact(series)
        .map_err(|cause| window_allocation_error(BUILTIN_NAME, &PWELCH_ERROR_INTERNAL, cause))?;
    for index in 0..series {
        let (data, start, label) = if index < evaluation.columns {
            (
                evaluation.pxx.as_slice(),
                index * rows,
                format!("Channel {}", index + 1),
            )
        } else {
            let i = index - evaluation.columns;
            let side = if i.is_multiple_of(2) {
                "lower"
            } else {
                "upper"
            };
            (
                bounds.ok_or_else(|| pwelch_error(&PWELCH_ERROR_INTERNAL))?,
                i * rows,
                format!("Channel {} {side} bound", i / 2 + 1),
            )
        };
        let mut frequency = Vec::new();
        frequency.try_reserve_exact(rows).map_err(|cause| {
            window_allocation_error(BUILTIN_NAME, &PWELCH_ERROR_INTERNAL, cause)
        })?;
        frequency.extend(evaluation.f.iter().map(|f| f * x_axis.scale));
        let mut decibels = Vec::new();
        decibels.try_reserve_exact(rows).map_err(|cause| {
            window_allocation_error(BUILTIN_NAME, &PWELCH_ERROR_INTERNAL, cause)
        })?;
        for power in &data[start..start + rows] {
            decibels.push(10.0 * power.log10());
        }
        cooperation.completed(rows as u64).await?;
        let plot = LinePlot::new(frequency, decibels)
            .map_err(|cause| pwelch_error_with_detail(&PWELCH_ERROR_INTERNAL, cause))?
            .with_label(label);
        plots.push(plot);
    }

    Ok(PreparedWelchPlot {
        plots,
        parent,
        scale: options.scale,
        sampled,
        x_label: x_axis.label,
    })
}

pub(super) fn publish_pwelch_plot(prepared: PreparedWelchPlot) -> BuiltinResult<()> {
    let PreparedWelchPlot {
        plots,
        parent,
        scale,
        sampled,
        x_label,
    } = prepared;
    if let Some((figure, axes)) = parent {
        select_axes_for_figure(figure, axes).map_err(|cause| {
            pwelch_control_error(
                &PWELCH_ERROR_INVALID_PARENT,
                crate::builtins::plotting::plotting_error_with_source(
                    BUILTIN_NAME,
                    format!("pwelch: invalid Parent target: {cause}"),
                    cause,
                ),
            )
        })?;
    }
    let figure = current_figure_handle();
    let opts = PlotRenderOptions {
        title: match scale {
            SpectrumScale::Psd => "Welch Power Spectral Density Estimate",
            SpectrumScale::Power => "Welch Power Spectrum Estimate",
        },
        x_label: &x_label,
        y_label: match scale {
            SpectrumScale::Psd => density_label(sampled),
            SpectrumScale::Power => "Power (dB)",
        },
        grid: Some(true),
        axis_equal: Some(false),
    };
    let mut handles = Vec::new();
    handles
        .try_reserve_exact(plots.len())
        .map_err(|cause| window_allocation_error(BUILTIN_NAME, &PWELCH_ERROR_INTERNAL, cause))?;
    let handles = std::rc::Rc::new(std::cell::RefCell::new(handles));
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
            pwelch_error_with_detail(&PWELCH_ERROR_INTERNAL, error.message()),
            error,
        )),
    }
}
