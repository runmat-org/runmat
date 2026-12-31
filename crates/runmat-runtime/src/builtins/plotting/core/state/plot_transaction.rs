//! Plot publication shares one guarded mutation owner with callback properties.
use super::*;

#[path = "plot_transaction/surfaces.rs"]
mod surfaces;

#[cfg(test)]
#[path = "plot_transaction/tests.rs"]
mod tests;

/// A plot prepares data without retaining a registry guard and commits only to
/// the original live axes and its admitted scene successors.
pub(crate) struct PreparedPlotTarget {
    property: PropertyMutationTarget,
    handle: FigureHandle,
    axes: usize,
}

impl PreparedPlotTarget {
    pub(crate) fn prepare(
        resolved: ResolvedAxesTarget,
        explicit: bool,
    ) -> Result<Self, FigureError> {
        let (handle, axes) = resolved.coordinates();
        let property = resolved.into_authority();
        if explicit {
            select_axes_for_figure_for_property(&property, handle, axes)?;
        }
        Ok(Self {
            property,
            handle,
            axes,
        })
    }

    pub(crate) fn hold_enabled(&self) -> Result<bool, FigureError> {
        let reg = self
            .property
            .registry(PropertyLocation::Axes(self.handle, self.axes))?;
        let state = reg
            .figures
            .get(&self.handle)
            .ok_or(FigureError::StalePlotSnapshot)?;
        Ok(state.axes_next_plot(self.axes) == Some(AxesNextPlot::Add))
    }

    pub(crate) fn set_style_order(&self, order: &[LineStyle]) -> Result<(), FigureError> {
        let mut reg = self
            .property
            .registry(PropertyLocation::Axes(self.handle, self.axes))?;
        get_state_for_future_plot_style(&mut reg, self.handle)
            .cycle_for_axes_mut(self.axes)
            .set_order(order);
        Ok(())
    }

    pub(crate) fn series_style(
        &self,
        series: usize,
        hold: bool,
        needs_line: bool,
        needs_color: bool,
    ) -> Result<(Option<LineStyle>, Option<Vec4>), FigureError> {
        let mut reg = self
            .property
            .registry(PropertyLocation::Axes(self.handle, self.axes))?;
        let state = get_state_for_future_plot_style(&mut reg, self.handle);
        let line = needs_line.then(|| {
            if hold {
                state.cycle_for_axes_mut(self.axes).next()
            } else {
                LineStyle::Solid
            }
        });
        let color = needs_color.then(|| {
            if let Some(right) = state
                .figure
                .axes_metadata(self.axes)
                .and_then(|meta| meta.dual_y_right())
            {
                state
                    .color_cycle_for_axes_mut(self.axes)
                    .color_at(usize::from(right))
            } else if hold {
                state.color_cycle_for_axes_mut(self.axes).next()
            } else {
                state.color_cycle_for_axes_mut(self.axes).color_at(series)
            }
        });
        Ok((line, color))
    }

    pub(crate) fn register_bar(&self, axes: usize, plot: usize) -> Result<f64, FigureError> {
        self.register_child(
            axes,
            plot,
            |element| matches!(element, PlotElement::Bar(_)),
            PlotChildHandleState::Bar,
        )
    }

    pub(crate) fn register_line(&self, axes: usize, plot: usize) -> Result<f64, FigureError> {
        self.register_child(
            axes,
            plot,
            |element| matches!(element, PlotElement::Line(_)),
            PlotChildHandleState::Line,
        )
    }

    pub(crate) fn register_stem(&self, axes: usize, plot: usize) -> Result<f64, FigureError> {
        self.register_child(
            axes,
            plot,
            |element| matches!(element, PlotElement::Stem(_)),
            |state| {
                PlotChildHandleState::Stem(StemHandleState {
                    figure: state.figure,
                    axes_index: state.axes_index,
                    plot_index: state.plot_index,
                })
            },
        )
    }

    fn register_child(
        &self,
        axes: usize,
        plot: usize,
        belongs_to_kind: impl FnOnce(&PlotElement) -> bool,
        constructor: fn(SimplePlotHandleState) -> PlotChildHandleState,
    ) -> Result<f64, FigureError> {
        if axes != self.axes {
            return Err(FigureError::InvalidAxesHandle);
        }
        let mut reg = self
            .property
            .registry(PropertyLocation::Axes(self.handle, axes))?;
        let state = reg
            .figures
            .get(&self.handle)
            .ok_or(FigureError::StalePlotSnapshot)?;
        if state.figure.plot_axes_indices().get(plot) != Some(&axes)
            || !state.figure.plots().nth(plot).is_some_and(belongs_to_kind)
        {
            return Err(FigureError::InvalidPlotObjectHandle);
        }
        Ok(register_simple_plot_handle_in_registry(
            &mut reg,
            self.handle,
            axes,
            plot,
            constructor,
        ))
    }

    pub(crate) fn render<F>(
        &self,
        runtime: Option<&crate::context::RuntimeContext>,
        builtin: &'static str,
        options: PlotRenderOptions<'_>,
        apply: F,
    ) -> BuiltinResult<String>
    where
        F: FnOnce(&mut Figure, usize) -> BuiltinResult<()>,
    {
        render_for_property(
            &self.property,
            Some((self.handle, self.axes)),
            runtime,
            false,
            builtin,
            options,
            apply,
        )
    }

    // Fixtures supply prepared values and an infallible apply step to the same
    // guarded transaction used by production plotting.
    #[cfg(test)]
    fn render_prepared<P, V, F>(
        &self,
        runtime: Option<&crate::context::RuntimeContext>,
        builtin: &'static str,
        options: PlotRenderOptions<'_>,
        additional_plots: usize,
        prepared: P,
        validate: V,
        apply: F,
    ) -> BuiltinResult<String>
    where
        V: FnOnce(&Figure, usize, &P) -> BuiltinResult<()>,
        F: FnOnce(&mut Figure, usize, P),
    {
        render_prepared_for_property(
            &self.property,
            Some((self.handle, self.axes)),
            runtime,
            false,
            builtin,
            options,
            additional_plots,
            prepared,
            |figure, _, axes, prepared| validate(figure, axes, prepared),
            |figure, _, axes, prepared| {
                apply(figure, axes, prepared);
                Ok(())
            },
        )
        .map(|(message, ())| message)
    }
}

pub(super) fn render_for_property<F>(
    property: &PropertyMutationTarget,
    coordinates: Option<(FigureHandle, usize)>,
    runtime: Option<&crate::context::RuntimeContext>,
    append: bool,
    builtin: &'static str,
    opts: PlotRenderOptions<'_>,
    apply: F,
) -> BuiltinResult<String>
where
    F: FnOnce(&mut Figure, usize) -> BuiltinResult<()>,
{
    render_prepared_for_property(
        property,
        coordinates,
        runtime,
        append,
        builtin,
        opts,
        0,
        (),
        |_, _, _, _| Ok(()),
        |figure, _, axes, ()| apply(figure, axes),
    )
    .map(|(message, ())| message)
}

fn render_prepared_for_property<P, O, V, F>(
    property: &PropertyMutationTarget,
    coordinates: Option<(FigureHandle, usize)>,
    runtime: Option<&crate::context::RuntimeContext>,
    append: bool,
    builtin: &'static str,
    opts: PlotRenderOptions<'_>,
    additional_plots: usize,
    prepared: P,
    validate: V,
    apply: F,
) -> BuiltinResult<(String, O)>
where
    V: FnOnce(&Figure, &mut PlotChildRegistry, usize, &P) -> BuiltinResult<()>,
    F: FnOnce(&mut Figure, &mut PlotChildRegistry, usize, P) -> BuiltinResult<O>,
{
    let rendering_disabled = interactive_rendering_disabled();
    let host_managed_rendering = host_managed_rendering_enabled();
    let mut retirement = callbacks::retire_revoked_values_on_exit(runtime);
    let (handle, figure_clone, receiver, output) = {
        let location = coordinates.map_or(PropertyLocation::CurrentFigure, |(handle, axes)| {
            PropertyLocation::Axes(handle, axes)
        });
        let mut reg = property.registry(location).map_err(|source| {
            super::plotting_error_with_source(builtin, "plot target changed before commit", source)
        })?;
        let handle = coordinates.map_or(reg.current, |(handle, _)| handle);
        let axes_index = coordinates.map_or_else(
            || get_state_mut(&mut reg, handle).active_axes,
            |(_, axes)| axes,
        );
        get_state_for_query(&mut reg, handle);
        let PlotRegistry {
            figures,
            plot_children,
            ..
        } = &mut *reg;
        let state = figures.get_mut(&handle).expect("selected figure");
        validate(&state.figure, plot_children, axes_index, &prepared)
            .map_err(|flow| map_control_flow_with_builtin(flow, builtin))?;
        if additional_plots != 0 {
            state
                .figure
                .try_reserve_plot_elements(additional_plots)
                .map_err(|source| {
                    super::plotting_error_with_source(
                        builtin,
                        "plot collection reservation failed before commit",
                        source,
                    )
                })?;
        }
        let is_app_axes = state
            .figure
            .axes_metadata(axes_index)
            .is_some_and(|meta| meta.presentation == AxesPresentation::Ui);
        if !append {
            let mode = state.axes_next_plot(axes_index);
            // The inactive ruler and its traces survive replacement. The
            // children-only path rebases all retained receiver indices.
            let mode = if matches!(mode, None | Some(AxesNextPlot::Replace))
                && state
                    .figure
                    .axes_metadata(axes_index)
                    .is_some_and(|meta| meta.alternate_y.is_some())
            {
                Some(AxesNextPlot::ReplaceChildren)
            } else {
                mode
            };
            match mode {
                Some(AxesNextPlot::Add) => {}
                Some(AxesNextPlot::ReplaceChildren) => {
                    retirement.arm();
                    clear_axes::clear_registered_axes_children(
                        &mut reg,
                        handle,
                        &[axes_index],
                        false,
                    );
                }
                Some(mode @ (AxesNextPlot::Replace | AxesNextPlot::ReplaceAll)) => {
                    let targets = if mode == AxesNextPlot::ReplaceAll {
                        overlay_family(&state.figure, axes_index)
                    } else {
                        vec![axes_index]
                    };
                    retirement.arm();
                    clear_axes::clear_registered_axes(&mut reg, handle, &targets);
                    for &index in &targets {
                        decoration::retire_decoration(
                            &mut reg,
                            handle,
                            index,
                            PlotObjectKind::Legend,
                        );
                    }
                    let state = get_state_mut(&mut reg, handle);
                    for index in targets {
                        clear_axes::reset_axes_state(state, index);
                    }
                    state.figure.set_axes_next_plot(axes_index, Some(mode));
                }
                None => {
                    // The default NextPlot 'replace': remove the children and
                    // reset every axes property except Position and Units, as
                    // R2026a newplot does (`cla` alone keeps the properties).
                    retirement.arm();
                    clear_axes::clear_registered_axes(&mut reg, handle, &[axes_index]);
                    let state = get_state_mut(&mut reg, handle);
                    clear_axes::reset_axes_state(state, axes_index);
                    state.figure.reset_axes_text(axes_index);
                    state.figure.set_axes_kind(axes_index, AxesKind::Cartesian);
                    state.figure.set_axes_limits(axes_index, None, None);
                    state.figure.set_axes_z_limits(axes_index, None);
                    state.reset_cycle(axes_index);
                }
            }
        }
        let output = {
            // Held/append writes can reach here without clearing an Axes.
            // Enlist those commits in the same scene transaction as replace.
            get_state_mut(&mut reg, handle);
            let PlotRegistry {
                figures,
                plot_children,
                ..
            } = &mut *reg;
            let state = figures.get_mut(&handle).expect("selected figure");
            state.figure.set_active_axes_index(axes_index);
            if !opts.title.is_empty() {
                state.figure.set_axes_title(axes_index, opts.title);
            }
            if !opts.x_label.is_empty() || !opts.y_label.is_empty() {
                state
                    .figure
                    .set_axes_labels(axes_index, opts.x_label, opts.y_label);
            }
            if let Some(grid) = opts.grid.or((!is_app_axes).then_some(true)) {
                state.figure.set_grid(grid);
            }
            if let Some(axis_equal) = opts.axis_equal.or((!is_app_axes).then_some(false)) {
                state.figure.set_axis_equal(axis_equal);
            }

            let first_new_plot = state.figure.plots().count();
            let _axes_context = AxesContextGuard::install(state, axes_index);
            let output = apply(&mut state.figure, plot_children, axes_index, prepared)
                .map_err(|flow| map_control_flow_with_builtin(flow, builtin))?;
            // New colormapped graphics use their axes' colormap, as in MATLAB.
            state.figure.apply_axes_colormaps_from(first_new_plot);

            // Increment revision after a successful mutation so surfaces can avoid
            // re-rendering unchanged figures when "presenting" an already-loaded handle.
            state.revision = state.revision.wrapping_add(1);
            output
        };
        let figure_clone = reg
            .figures
            .get(&handle)
            .expect("figure exists")
            .figure
            .owned_clone();
        let receiver = reg
            .figures
            .get(&handle)
            .and_then(|state| state.figure_receiver.clone());
        (handle, figure_clone, receiver, output)
    };
    property
        .notify(handle, &figure_clone, FigureEventKind::Updated)
        .map_err(|source| {
            super::plotting_error_with_source(
                builtin,
                "plot target changed before notification",
                source,
            )
        })?;
    if let (Some(runtime), Some(receiver)) = (runtime, receiver) {
        if let Some(service) = runtime.service_ports().graphics_presentation() {
            if service.stage_scene(receiver)?
                == crate::context::GraphicsSceneStaging::DeferredToFlush
            {
                return Ok((format!("Figure {} updated", handle.as_u32()), output));
            }
        }
    }

    present_figure_update_with_staging(
        builtin,
        handle,
        figure_clone,
        rendering_disabled,
        host_managed_rendering,
        runtime.is_none(),
    )
    .map(|message| (message, output))
}

fn overlay_family(figure: &Figure, selected: usize) -> Vec<usize> {
    let root = |mut index| {
        // A scene can be imported. Bound traversal even if it contains a cycle.
        for _ in 0..figure.axes_count() {
            let Some(parent) = figure.axes_overlay_parent(index) else {
                return index;
            };
            index = parent;
        }
        selected
    };
    let selected_root = root(selected);
    (0..figure.axes_count())
        .filter(|&index| figure.axes_is_live(index) && root(index) == selected_root)
        .collect()
}
