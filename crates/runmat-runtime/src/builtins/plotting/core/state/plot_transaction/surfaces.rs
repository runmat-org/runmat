//! Native Surface outputs are rooted before their scene and entries publish.
use super::*;
use crate::builtins::plotting::coordinate_admission::CoordinateWork;
use crate::execution::RootedValue;
use runmat_plot::plots::surface::SurfacePlot;
use runmat_value::{ObjectArray, Value};

pub(crate) struct PreparedSurfaceBatch<'a> {
    target: &'a PreparedPlotTarget,
    runtime: Option<&'a crate::context::RuntimeContext>,
    builtin: &'static str,
    work: CoordinateWork<'a>,
    surfaces: Vec<SurfacePlot>,
    children: Vec<(u64, PlotChildEntry)>,
    output: RootedValue,
}

impl PreparedPlotTarget {
    /// Consume unique child IDs without publishing them. Native receiver
    /// objects and the complete language output are allocated outside the
    /// registry lock. Dropping this preparation leaves all old children live.
    pub(crate) fn prepare_surfaces<'a>(
        &'a self,
        runtime: Option<&'a crate::context::RuntimeContext>,
        builtin: &'static str,
        surfaces: Vec<SurfacePlot>,
        output_shape: Vec<usize>,
    ) -> BuiltinResult<PreparedSurfaceBatch<'a>> {
        let work = CoordinateWork::admit(runtime, builtin)?;
        if surfaces.is_empty() {
            return Err(crate::builtins::plotting::plotting_error(
                builtin,
                "surface batch must not be empty",
            ));
        }
        let mut children = Vec::with_capacity(surfaces.len());
        {
            let _registry = self
                .property
                .registry(PropertyLocation::Axes(self.handle, self.axes))
                .map_err(|source| {
                    plotting_error_with_source(
                        builtin,
                        "surface target changed during preparation",
                        source,
                    )
                })?;
            let count = u64::try_from(surfaces.len()).map_err(|source| {
                plotting_error_with_source(
                    builtin,
                    "surface child count is not representable",
                    source,
                )
            })?;
            let ids = receiver_alias::reserve_chart_aliases(count).ok_or_else(|| {
                crate::builtins::plotting::plotting_error(
                    builtin,
                    "graphics child identity space exhausted",
                )
            })?;
            // Issued IDs are never reused, including on later failure.
            for id in ids {
                let receiver =
                    graphics_receiver::issue_graphics_receiver(GraphicsReceiverKind::PlotChild {
                        id,
                    })
                    .map_err(|source| {
                        plotting_error_with_source(
                            builtin,
                            "surface receiver issuance failed",
                            source,
                        )
                    })?;
                children.push((
                    id,
                    PlotChildEntry {
                        state: Arc::new(PlotChildHandleState::Surface(SimplePlotHandleState {
                            figure: self.handle,
                            axes_index: self.axes,
                            // Private until installation assigns the actual dense index.
                            plot_index: 0,
                        })),
                        receiver: Some(receiver),
                        value: None,
                        app_data: AppData::default(),
                        #[cfg(any(
                            test,
                            all(feature = "gui", not(target_arch = "wasm32")),
                            all(feature = "plot-web", target_arch = "wasm32")
                        ))]
                        context: Default::default(),
                    },
                ));
            }
        }
        let mut roots = Vec::with_capacity(children.len());
        for (_, child) in &children {
            work.check()?;
            let value = graphics_receiver::materialize_receiver_object(
                child.state.class_identity(),
                child.receiver.as_ref().expect("issued receiver").clone(),
            )
            .map_err(|source| {
                plotting_error_with_source(
                    builtin,
                    "surface receiver object allocation failed",
                    source,
                )
            })?;
            // Keep each object rooted before allocating the next object.
            roots.push(RootedValue::in_optional_context(value, runtime)?);
        }
        let values = roots.iter().map(|root| root.value().clone()).collect();
        let array = ObjectArray::new(
            runmat_types::standard::GRAPHICS_SURFACE,
            values,
            output_shape,
        )
        .map_err(|message| crate::builtins::plotting::plotting_error(builtin, message))?;
        let value = if array.shape() == [1, 1] {
            array.data()[0].clone()
        } else {
            Value::ObjectArray(array)
        };
        let output = RootedValue::in_optional_context(value, runtime)?;
        work.check()?;
        Ok(PreparedSurfaceBatch {
            target: self,
            runtime,
            builtin,
            work,
            surfaces,
            children,
            output,
        })
    }
}

impl PreparedSurfaceBatch<'_> {
    #[cfg(test)]
    pub(super) fn pending_receivers(&self) -> Vec<GraphicsReceiverRef> {
        self.children
            .iter()
            .map(|(_, child)| child.receiver.as_ref().unwrap().clone())
            .collect()
    }

    #[cfg(test)]
    pub(super) fn pending_handles(&self) -> Vec<runmat_gc::GcHandle> {
        let values = match self.output.value() {
            Value::ObjectArray(array) => array.data(),
            value => std::slice::from_ref(value),
        };
        values
            .iter()
            .map(|value| match value {
                Value::HandleObject(handle) => handle.target,
                _ => panic!("native Surface handle"),
            })
            .collect()
    }

    /// Recheck the producer's original work authority under the commit guard,
    /// then install the complete scene and native entries before presenting.
    /// A presentation failure retains the committed scene. The producer's
    /// check must not reenter graphics or allocate GC objects.
    pub(crate) fn render_checked(
        self,
        options: PlotRenderOptions<'_>,
        check: impl FnOnce() -> BuiltinResult<()>,
    ) -> BuiltinResult<RootedValue> {
        let target = self.target;
        let runtime = self.runtime;
        let builtin = self.builtin;
        let mut retirement = callbacks::retire_revoked_values_on_exit(runtime);
        // A failed preparation must drop its unpublished tokens before the
        // originating Runtime prunes them. Surface creation already rooted
        // these exact language objects before attempting the registry commit.
        let mut batch = self;
        let values = match batch.output.value() {
            Value::ObjectArray(array) => array.data(),
            value => std::slice::from_ref(value),
        };
        for ((_, child), value) in batch.children.iter_mut().zip(values) {
            batch.work.check()?;
            child.value = Some(callbacks::retain_value_in_context(
                runtime,
                value.clone(),
                builtin,
            )?);
            retirement.arm();
        }
        render_prepared_for_property(
            &target.property,
            Some((target.handle, target.axes)),
            runtime,
            false,
            builtin,
            options,
            batch.surfaces.len(),
            batch,
            |_, children, _, batch| {
                check()?;
                batch.work.check()?;
                children
                    .entries
                    .try_reserve(batch.children.len())
                    .map_err(|source| {
                        plotting_error_with_source(
                            builtin,
                            "surface registry reservation failed before commit",
                            source,
                        )
                    })?;
                Ok(())
            },
            |figure, children, axes, batch| {
                for (surface, (id, mut child)) in batch.surfaces.into_iter().zip(batch.children) {
                    let plot = figure.add_surface_plot_on_axes(surface, axes);
                    let PlotChildHandleState::Surface(state) = Arc::get_mut(&mut child.state)
                        .expect("unpublished child state is exclusively owned")
                    else {
                        unreachable!("prepared Surface");
                    };
                    state.plot_index = plot;
                    let previous = children.entries.insert(id, child);
                    debug_assert!(previous.is_none(), "issued child ID must be unique");
                }
                Ok(batch.output)
            },
        )
        .map(|(_, output)| output)
    }
}
