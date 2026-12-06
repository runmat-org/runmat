#[cfg(not(runmat_surface_host))]
use super::common::ERR_PLOTTING_UNAVAILABLE;

use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use serde::{Deserialize, Serialize};

#[cfg(any(runmat_surface_host, test))]
#[path = "web/selected_surface.rs"]
mod selected_surface;
#[cfg(runmat_surface_host)]
pub use selected_surface::{
    capture_surface_presentation_port, reserve_fresh_surface_presentation_port,
    WebSurfacePresentationPort,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlotSurfaceCameraState {
    pub active_axes: usize,
    pub axes: Vec<PlotCameraState>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlotCameraState {
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub zoom: f32,
    pub aspect_ratio: f32,
    pub projection: PlotCameraProjection,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum PlotCameraProjection {
    Perspective {
        fov: f32,
        near: f32,
        far: f32,
    },
    Orthographic {
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        near: f32,
        far: f32,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum PlotSurfaceHostAction {
    CreateFeaStudy,
}

fn web_error(message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:plot:WebError")
        .build()
}

#[allow(dead_code)]
fn web_error_with_source(
    message: impl Into<String>,
    source: impl crate::runtime_error::RuntimeErrorSourceBound,
) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:plot:WebError")
        .with_source(source)
        .build()
}

#[cfg(runmat_surface_host)]
pub(crate) mod wasm {
    use super::selected_surface::{WakeSurfaceLifetime, WebSurfaceBinding};
    use super::*;
    use crate::builtins::plotting::state::{clone_figure, current_figure_revision, FigureHandle};
    use log::debug;
    use runmat_plot::core::PlotEvent;
    use runmat_plot::styling::PlotThemeConfig;
    use runmat_plot::web::WebRenderer;
    use runmat_plot::{GeometryScenePickIndex, GeometryScenePickResult, GeometryScenePresentation};
    use runmat_thread_local::runmat_thread_local;
    use std::cell::RefCell;
    use std::collections::HashMap;

    runmat_thread_local! {
        static SURFACES: RefCell<HashMap<u32, SurfaceEntry>> = RefCell::new(HashMap::new());
    }

    // The browser worker publishes its palette here. Native hosts publish to
    // `runmat_plot::styling::publish_native_plot_theme_config`, which every
    // thread reads, so native surfaces and app defaults share one palette.
    #[cfg(target_arch = "wasm32")]
    runmat_thread_local! {
        static ACTIVE_THEME: RefCell<PlotThemeConfig> = RefCell::new(PlotThemeConfig::default());
    }

    /// The host palette: the one source for surfaces, Figure defaults and app
    /// control defaults.
    fn host_theme() -> PlotThemeConfig {
        #[cfg(target_arch = "wasm32")]
        {
            ACTIVE_THEME.with(|slot| slot.borrow().clone())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            runmat_plot::styling::current_native_plot_theme_config()
        }
    }

    fn store_host_theme(theme: PlotThemeConfig) -> BuiltinResult<()> {
        #[cfg(target_arch = "wasm32")]
        {
            ACTIVE_THEME.with(|slot| *slot.borrow_mut() = theme);
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            runmat_plot::styling::publish_native_plot_theme_config(theme).map_err(web_error)
        }
    }

    struct SurfaceEntry {
        lifetime: std::rc::Rc<()>,
        binding: std::rc::Rc<WebSurfaceBinding>,
        fresh_reservation: std::rc::Weak<()>,
        renderer: WebRenderer,
        bound_target: Option<BoundSurfaceTarget>,
        /// The exact Figure a Figure binding presents. A closed Figure's
        /// number can be reissued; the surface follows the receiver.
        figure_receiver: Option<runmat_value::GraphicsReceiverRef>,
        last_revision: Option<u64>,
        geometry_presentation: GeometryScenePresentation,
        geometry_pick_index: Option<CachedGeometryPickIndex>,
    }

    impl SurfaceEntry {
        fn replace_binding(
            &mut self,
            target: Option<BoundSurfaceTarget>,
            retired: &mut Vec<WakeSurfaceLifetime>,
        ) {
            self.renderer.clear_selected_app_geometry();
            self.bound_target = target;
            self.figure_receiver = None;
            if let Some(wake) = std::mem::take(&mut self.binding).retire() {
                // Wake only after releasing the surface map borrow. Unwatched
                // rebinds need no allocation for the retirement list.
                retired.push(wake);
            }
            self.fresh_reservation = std::rc::Weak::new();
        }

        fn bind_figure(
            &mut self,
            handle: u32,
            receiver: Option<runmat_value::GraphicsReceiverRef>,
            retired: &mut Vec<WakeSurfaceLifetime>,
        ) {
            self.replace_binding(Some(BoundSurfaceTarget::Figure(handle)), retired);
            self.figure_receiver = receiver;
        }

        fn presents_figure(
            &self,
            handle: u32,
            receiver: Option<&runmat_value::GraphicsReceiverRef>,
        ) -> bool {
            self.bound_target == Some(BoundSurfaceTarget::Figure(handle))
                && self.figure_receiver.as_ref() == receiver
        }
    }

    /// Resolve the exact receiver before borrowing the surface map, so the
    /// plot registry is never locked while the map is borrowed.
    fn live_figure_receiver(handle: u32) -> Option<runmat_value::GraphicsReceiverRef> {
        crate::builtins::plotting::state::figure_graphics_receiver(FigureHandle::from(handle))
            .ok()
            .flatten()
    }

    struct CachedGeometryPickIndex {
        handle: u32,
        index: GeometryScenePickIndex,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum BoundSurfaceTarget {
        Figure(u32),
        GeometryScene(u32),
    }

    pub(super) fn install_surface_impl(
        surface_id: u32,
        mut renderer: WebRenderer,
    ) -> BuiltinResult<()> {
        renderer.set_theme_config(host_theme());
        let (previous, wake) = SURFACES.with(|slot| {
            let previous = slot
                .try_borrow_mut()
                .map_err(|_| surface_owner_busy())?
                .insert(
                    surface_id,
                    SurfaceEntry {
                        lifetime: std::rc::Rc::new(()),
                        binding: std::rc::Rc::new(WebSurfaceBinding::default()),
                        fresh_reservation: std::rc::Weak::new(),
                        renderer,
                        bound_target: None,
                        figure_receiver: None,
                        last_revision: None,
                        geometry_presentation: GeometryScenePresentation::default(),
                        geometry_pick_index: None,
                    },
                );
            let wake = previous.as_ref().and_then(|entry| entry.binding.retire());
            Ok::<_, RuntimeError>((previous, wake))
        })?;
        drop(previous);
        drop(wake);
        debug!(
            "plot-web: installed surface surface_id={surface_id} (active_surfaces={:?})",
            active_surface_ids()
        );
        Ok(())
    }

    pub(super) fn detach_surface_impl(surface_id: u32) {
        let Some((retired, wake)) = SURFACES.with(|slot| {
            let retired = slot.try_borrow_mut().ok()?.remove(&surface_id);
            let wake = retired.as_ref().and_then(|entry| entry.binding.retire());
            Some((retired, wake))
        }) else {
            // The owner is mid-render on this thread; the host retries the
            // detach after the frame instead of tearing the map out from
            // under the renderer.
            log::warn!(
                "plot-web: surface {surface_id} detach refused while the surface owner is busy"
            );
            return;
        };
        drop(retired);
        drop(wake);
        debug!(
            "plot-web: detached surface surface_id={surface_id} (active_surfaces={:?})",
            active_surface_ids()
        );
    }

    /// Borrow the exact installed lifetime, never extend it beyond its map entry.
    pub(super) fn surface_selection(
        surface_id: u32,
    ) -> BuiltinResult<(
        std::rc::Weak<()>,
        std::rc::Weak<WebSurfaceBinding>,
        Option<runmat_value::GraphicsReceiverRef>,
    )> {
        SURFACES.with(|slot| {
            let surfaces = slot
                .try_borrow()
                .map_err(|_| web_error("plot surface owner is busy"))?;
            let entry = surfaces
                .get(&surface_id)
                .ok_or_else(|| web_error("selected plot surface is absent"))?;
            let receiver = match entry.bound_target {
                Some(BoundSurfaceTarget::Figure(figure)) => Some(
                    crate::builtins::plotting::state::figure_graphics_receiver(FigureHandle::from(
                        figure,
                    ))
                    .map_err(|error| {
                        web_error_with_source("selected Figure receiver is unavailable", error)
                    })?
                    .ok_or_else(|| web_error("selected Figure receiver is absent"))?,
                ),
                None => None,
                Some(BoundSurfaceTarget::GeometryScene(_)) => {
                    return Err(web_error("selected surface is bound to a geometry scene"));
                }
            };
            Ok((
                std::rc::Rc::downgrade(&entry.lifetime),
                std::rc::Rc::downgrade(&entry.binding),
                receiver,
            ))
        })
    }

    pub(super) fn reserve_fresh_surface(
        surface: u32,
    ) -> BuiltinResult<(
        std::rc::Weak<()>,
        std::rc::Weak<WebSurfaceBinding>,
        std::rc::Rc<()>,
    )> {
        SURFACES.with(|slot| {
            let mut surfaces = slot
                .try_borrow_mut()
                .map_err(|_| web_error("plot surface owner is busy"))?;
            let entry = surfaces
                .get_mut(&surface)
                .ok_or_else(|| web_error("selected app canvas is absent"))?;
            if entry.bound_target.is_some() || entry.fresh_reservation.upgrade().is_some() {
                return Err(web_error(
                    "fresh app Figure requires an unbound, unreserved canvas",
                ));
            }
            let reservation = std::rc::Rc::new(());
            entry.fresh_reservation = std::rc::Rc::downgrade(&reservation);
            Ok((
                std::rc::Rc::downgrade(&entry.lifetime),
                std::rc::Rc::downgrade(&entry.binding),
                reservation,
            ))
        })
    }

    fn validate_reserved_fresh_surface(
        entry: &SurfaceEntry,
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
    ) -> BuiltinResult<()> {
        port.validate(runtime, &entry.lifetime, &entry.binding)?;
        if entry.bound_target.is_some() || !port.reserve_matches(&entry.fresh_reservation) {
            return Err(web_error("fresh app canvas reservation has retired"));
        }
        Ok(())
    }

    pub(super) fn check_reserved_fresh_surface(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
    ) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let surfaces = slot
                .try_borrow()
                .map_err(|_| web_error("plot surface owner is busy"))?;
            let entry = surfaces
                .get(&port.surface_id())
                .ok_or_else(|| web_error("selected app canvas was destroyed"))?;
            validate_reserved_fresh_surface(entry, port, runtime)
        })
    }

    pub(super) fn retire_fresh_surface_figure(
        port: &super::selected_surface::WebSurfacePresentationPort,
        receiver: &runmat_value::GraphicsReceiverRef,
    ) {
        let runmat_value::GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
            return;
        };
        let mut retired = Vec::new();
        SURFACES.with(|slot| {
            let Ok(mut surfaces) = slot.try_borrow_mut() else {
                return;
            };
            let Some(entry) = surfaces.get_mut(&port.surface_id()) else {
                return;
            };
            if entry.bound_target != Some(BoundSurfaceTarget::Figure(figure))
                || !port.binding_matches(&entry.lifetime, &entry.binding)
                || !port
                    .receiver()
                    .is_some_and(|owner| owner.shares_lease(receiver))
            {
                return;
            }
            entry.replace_binding(None, &mut retired);
            entry.last_revision = None;
            entry.geometry_pick_index = None;
            if let Err(error) = entry.renderer.clear_surface() {
                log::warn!("retired selected app canvas retained an indeterminate frame: {error}");
            }
        });
    }

    fn validate_selected_surface(
        entry: &SurfaceEntry,
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
    ) -> BuiltinResult<()> {
        port.validate(runtime, &entry.lifetime, &entry.binding)?;
        let runmat_value::GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
            return Err(web_error("selected surface requires a Figure receiver"));
        };
        if !port
            .receiver()
            .is_some_and(|selected| selected.shares_lease(receiver))
            || entry.bound_target != Some(BoundSurfaceTarget::Figure(figure))
            || !crate::builtins::plotting::state::figure_scene_is_current(receiver, scene)
        {
            return Err(web_error(
                "selected surface target or exact Figure scene changed",
            ));
        }
        Ok(())
    }

    pub(super) fn admit_selected_surface(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        proposal: &crate::context::RuntimeGraphicsSceneProposal,
    ) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let surfaces = slot
                .try_borrow()
                .map_err(|_| web_error("plot surface owner is busy"))?;
            let entry = surfaces
                .get(&port.surface_id())
                .ok_or_else(|| web_error("selected plot surface is absent"))?;
            validate_selected_surface(entry, port, runtime, proposal.receiver(), proposal.scene())
        })
    }

    pub(super) fn admit_selected_inspector_frame(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
    ) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let surfaces = slot
                .try_borrow()
                .map_err(|_| web_error("plot surface owner is busy"))?;
            let entry = surfaces
                .get(&port.surface_id())
                .ok_or_else(|| web_error("selected plot surface is absent"))?;
            validate_selected_surface(entry, port, runtime, receiver, scene)?;
            if !entry
                .renderer
                .presented_selected_figure(port.frame_owner(), receiver, scene)
            {
                return Err(web_error(
                    "inspection requires the last presented live Figure scene",
                ));
            }
            Ok(())
        })
    }

    fn read_presented_surface<T>(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        read: impl FnOnce(&SurfaceEntry) -> Option<T>,
    ) -> BuiltinResult<Option<T>> {
        SURFACES.with(|surfaces| {
            let surfaces = surfaces
                .try_borrow()
                .map_err(|_| web_error("plot surface owner is busy"))?;
            let entry = surfaces
                .get(&port.surface_id())
                .ok_or_else(|| web_error("selected plot surface was destroyed"))?;
            validate_selected_surface(entry, port, runtime, receiver, scene)?;
            Ok(read(entry))
        })
    }

    pub(super) fn presented_app_geometry(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        slot: u32,
    ) -> BuiltinResult<Option<runmat_plot::plots::app_geometry::AppControlGeometry>> {
        read_presented_surface(port, runtime, receiver, scene, |entry| {
            entry.renderer.presented_app_geometry(receiver, scene, slot)
        })
    }

    pub(super) fn presented_grid_axes_geometry(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        index: usize,
    ) -> BuiltinResult<Option<runmat_plot::plots::app_geometry::GridAxesGeometry>> {
        read_presented_surface(port, runtime, receiver, scene, |entry| {
            entry
                .renderer
                .presented_grid_axes_geometry(receiver, scene, index)
        })
    }

    #[cfg(feature = "app-ui")]
    pub(super) fn presented_grid_components_in_view(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        request: runmat_plot::plots::app_geometry::GridViewportRead<'_>,
    ) -> BuiltinResult<Option<Vec<u8>>> {
        read_presented_surface(port, runtime, request.figure, request.scene, |entry| {
            entry.renderer.presented_grid_components_in_view(request)
        })
    }

    pub(super) fn presented_table_position(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        id: u32,
    ) -> BuiltinResult<Option<[f64; 4]>> {
        read_presented_surface(port, runtime, receiver, scene, |entry| {
            entry.renderer.presented_table_position(receiver, scene, id)
        })
    }

    #[cfg(any(test, feature = "app-ui"))]
    pub(super) fn context_popup_readback(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        figure: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        menu: &runmat_value::GraphicsReceiverRef,
    ) -> BuiltinResult<Option<runmat_plot::plots::app_geometry::ContextPopupReadback>> {
        SURFACES.with(|surfaces| {
            let surfaces = surfaces
                .try_borrow()
                .map_err(|_| web_error("plot surface owner is busy"))?;
            let entry = surfaces
                .get(&port.surface_id())
                .ok_or_else(|| web_error("selected plot surface was destroyed"))?;
            validate_selected_surface(entry, port, runtime, figure, scene)?;
            Ok(entry.renderer.context_popup_readback(figure, scene, menu))
        })
    }

    pub(super) fn render_selected_app_input(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        event: crate::context::WebGraphicsInputEvent,
        queue: &crate::context::RuntimeGraphicsCallbackQueue,
        execution: Option<&crate::context::GraphicsCallbackExecutionIngress>,
        editor_owner: Option<&runmat_plot::plots::app_geometry::AppEditorReceipt>,
    ) -> BuiltinResult<(
        runmat_plot::web::SelectedAppInputReceipt,
        Option<runmat_plot::plots::app_geometry::ContextPopupOpeningHandle>,
        Option<runmat_plot::plots::app_geometry::ContextLinePickingHandle>,
    )> {
        SURFACES
            .with(|slot| {
                let mut surfaces = slot
                    .try_borrow_mut()
                    .map_err(|_| web_error("selected app surface is busy"))?;
                let entry = surfaces
                    .get_mut(&port.surface_id())
                    .ok_or_else(|| web_error("selected app surface was destroyed"))?;
                if !entry.renderer.owns_selected_app_input(
                    port.frame_owner(),
                    &event,
                    |receiver, scene| {
                        validate_selected_surface(entry, port, runtime, receiver, scene).is_ok()
                    },
                ) {
                    return Err(web_error(
                        "app input requires the current selected app scene",
                    ));
                }
                let device = entry.renderer.web_surface_device_identity();
                // The selected browser pointer ABI supplies canvas coordinates.
                // Its attachment token does not prove a primary display or
                // native desktop origin for MATLAB callback event data.
                let popup = |trigger: runmat_plot::plots::app_geometry::PresentedContextTrigger| {
                    crate::builtins::plotting::state::app_menu::resolve_web_popup(
                        queue,
                        trigger,
                        execution,
                        editor_owner,
                    )
                };
                let receipt = crate::context::with_selected_web_render(runtime, device, || {
                    entry.renderer.render_selected_app_input_with_popup(
                        event,
                        Some(&popup),
                        editor_owner,
                    )
                })?
                .map_err(|cause| {
                    web_error(format!("selected app input rendering failed: {cause}"))
                })?;
                let editor_requests = entry.renderer.take_app_editor_requests();
                if let Some(gesture) = &receipt.gesture {
                    validate_selected_surface(
                        entry,
                        port,
                        runtime,
                        gesture.figure(),
                        gesture.scene(),
                    )?;
                }
                Ok((
                    receipt,
                    entry.renderer.take_context_opening_handle(),
                    entry.renderer.take_context_line_handle(),
                    editor_requests,
                ))
            })
            .map(|(receipt, opening, picking, editor_requests)| {
                // Submit after the surface registry is released: the queue may
                // run nothing here, but it must never find the registry held.
                submit_app_editor_requests(editor_requests, queue, execution);
                (receipt, opening, picking)
            })
    }

    pub(super) fn poll_context_line(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        handle: &runmat_plot::plots::app_geometry::ContextLinePickingHandle,
        queue: &crate::context::RuntimeGraphicsCallbackQueue,
        execution: Option<&crate::context::GraphicsCallbackExecutionIngress>,
        cx: &mut std::task::Context<'_>,
    ) -> BuiltinResult<std::task::Poll<crate::context::WebContextLinePickingResult>> {
        SURFACES.with(|slot| {
            let mut surfaces = slot
                .try_borrow_mut()
                .map_err(|_| web_error("selected app surface is busy"))?;
            let entry = surfaces
                .get_mut(&port.surface_id())
                .ok_or_else(|| web_error("selected app surface was destroyed"))?;
            let accepted = entry
                .renderer
                .owns_selected_app_geometry(|receiver, scene| {
                    validate_selected_surface(entry, port, runtime, receiver, scene).is_ok()
                });
            use std::task::Poll;
            let device = entry.renderer.web_surface_device_identity();
            let picked = crate::context::with_selected_web_render(runtime, device, || {
                entry.renderer.poll_context_line(handle, accepted, cx)
            })?;
            match picked {
                Poll::Pending => Ok(Poll::Pending),
                Poll::Ready(None) => Ok(Poll::Ready(
                    crate::context::WebContextLinePickingResult::Settled(false),
                )),
                Poll::Ready(Some(trigger)) => {
                    validate_selected_surface(
                        entry,
                        port,
                        runtime,
                        trigger.figure(),
                        trigger.scene(),
                    )?;
                    let device = entry.renderer.web_surface_device_identity();
                    crate::context::with_selected_web_render(runtime, device, || {
                        match crate::builtins::plotting::state::app_menu::resolve_web_popup(
                            queue, trigger, execution, None,
                        ) {
                            Some(request) => entry.renderer.settle_context_line(request),
                            None => Ok(crate::context::WebContextLinePickingResult::Settled(false)),
                        }
                    })?
                    .map(Poll::Ready)
                    .map_err(|cause| web_error(format!("selected Line popup failed: {cause}")))
                }
            }
        })
    }

    pub(super) fn poll_context_opening(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        handle: &runmat_plot::plots::app_geometry::ContextPopupOpeningHandle,
        accepted: bool,
        cx: &mut std::task::Context<'_>,
    ) -> BuiltinResult<
        std::task::Poll<Option<runmat_plot::plots::app_geometry::ContextPopupPresentation>>,
    > {
        SURFACES.with(|slot| {
            let mut surfaces = slot
                .try_borrow_mut()
                .map_err(|_| web_error("selected app surface is busy"))?;
            let entry = surfaces
                .get_mut(&port.surface_id())
                .ok_or_else(|| web_error("selected app surface was destroyed"))?;
            let accepted = accepted
                && entry
                    .renderer
                    .owns_selected_app_geometry(|receiver, scene| {
                        validate_selected_surface(entry, port, runtime, receiver, scene).is_ok()
                    });
            let device = entry.renderer.web_surface_device_identity();
            crate::context::with_selected_web_render(runtime, device, || {
                entry.renderer.poll_context_opening(handle, accepted, cx)
            })?
            .map_err(|cause| web_error(format!("selected context popup rendering failed: {cause}")))
        })
    }

    pub(super) fn present_explicit_context_popup(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        request: runmat_plot::plots::app_geometry::ProgrammaticContextPopup,
    ) -> BuiltinResult<runmat_plot::plots::app_geometry::ProgrammaticPopupReceipt> {
        let figure = request.figure().clone();
        let scene = request.scene().clone();
        SURFACES.with(|slot| {
            let mut surfaces = slot
                .try_borrow_mut()
                .map_err(|_| web_error("selected app surface is busy"))?;
            let entry = surfaces
                .get_mut(&port.surface_id())
                .ok_or_else(|| web_error("selected app surface was destroyed"))?;
            validate_selected_surface(entry, port, runtime, &figure, &scene)?;
            let device = entry.renderer.web_surface_device_identity();
            let receipt = crate::context::with_selected_web_render(runtime, device, || {
                entry.renderer.present_explicit_context_popup(request)
            })?
            .map_err(|cause| {
                web_error(format!(
                    "selected explicit context popup could not be presented: {cause}"
                ))
            })?;
            validate_selected_surface(entry, port, runtime, &figure, &scene)?;
            Ok(receipt)
        })
    }

    #[cfg(feature = "app-ui")]
    pub(super) fn present_grid_scroll(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        request: runmat_plot::plots::app_geometry::GridScrollRequest,
    ) -> BuiltinResult<bool> {
        let figure = request.figure().clone();
        let scene = request.scene().clone();
        SURFACES.with(|slot| {
            let mut surfaces = slot
                .try_borrow_mut()
                .map_err(|_| web_error("selected app surface is busy"))?;
            let entry = surfaces
                .get_mut(&port.surface_id())
                .ok_or_else(|| web_error("selected app surface was destroyed"))?;
            validate_selected_surface(entry, port, runtime, &figure, &scene)?;
            let device = entry.renderer.web_surface_device_identity();
            let painted = crate::context::with_selected_web_render(runtime, device, || {
                entry.renderer.present_grid_scroll(request)
            })?
            .map_err(|cause| {
                web_error(format!(
                    "could not present the selected Grid scroll: {cause}"
                ))
            })?;
            validate_selected_surface(entry, port, runtime, &figure, &scene)?;
            Ok(painted)
        })
    }

    pub(super) fn focus_selected_app_editor(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        point: [f32; 2],
    ) -> BuiltinResult<Option<(runmat_plot::plots::app_geometry::AppEditorFocus, [f32; 4])>> {
        SURFACES.with(|slot| {
            let surfaces = slot
                .try_borrow()
                .map_err(|_| web_error("selected app surface is busy"))?;
            let entry = surfaces
                .get(&port.surface_id())
                .ok_or_else(|| web_error("selected app surface was destroyed"))?;
            if !entry
                .renderer
                .owns_selected_app_geometry(|receiver, scene| {
                    validate_selected_surface(entry, port, runtime, receiver, scene).is_ok()
                })
            {
                return Err(web_error(
                    "editor input requires the current selected app scene",
                ));
            }
            Ok(entry.renderer.focus_selected_app_editor(point))
        })
    }

    pub(super) fn check_selected_app_editor(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        focus: &runmat_plot::plots::app_geometry::AppEditorFocus,
    ) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let surfaces = slot
                .try_borrow()
                .map_err(|_| web_error("selected app surface is busy"))?;
            let entry = surfaces
                .get(&port.surface_id())
                .ok_or_else(|| web_error("selected app surface was destroyed"))?;
            validate_selected_surface(entry, port, runtime, focus.figure(), &focus.scene())?;
            if !entry.renderer.owns_selected_editor_focus(focus) {
                return Err(web_error(
                    "editor focus belongs to a retired canvas presentation",
                ));
            }
            Ok(())
        })
    }

    pub(super) fn prepare_selected_editor_successor(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        original: &runmat_plot::plots::app_geometry::AppEditorReceipt,
        successor: &runmat_value::GraphicsSceneLease,
    ) -> Option<runmat_plot::plots::app_geometry::AppEditorSceneContinuation> {
        SURFACES.with(|surfaces| {
            let surfaces = surfaces.try_borrow().ok()?;
            let entry = surfaces.get(&port.surface_id())?;
            validate_selected_surface(entry, port, runtime, original.figure(), successor).ok()?;
            entry
                .renderer
                .prepare_selected_editor_successor(original, successor)
        })
    }

    pub(super) fn present_selected_surface(
        port: &super::selected_surface::WebSurfacePresentationPort,
        runtime: &crate::context::RuntimeContext,
        scene: &crate::context::RuntimeGraphicsScene,
        fresh: bool,
        disposition: &mut crate::context::GraphicsFlushDisposition,
    ) -> BuiltinResult<crate::context::GraphicsFlushReceipt> {
        use crate::context::{
            GraphicsCallbackReceipt, GraphicsFlushDisposition, GraphicsFlushReceipt,
            GraphicsPresentation,
        };
        let no_effect = |error| {
            crate::context::attach_graphics_disposition(
                error,
                GraphicsFlushDisposition::NotPublished,
            )
        };
        let mut retired = Vec::new();
        SURFACES.with(|slot| {
            let mut surfaces = slot
                .try_borrow_mut()
                .map_err(|_| no_effect(web_error("plot surface owner is busy")))?;
            let entry = surfaces
                .get_mut(&port.surface_id())
                .ok_or_else(|| no_effect(web_error("selected plot surface was destroyed")))?;
            let receiver = scene.receiver();
            if fresh {
                validate_reserved_fresh_surface(entry, port, runtime).map_err(no_effect)?;
                let runmat_value::GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
                    return Err(no_effect(web_error(
                        "first app scene requires a Figure receiver",
                    )));
                };
                if scene.figure().kind() != runmat_plot::plots::figure::FigureKind::Ui
                    || !crate::builtins::plotting::state::figure_scene_is_current(
                        receiver,
                        scene.scene(),
                    )
                {
                    return Err(no_effect(web_error(
                        "first app scene or provisional Figure retired",
                    )));
                }
                entry.bind_figure(figure, Some(receiver.clone()), &mut retired);
                port.bind_first_scene(&entry.binding, receiver.clone());
            }
            validate_selected_surface(entry, port, runtime, receiver, scene.scene())
                .map_err(no_effect)?;
            let visible = scene.figure().visible;
            let context_input =
                crate::builtins::plotting::state::app_menu::needs_selected_context_input(
                    receiver,
                    scene.scene(),
                );
            let projections: Vec<_> = scene
                .figure()
                .app_control_frames()
                .iter()
                .filter(|frame| frame.kind.is_edit_field())
                .filter_map(|frame| {
                    crate::builtins::plotting::state::app_control::project_editor(scene, frame.slot)
                        .map(|projection| (projection, frame.text.clone()))
                })
                .collect();
            let editors = projections
                .iter()
                .map(|(projection, _)| projection.receiver.clone())
                .collect();
            if entry.renderer.edits_text_natively() {
                entry.renderer.stage_selected_app_editors(
                    projections
                        .into_iter()
                        .map(|(projection, face)| runmat_plot::web::SelectedAppEditor {
                            receiver: projection.receiver,
                            committed: projection.committed,
                            face,
                            placeholder: projection.placeholder,
                        })
                        .collect(),
                );
            }
            let grid_viewports =
                crate::builtins::plotting::state::app_control::project_grid_viewports(scene);
            let device = entry.renderer.web_surface_device_identity();
            let last_revision = &mut entry.last_revision;
            // The lease, binding and exact Figure were validated above, while
            // the surface entry was mutably borrowed. Select only its device,
            // only for this synchronous render attempt.
            let result = crate::context::with_selected_web_render(runtime, device, || {
                entry.renderer.render_selected_scene_with_app_controls(
                    visible.then_some(scene.figure()),
                    port.frame_owner(),
                    receiver,
                    scene.scene(),
                    runmat_plot::web::SelectedAppScene {
                        context_input,
                        editors,
                        grid_viewports,
                    },
                    || {
                        *last_revision = None;
                        *disposition = GraphicsFlushDisposition::Indeterminate;
                    },
                )
            })
            .map_err(no_effect)?;
            let receipt = result.map_err(|error| {
                crate::context::attach_graphics_disposition(
                    web_error(format!("selected surface rendering failed: {error}")),
                    *disposition,
                )
            })?;
            if receipt != runmat_plot::web::WebRenderReceipt::Presented {
                return Err(crate::context::attach_graphics_disposition(
                    web_error("selected surface timed out without a presentation receipt"),
                    *disposition,
                ));
            }
            *disposition = GraphicsFlushDisposition::Published;
            if !crate::builtins::plotting::state::figure_scene_is_current(receiver, scene.scene()) {
                return Err(crate::context::attach_graphics_disposition(
                    web_error("selected Figure scene changed during rendering"),
                    GraphicsFlushDisposition::Published,
                ));
            }
            if runtime.is_cancelled() {
                return Err(crate::context::attach_graphics_disposition(
                    crate::execution::ExecutionServiceError::Cancelled
                        .into_runtime_error_in_context(Some(runtime)),
                    GraphicsFlushDisposition::Published,
                ));
            }
            // Hint only: the legacy path can reuse already-loaded render
            // data. Readback still checks the exact surface and scene leases.
            entry.last_revision = Some(scene.snapshot.revision);
            Ok(GraphicsFlushReceipt {
                presentation: if visible {
                    GraphicsPresentation::Presented
                } else {
                    GraphicsPresentation::NoFigure
                },
                callbacks: GraphicsCallbackReceipt::Deferred,
            })
        })
    }

    pub(super) fn clear_closed_figure_surfaces_impl(handle: u32) -> BuiltinResult<()> {
        let mut retired = Vec::new();
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            for entry in map.values_mut() {
                // A Closed notice names a number. Clear only a surface whose
                // exact Figure retired, never a live Figure with that number.
                let retired_figure = match entry.figure_receiver.as_ref() {
                    Some(receiver) => {
                        crate::builtins::plotting::state::figure_receiver_retired(receiver)
                    }
                    None => true,
                };
                if entry.bound_target == Some(BoundSurfaceTarget::Figure(handle)) && retired_figure
                {
                    entry.replace_binding(None, &mut retired);
                    entry.last_revision = None;
                    entry.geometry_pick_index = None;
                    entry
                        .renderer
                        .clear_surface()
                        .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
                }
            }
            Ok(())
        })
    }

    pub(super) fn figure_bound_to_surface_impl(
        handle: u32,
        receiver: &runmat_value::GraphicsReceiverRef,
    ) -> bool {
        // A busy owner may be presenting this Figure; keep it.
        SURFACES.with(|slot| {
            slot.try_borrow().map_or(true, |map| {
                map.values().any(|entry| {
                    entry.bound_target == Some(BoundSurfaceTarget::Figure(handle))
                        && entry
                            .figure_receiver
                            .as_ref()
                            .is_none_or(|bound| bound == receiver)
                })
            })
        })
    }

    pub fn web_renderer_ready() -> bool {
        // A busy owner has at least the surface it is rendering.
        SURFACES.with(|slot| slot.try_borrow().map_or(true, |map| !map.is_empty()))
    }

    fn active_surface_ids() -> Option<Vec<u32>> {
        SURFACES.with(|slot| {
            slot.try_borrow()
                .ok()
                .map(|map| map.keys().copied().collect())
        })
    }

    /// Every surface map borrow is fallible. A synchronous WebGPU call made
    /// while the map is borrowed can trap (wasm aborts on panic, so the guard
    /// never drops); later calls then report a busy owner instead of
    /// panicking a second time.
    fn surface_owner_busy() -> RuntimeError {
        web_error("plot surface owner is busy")
    }

    pub(super) fn resize_surface_impl(
        surface_id: u32,
        width: u32,
        height: u32,
        pixels_per_point: f32,
    ) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map.get_mut(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            let same_extent = entry.renderer.matches_surface_size(width, height);
            let changed_scale = entry.renderer.set_pixels_per_point(pixels_per_point);
            let redraw = if same_extent && changed_scale {
                entry.renderer.render_current_scene()
            } else {
                entry.renderer.resize_surface(width, height)
            };
            redraw.map_err(|err| web_error(format!("Plotting failed: {err}")))?;
            Ok(())
        })
    }

    pub(super) fn bind_surface_to_figure_impl(surface_id: u32, handle: u32) -> BuiltinResult<()> {
        let receiver = live_figure_receiver(handle);
        let mut retired = Vec::new();
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map.get_mut(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            if entry.fresh_reservation.upgrade().is_some() {
                return Err(web_error(
                    "surface is reserved for its original Runtime's fresh Figure",
                ));
            }
            entry.bind_figure(handle, receiver, &mut retired);
            // Force a re-prime on next present.
            entry.last_revision = None;
            Ok(())
        })
    }

    pub(super) fn set_theme_config_impl(theme: PlotThemeConfig) -> BuiltinResult<()> {
        debug!(
            "plot-web: runtime set_theme_config_impl variant={:?} custom_colors={}",
            theme.variant,
            theme.custom_colors.is_some()
        );
        let previous = host_theme().base_figure_palette();
        store_host_theme(theme.clone())?;
        apply_theme_to_surfaces(&theme)?;
        // Figures with ThemeMode 'auto' show the host palette; queue their
        // ThemeChangedFcn when it changed.
        crate::builtins::plotting::state::request_host_palette_changed(
            previous,
            theme.base_figure_palette(),
        );
        Ok(())
    }

    /// Repaints this thread's surfaces in the host palette after a native host
    /// published a new one from another thread. Surfaces that already show it
    /// are left alone; Figures with ThemeMode 'auto' get their ThemeChangedFcn.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn refresh_surface_theme_impl() -> BuiltinResult<()> {
        let theme = host_theme();
        let current = theme.base_figure_palette();
        let shown = SURFACES.with(|slot| {
            slot.try_borrow()
                .map_err(|_| surface_owner_busy())
                .map(|map| {
                    map.values()
                        .map(|entry| entry.renderer.theme_config().clone())
                        .collect::<Vec<_>>()
                })
        })?;
        let Some(previous) = shown.first().map(PlotThemeConfig::base_figure_palette) else {
            return Ok(());
        };
        if shown.iter().all(|shown| same_theme(shown, &theme)) {
            return Ok(());
        }
        apply_theme_to_surfaces(&theme)?;
        crate::builtins::plotting::state::request_host_palette_changed(previous, current);
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn same_theme(a: &PlotThemeConfig, b: &PlotThemeConfig) -> bool {
        a.variant == b.variant
            && serde_json::to_value(a).ok() == serde_json::to_value(b).ok()
    }

    fn apply_theme_to_surfaces(theme: &PlotThemeConfig) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            debug!("plot-web: applying theme to {} surfaces", map.len());
            for entry in map.values_mut() {
                entry.renderer.set_theme_config(theme.clone());
                match entry.bound_target {
                    Some(BoundSurfaceTarget::Figure(handle)) => {
                        if entry.renderer.keeps_selected_figure_on_redraw(
                            crate::builtins::plotting::state::figure_scene_is_current,
                        ) {
                            entry
                                .renderer
                                .render_current_scene()
                                .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
                        } else if let Some(figure) = clone_figure(FigureHandle::from(handle)) {
                            entry
                                .renderer
                                .render_figure(figure)
                                .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
                        }
                    }
                    Some(BoundSurfaceTarget::GeometryScene(_)) => {
                        entry
                            .renderer
                            .render_current_scene()
                            .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
                    }
                    None => {}
                }
            }
            Ok::<(), RuntimeError>(())
        })
    }

    pub(super) fn current_theme_config_impl() -> PlotThemeConfig {
        host_theme()
    }

    pub(super) fn present_figure_on_surface_impl(
        surface_id: u32,
        handle: u32,
    ) -> BuiltinResult<()> {
        // Only invalidate cached render data if the exact Figure changes.
        let receiver = live_figure_receiver(handle);
        let mut retired = Vec::new();
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map.get_mut(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            if !entry.presents_figure(handle, receiver.as_ref()) {
                if entry.fresh_reservation.upgrade().is_some() {
                    return Err(web_error(
                        "surface is reserved for its original Runtime's fresh Figure",
                    ));
                }
                entry.bind_figure(handle, receiver, &mut retired);
                entry.last_revision = None;
                entry.geometry_pick_index = None;
            }
            Ok::<(), RuntimeError>(())
        })?;
        present_surface_impl(surface_id)
    }

    pub(super) fn present_geometry_scene_on_surface_impl(
        surface_id: u32,
        handle: u32,
        scene: std::sync::Arc<runmat_plot::GeometryScene>,
    ) -> BuiltinResult<()> {
        let mut retired = Vec::new();
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map.get_mut(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            if entry.fresh_reservation.upgrade().is_some() {
                return Err(web_error(
                    "surface is reserved for its original Runtime's fresh Figure",
                ));
            }
            if entry.bound_target != Some(BoundSurfaceTarget::GeometryScene(handle))
                || entry.last_revision != Some(scene.revision)
            {
                entry.geometry_pick_index = None;
            }
            entry.replace_binding(
                Some(BoundSurfaceTarget::GeometryScene(handle)),
                &mut retired,
            );
            entry.last_revision = Some(scene.revision);
            let presentation = entry.geometry_presentation.clone();
            entry
                .renderer
                .render_geometry_scene_with_presentation(scene, Some(presentation))
                .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
            Ok(())
        })
    }

    pub(super) fn set_surface_presence_impl(
        surface_id: u32,
        frame: runmat_plot::collaboration::PresenceFrame,
    ) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map
                .get_mut(&surface_id)
                .ok_or_else(|| web_error("Plotting surface unavailable"))?;
            let expected = frame.target.map(|target| match target {
                runmat_plot::collaboration::PresenceTarget::Figure { handle } => {
                    BoundSurfaceTarget::Figure(handle)
                }
                runmat_plot::collaboration::PresenceTarget::GeometryScene { handle } => {
                    BoundSurfaceTarget::GeometryScene(handle)
                }
            });
            if expected.is_some() && expected != entry.bound_target {
                return Ok(());
            }
            if expected.is_none() && (!frame.pointers.is_empty() || !frame.guides.is_empty()) {
                return Err(web_error("Presence requires a bound target"));
            }
            entry
                .renderer
                .set_presence(frame)
                .map_err(|error| web_error(error.to_string()))
        })
    }
    pub(super) fn capture_surface_pointer_impl(
        surface_id: u32,
        x: f32,
        y: f32,
    ) -> BuiltinResult<Option<runmat_plot::collaboration::PointerPosition>> {
        SURFACES.with(|slot| {
            let map = slot.try_borrow().map_err(|_| surface_owner_busy())?;
            let entry = map
                .get(&surface_id)
                .ok_or_else(|| web_error("Plotting surface unavailable"))?;
            Ok(entry.renderer.capture_presence_pointer([x, y]))
        })
    }

    pub(super) fn set_geometry_scene_presentation_impl(
        surface_id: u32,
        presentation: GeometryScenePresentation,
    ) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map.get_mut(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            let Some(BoundSurfaceTarget::GeometryScene(_)) = entry.bound_target else {
                return Err(web_error(
                    "Plotting surface is not bound to a geometry scene.",
                ));
            };
            log::info!(
                "geometry_scene.presentation_runtime surface_id={} selected_region_id={} selected_region_count={} display_mode={:?}",
                surface_id,
                presentation.selected_region_id.as_deref().unwrap_or("none"),
                presentation.selected_region_ids.len(),
                presentation.display_mode,
            );
            entry.geometry_presentation = presentation.clone();
            entry
                .renderer
                .set_geometry_scene_presentation(presentation)
                .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
            Ok(())
        })
    }

    pub(super) fn set_geometry_scene_view_overlay_layer_impl(
        surface_id: u32,
        layer: runmat_plot::ViewOverlayLayer,
    ) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map.get_mut(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            entry
                .renderer
                .set_view_overlay_layer(layer)
                .map_err(|err| web_error(format!("Plotting failed: {err}")))
        })
    }

    pub(super) fn pick_geometry_scene_view_overlay_impl(
        surface_id: u32,
        x: f32,
        y: f32,
        tolerance_px: f32,
    ) -> BuiltinResult<Option<runmat_plot::ViewOverlayPick>> {
        SURFACES.with(|slot| {
            let map = slot.try_borrow().map_err(|_| surface_owner_busy())?;
            let entry = map.get(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            Ok(entry.renderer.pick_view_overlay([x, y], tolerance_px))
        })
    }

    pub(super) fn pick_geometry_scene_region_impl(
        surface_id: u32,
        x: f32,
        y: f32,
        mode: runmat_plot::GeometryScenePickMode,
    ) -> BuiltinResult<Option<GeometryScenePickResult>> {
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map.get_mut(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            let Some(BoundSurfaceTarget::GeometryScene(handle)) = entry.bound_target else {
                return Ok(None);
            };
            let rebuild = entry
                .geometry_pick_index
                .as_ref()
                .map(|cached| cached.handle != handle)
                .unwrap_or(true);
            if rebuild {
                let scene =
                    crate::builtins::plotting::clone_geometry_scene(handle).ok_or_else(|| {
                        web_error(format!("geometry scene handle {handle} does not exist"))
                    })?;
                entry.geometry_pick_index = Some(CachedGeometryPickIndex {
                    handle,
                    index: GeometryScenePickIndex::build(&scene),
                });
            }
            let presentation = &entry.geometry_presentation;
            if let Some(cached) = entry.geometry_pick_index.as_mut() {
                cached.index.set_hidden(presentation);
            }
            Ok(entry.geometry_pick_index.as_ref().and_then(|cached| {
                entry
                    .renderer
                    .pick_geometry_scene_region(&cached.index, [x, y], mode)
            }))
        })
    }

    pub(super) fn present_surface_impl(surface_id: u32) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map.get_mut(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            let target = entry
                .bound_target
                .ok_or_else(|| web_error("Plotting surface is not bound to a render target."))?;
            let BoundSurfaceTarget::Figure(handle) = target else {
                entry
                    .renderer
                    .render_current_scene()
                    .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
                return Ok(());
            };
            // A surface presenting this Figure's selected app scene belongs to
            // the selected presenter, which renders staged scene changes.
            // Re-priming here would drop its app scene and acknowledged frame
            // (measured positions, popups, input), so only repaint it.
            let selected_app = entry.figure_receiver.as_ref().is_some_and(|figure| {
                entry
                    .renderer
                    .owns_selected_app_geometry(|receiver, _| receiver.shares_lease(figure))
            });
            if selected_app {
                entry
                    .renderer
                    .render_current_scene()
                    .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
                return Ok(());
            }
            // "Better" path: only re-prime render data when the figure revision changed.
            let current_rev = current_figure_revision(FigureHandle::from(handle));
            if entry.last_revision != current_rev {
                let figure = clone_figure(FigureHandle::from(handle))
                    .ok_or_else(|| web_error(format!("figure handle {handle} does not exist")))?;
                if !figure.visible {
                    entry
                        .renderer
                        .clear_surface()
                        .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
                    entry.last_revision = current_rev;
                    return Ok(());
                }
                entry
                    .renderer
                    .render_figure(figure)
                    .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
                entry.last_revision = current_rev;
            }
            entry
                .renderer
                .render_current_scene()
                .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
            Ok(())
        })
    }

    pub(super) fn handle_surface_event_impl(
        surface_id: u32,
        event: PlotEvent,
    ) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map.get_mut(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            match &event {
                PlotEvent::MousePress { .. }
                | PlotEvent::MouseRelease { .. }
                | PlotEvent::MouseWheel { .. } => {
                    debug!("plot-web: surface_event(surface_id={surface_id}, event={event:?})");
                }
                PlotEvent::MouseMove { .. } | PlotEvent::MouseLeave | PlotEvent::Resize { .. } => {}
                PlotEvent::KeyPress { .. } | PlotEvent::KeyRelease { .. } => {}
            }
            // If no figure was ever rendered, there's nothing to manipulate.
            // Still accept the event (no-op) so the host doesn't have to special-case.
            let _ = entry.renderer.handle_event(event);
            // Camera interactions should re-render immediately, without requiring a figure revision bump.
            entry
                .renderer
                .render_current_scene()
                .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
            Ok(())
        })
    }

    pub(super) fn fit_surface_extents_impl(surface_id: u32) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map.get_mut(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            entry.renderer.fit_extents();
            entry
                .renderer
                .render_current_scene()
                .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
            Ok(())
        })
    }

    pub(super) fn reset_surface_camera_impl(surface_id: u32) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map.get_mut(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            entry.renderer.reset_camera_position();
            entry
                .renderer
                .render_current_scene()
                .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
            Ok(())
        })
    }

    pub(super) fn get_surface_camera_state_impl(
        surface_id: u32,
    ) -> BuiltinResult<PlotSurfaceCameraState> {
        SURFACES.with(|slot| {
            let map = slot.try_borrow().map_err(|_| surface_owner_busy())?;
            let entry = map.get(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            Ok(convert_camera_state(entry.renderer.camera_state()))
        })
    }

    pub(super) fn configure_surface_viewer_impl(
        surface_id: u32,
        navigation: runmat_plot::core::NavigationOptions,
        antialiasing: runmat_plot::core::Antialiasing,
    ) -> BuiltinResult<()> {
        navigation.validate().map_err(web_error)?;
        SURFACES.with(|slot| {
            let mut surfaces = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = surfaces
                .get_mut(&surface_id)
                .ok_or_else(|| web_error("Plotting surface not registered"))?;
            // Validate AA before changing navigation so rejected settings leave
            // the previous complete viewer configuration intact.
            entry
                .renderer
                .set_antialiasing(antialiasing)
                .map_err(|error| web_error(error.to_string()))?;
            entry
                .renderer
                .set_navigation_options(navigation)
                .map_err(|error| web_error(error.to_string()))?;
            entry
                .renderer
                .render_current_scene()
                .map_err(|error| web_error(error.to_string()))
        })
    }

    pub(super) fn surface_antialiasing_modes_impl(
        surface_id: u32,
    ) -> BuiltinResult<Vec<runmat_plot::core::Antialiasing>> {
        SURFACES.with(|slot| {
            let surfaces = slot.try_borrow().map_err(|_| surface_owner_busy())?;
            let entry = surfaces
                .get(&surface_id)
                .ok_or_else(|| web_error("Plotting surface not registered"))?;
            Ok(entry.renderer.supported_antialiasing().to_vec())
        })
    }

    pub(super) fn handle_surface_trackpad_scroll_impl(
        surface_id: u32,
        position: glam::Vec2,
        delta: glam::Vec2,
        modifiers: runmat_plot::core::interaction::Modifiers,
    ) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let mut surfaces = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = surfaces
                .get_mut(&surface_id)
                .ok_or_else(|| web_error("Plotting surface not registered"))?;
            entry
                .renderer
                .handle_trackpad_scroll(position, delta, modifiers);
            entry
                .renderer
                .render_current_scene()
                .map_err(|error| web_error(error.to_string()))
        })
    }

    pub(super) fn set_surface_camera_state_impl(
        surface_id: u32,
        state: PlotSurfaceCameraState,
        expected_target: Option<runmat_plot::collaboration::PresenceTarget>,
    ) -> BuiltinResult<()> {
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map.get_mut(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            let expected = expected_target.map(|target| match target {
                runmat_plot::collaboration::PresenceTarget::Figure { handle } => {
                    BoundSurfaceTarget::Figure(handle)
                }
                runmat_plot::collaboration::PresenceTarget::GeometryScene { handle } => {
                    BoundSurfaceTarget::GeometryScene(handle)
                }
            });
            if expected.is_some() && expected != entry.bound_target {
                return Ok(());
            }
            entry
                .renderer
                .set_camera_state(&convert_camera_state_back(state));
            entry
                .renderer
                .render_current_scene()
                .map_err(|err| web_error(format!("Plotting failed: {err}")))?;
            Ok(())
        })
    }

    pub(super) fn take_surface_host_actions_impl(
        surface_id: u32,
    ) -> BuiltinResult<Vec<PlotSurfaceHostAction>> {
        SURFACES.with(|slot| {
            let mut map = slot.try_borrow_mut().map_err(|_| surface_owner_busy())?;
            let entry = map.get_mut(&surface_id).ok_or_else(|| {
                web_error(format!(
                    "Plotting surface {surface_id} not registered. Call createPlotSurface() first."
                ))
            })?;
            Ok(entry
                .renderer
                .take_host_actions()
                .into_iter()
                .map(convert_host_action)
                .collect())
        })
    }

    pub(super) fn take_surface_copied_text_impl(surface_id: u32) -> Option<String> {
        SURFACES.with(|slot| {
            slot.try_borrow_mut()
                .ok()?
                .get_mut(&surface_id)?
                .renderer
                .take_copied_text()
        })
    }

    /// Submit the native editor's drafts and commits through the selected
    /// callback queue, as the CLI windows' editor bindings do.
    pub(super) fn submit_app_editor_requests(
        requests: Vec<runmat_plot::web::SelectedAppEditorRequest>,
        queue: &crate::context::RuntimeGraphicsCallbackQueue,
        execution: Option<&crate::context::GraphicsCallbackExecutionIngress>,
    ) {
        use runmat_value::{
            GraphicsAppEditorChange, GraphicsCallbackHostFailure, GraphicsCallbackResult,
        };
        let host_queue = queue.host_admission_token();
        for request in requests {
            let (event, reply) = request.into_parts();
            let terminal = matches!(event.change(), GraphicsAppEditorChange::Commit { .. });
            let Some(ingress) =
                crate::builtins::plotting::state::app_control::presented_editor_ingress(&event)
            else {
                // Dropping the reply reports the edit as not confirmed.
                continue;
            };
            match ingress.request_app_editor_with_execution(event, &host_queue, execution) {
                Ok(ticket) => reply.send(Box::pin(async move {
                    match ticket.await? {
                        GraphicsCallbackResult::AppEditor(result)
                            if terminal != result.is_draft() =>
                        {
                            Ok(result)
                        }
                        _ => Err(GraphicsCallbackHostFailure::InvalidResult),
                    }
                })),
                Err(error) => {
                    log::warn!(
                        "selected app editor input was not queued: {:?}",
                        error.error.failure
                    );
                }
            }
        }
    }

    pub fn render_current_scene(handle: u32) -> BuiltinResult<()> {
        debug!("plot-web: render_current_scene(handle={handle})");
        // If nothing is currently bound to this handle, try to claim the lowest-id unbound
        // surface. This ensures `drawnow()` / `pause()` can present even if the host hasn't
        // explicitly bound a surface yet.
        let needs_autobind = SURFACES.with(|slot| {
            let map = slot.try_borrow().map_err(|_| surface_owner_busy())?;
            Ok::<_, RuntimeError>(
                !map.values()
                    .any(|entry| entry.bound_target == Some(BoundSurfaceTarget::Figure(handle))),
            )
        })?;
        if needs_autobind {
            let maybe_unbound_surface = SURFACES.with(|slot| {
                let map = slot.try_borrow().map_err(|_| surface_owner_busy())?;
                Ok::<_, RuntimeError>(
                    map.iter()
                        .filter_map(|(surface_id, entry)| {
                            if entry.bound_target.is_none() {
                                Some(*surface_id)
                            } else {
                                None
                            }
                        })
                        .min(),
                )
            })?;
            if let Some(surface_id) = maybe_unbound_surface {
                // Bind without forcing a full re-prime here; present_surface will set last_revision.
                let _ = bind_surface_to_figure_impl(surface_id, handle);
            }
        }

        // Render any surfaces that are currently bound to this handle.
        let surface_ids: Vec<u32> = SURFACES.with(|slot| {
            Ok::<_, RuntimeError>(
                slot.try_borrow()
                    .map_err(|_| surface_owner_busy())?
                    .iter()
                    .filter_map(|(surface_id, entry)| {
                        if entry.bound_target == Some(BoundSurfaceTarget::Figure(handle)) {
                            Some(*surface_id)
                        } else {
                            None
                        }
                    })
                    .collect(),
            )
        })?;
        if surface_ids.is_empty() {
            // No bound surfaces; nothing to do.
            return Ok(());
        }
        for surface_id in surface_ids {
            // Use caching logic in present_surface so we avoid re-priming unless revision changed.
            present_surface_impl(surface_id)?;
        }
        Ok(())
    }

    pub fn invalidate_surface_revisions() {
        SURFACES.with(|slot| {
            let Ok(mut map) = slot.try_borrow_mut() else {
                // Only a frame in progress holds the map; it records its own
                // revision when it finishes or clears it when it fails.
                debug!("plot-web: revision invalidation skipped while the surface owner is busy");
                return;
            };
            for entry in map.values_mut() {
                entry.last_revision = None;
            }
        });
    }

    // expose type to outer module
    pub(super) use runmat_plot::web::WebRenderer as RendererType;

    fn convert_host_action(
        action: runmat_plot::web::WebSurfaceHostAction,
    ) -> PlotSurfaceHostAction {
        match action {
            runmat_plot::web::WebSurfaceHostAction::CreateFeaStudy => {
                PlotSurfaceHostAction::CreateFeaStudy
            }
        }
    }
}

#[cfg(not(runmat_surface_host))]
pub(crate) mod wasm {
    use super::*;

    pub struct RendererPlaceholder;

    pub(super) fn install_surface_impl(
        _surface_id: u32,
        _renderer: RendererPlaceholder,
    ) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn detach_surface_impl(_surface_id: u32) {}

    pub(super) fn figure_bound_to_surface_impl(
        _handle: u32,
        _receiver: &runmat_value::GraphicsReceiverRef,
    ) -> bool {
        false
    }

    pub(super) fn clear_closed_figure_surfaces_impl(_handle: u32) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub fn web_renderer_ready() -> bool {
        false
    }

    pub(super) use RendererPlaceholder as RendererType;

    pub(super) fn resize_surface_impl(
        _surface_id: u32,
        _width: u32,
        _height: u32,
        _pixels_per_point: f32,
    ) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub fn render_current_scene(_handle: u32) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub fn invalidate_surface_revisions() {}

    pub(super) fn bind_surface_to_figure_impl(_surface_id: u32, _handle: u32) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn present_surface_impl(_surface_id: u32) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn present_figure_on_surface_impl(
        _surface_id: u32,
        _handle: u32,
    ) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn present_geometry_scene_on_surface_impl(
        _surface_id: u32,
        _handle: u32,
        _scene: std::sync::Arc<runmat_plot::GeometryScene>,
    ) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn set_surface_presence_impl(
        _surface_id: u32,
        _frame: runmat_plot::collaboration::PresenceFrame,
    ) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }
    pub(super) fn capture_surface_pointer_impl(
        _surface_id: u32,
        _x: f32,
        _y: f32,
    ) -> BuiltinResult<Option<runmat_plot::collaboration::PointerPosition>> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn set_geometry_scene_presentation_impl(
        _surface_id: u32,
        _presentation: runmat_plot::GeometryScenePresentation,
    ) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn set_geometry_scene_view_overlay_layer_impl(
        _surface_id: u32,
        _layer: runmat_plot::ViewOverlayLayer,
    ) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn pick_geometry_scene_view_overlay_impl(
        _surface_id: u32,
        _x: f32,
        _y: f32,
        _tolerance_px: f32,
    ) -> BuiltinResult<Option<runmat_plot::ViewOverlayPick>> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn pick_geometry_scene_region_impl(
        _surface_id: u32,
        _x: f32,
        _y: f32,
        _mode: runmat_plot::GeometryScenePickMode,
    ) -> BuiltinResult<Option<runmat_plot::GeometryScenePickResult>> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn fit_surface_extents_impl(_surface_id: u32) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn reset_surface_camera_impl(_surface_id: u32) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn get_surface_camera_state_impl(
        _surface_id: u32,
    ) -> BuiltinResult<PlotSurfaceCameraState> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn set_surface_camera_state_impl(
        _surface_id: u32,
        _state: PlotSurfaceCameraState,
        _expected_target: Option<runmat_plot::collaboration::PresenceTarget>,
    ) -> BuiltinResult<()> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    /// Native hosts publish their palette here. Figures with ThemeMode
    /// 'auto' follow it, and their ThemeChangedFcn runs when it changes.
    pub(super) fn set_theme_config_impl(
        theme: runmat_plot::styling::PlotThemeConfig,
    ) -> BuiltinResult<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let previous =
                runmat_plot::styling::current_native_plot_theme_config().base_figure_palette();
            let current = theme.base_figure_palette();
            runmat_plot::styling::publish_native_plot_theme_config(theme).map_err(web_error)?;
            #[cfg(feature = "gui")]
            crate::builtins::plotting::state::request_host_palette_changed(previous, current);
            #[cfg(not(feature = "gui"))]
            let _ = (previous, current);
            Ok(())
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = theme;
            Err(web_error(ERR_PLOTTING_UNAVAILABLE))
        }
    }

    pub(super) fn current_theme_config_impl() -> runmat_plot::styling::PlotThemeConfig {
        #[cfg(not(target_arch = "wasm32"))]
        {
            runmat_plot::styling::current_native_plot_theme_config()
        }
        #[cfg(target_arch = "wasm32")]
        {
            runmat_plot::styling::PlotThemeConfig::default()
        }
    }

    pub(super) fn take_surface_host_actions_impl(
        _surface_id: u32,
    ) -> BuiltinResult<Vec<PlotSurfaceHostAction>> {
        Err(web_error(ERR_PLOTTING_UNAVAILABLE))
    }

    pub(super) fn take_surface_copied_text_impl(_surface_id: u32) -> Option<String> {
        None
    }
}

pub use wasm::invalidate_surface_revisions;
pub use wasm::render_current_scene;
pub use wasm::web_renderer_ready;

pub fn install_surface(surface_id: u32, renderer: wasm::RendererType) -> BuiltinResult<()> {
    wasm::install_surface_impl(surface_id, renderer)
}

/// Install a selected surface on a native layer owned by an embedding host
/// (Desktop's Figure pane). The renderer is the browser's: it draws plots on
/// the GPU and paints app controls with the shared overlay painter. Size is
/// in device pixels.
///
/// Returns the slot where each present leaves a copy of its finished frame,
/// for the still image the host shows while an overlay covers the layer, or
/// `None` when the layer cannot be read back.
#[cfg(all(runmat_surface_host, not(target_arch = "wasm32")))]
pub async fn install_native_surface(
    surface_id: u32,
    target: runmat_plot::web::NativeSurfaceTarget,
    width: u32,
    height: u32,
    pixels_per_point: f32,
) -> BuiltinResult<Option<runmat_plot::web::PresentedFrameSlot>> {
    use runmat_plot::web::{NativeCanvas, WebCanvas, WebRenderer, WebRendererOptions};
    let (width, height) = (width.max(1), height.max(1));
    let canvas = WebCanvas::Native(NativeCanvas::new(target, width, height));
    let options = WebRendererOptions {
        enable_overlay: true,
        ..WebRendererOptions::default()
    };
    let renderer = match runmat_plot::shared_wgpu_context() {
        Some(shared) => WebRenderer::with_shared_context(canvas, options, shared).await,
        None => WebRenderer::new(canvas, options).await,
    }
    .map_err(|error| {
        web_error(format!(
            "native plot surface {surface_id} could not start its renderer: {error}"
        ))
    })?;
    let mut renderer = renderer;
    let frames = renderer.keep_presented_frames();
    install_surface(surface_id, renderer)?;
    resize_surface(surface_id, width, height, pixels_per_point)?;
    Ok(frames)
}

pub fn detach_surface(surface_id: u32) {
    wasm::detach_surface_impl(surface_id)
}

/// True when a web surface presents this exact Figure.
pub fn figure_bound_to_surface(handle: u32, receiver: &runmat_value::GraphicsReceiverRef) -> bool {
    wasm::figure_bound_to_surface_impl(handle, receiver)
}

pub fn clear_closed_figure_surfaces(handle: u32) -> BuiltinResult<()> {
    wasm::clear_closed_figure_surfaces_impl(handle)
}

pub fn resize_surface(
    surface_id: u32,
    width: u32,
    height: u32,
    pixels_per_point: f32,
) -> BuiltinResult<()> {
    wasm::resize_surface_impl(surface_id, width, height, pixels_per_point)
}

pub fn bind_surface_to_figure(surface_id: u32, handle: u32) -> BuiltinResult<()> {
    wasm::bind_surface_to_figure_impl(surface_id, handle)
}

pub fn present_surface(surface_id: u32) -> BuiltinResult<()> {
    wasm::present_surface_impl(surface_id)
}

#[cfg(runmat_surface_host)]
pub fn handle_plot_surface_event(
    surface_id: u32,
    event: runmat_plot::core::PlotEvent,
) -> BuiltinResult<()> {
    wasm::handle_surface_event_impl(surface_id, event)
}

pub fn present_figure_on_surface(surface_id: u32, handle: u32) -> BuiltinResult<()> {
    wasm::present_figure_on_surface_impl(surface_id, handle)
}

pub fn present_geometry_scene_on_surface(
    surface_id: u32,
    handle: u32,
    scene: std::sync::Arc<runmat_plot::GeometryScene>,
) -> BuiltinResult<()> {
    wasm::present_geometry_scene_on_surface_impl(surface_id, handle, scene)
}

pub fn set_geometry_scene_presentation(
    surface_id: u32,
    presentation: runmat_plot::GeometryScenePresentation,
) -> BuiltinResult<()> {
    wasm::set_geometry_scene_presentation_impl(surface_id, presentation)
}

/// Replaces one view-overlay layer on a geometry-scene surface (see runmat_plot::ViewOverlayLayer).
pub fn set_geometry_scene_view_overlay_layer(
    surface_id: u32,
    layer: runmat_plot::ViewOverlayLayer,
) -> BuiltinResult<()> {
    wasm::set_geometry_scene_view_overlay_layer_impl(surface_id, layer)
}

/// The topmost view-overlay item with an id within `tolerance_px` CSS px of (`x`, `y`).
pub fn pick_geometry_scene_view_overlay(
    surface_id: u32,
    x: f32,
    y: f32,
    tolerance_px: f32,
) -> BuiltinResult<Option<runmat_plot::ViewOverlayPick>> {
    wasm::pick_geometry_scene_view_overlay_impl(surface_id, x, y, tolerance_px)
}

pub fn pick_geometry_scene_region(
    surface_id: u32,
    x: f32,
    y: f32,
    mode: runmat_plot::GeometryScenePickMode,
) -> BuiltinResult<Option<runmat_plot::GeometryScenePickResult>> {
    wasm::pick_geometry_scene_region_impl(surface_id, x, y, mode)
}

pub fn fit_surface_extents(surface_id: u32) -> BuiltinResult<()> {
    wasm::fit_surface_extents_impl(surface_id)
}

pub fn reset_surface_camera(surface_id: u32) -> BuiltinResult<()> {
    wasm::reset_surface_camera_impl(surface_id)
}

pub fn get_surface_camera_state(surface_id: u32) -> BuiltinResult<PlotSurfaceCameraState> {
    wasm::get_surface_camera_state_impl(surface_id)
}

pub fn set_surface_camera_state(
    surface_id: u32,
    state: PlotSurfaceCameraState,
    expected_target: Option<runmat_plot::collaboration::PresenceTarget>,
) -> BuiltinResult<()> {
    wasm::set_surface_camera_state_impl(surface_id, state, expected_target)
}

#[cfg(runmat_surface_host)]
pub fn configure_surface_viewer(
    surface_id: u32,
    navigation: runmat_plot::core::NavigationOptions,
    antialiasing: runmat_plot::core::Antialiasing,
) -> BuiltinResult<()> {
    wasm::configure_surface_viewer_impl(surface_id, navigation, antialiasing)
}

#[cfg(runmat_surface_host)]
pub fn surface_antialiasing_modes(
    surface_id: u32,
) -> BuiltinResult<Vec<runmat_plot::core::Antialiasing>> {
    wasm::surface_antialiasing_modes_impl(surface_id)
}

#[cfg(runmat_surface_host)]
pub fn handle_surface_trackpad_scroll(
    surface_id: u32,
    position: glam::Vec2,
    delta: glam::Vec2,
    modifiers: runmat_plot::core::interaction::Modifiers,
) -> BuiltinResult<()> {
    wasm::handle_surface_trackpad_scroll_impl(surface_id, position, delta, modifiers)
}

pub fn take_surface_host_actions(surface_id: u32) -> BuiltinResult<Vec<PlotSurfaceHostAction>> {
    wasm::take_surface_host_actions_impl(surface_id)
}

/// Text the surface's focused edit field copied or cut since the last call,
/// for the host to put on the clipboard.
pub fn take_surface_copied_text(surface_id: u32) -> Option<String> {
    wasm::take_surface_copied_text_impl(surface_id)
}

pub fn set_plot_theme_config(theme: runmat_plot::styling::PlotThemeConfig) -> BuiltinResult<()> {
    wasm::set_theme_config_impl(theme)
}

pub fn current_plot_theme_config() -> runmat_plot::styling::PlotThemeConfig {
    wasm::current_theme_config_impl()
}

/// Repaints this thread's selected surfaces in the palette a native host
/// published with `runmat_plot::styling::publish_native_plot_theme_config`.
/// A host that publishes from another thread calls this on the thread that
/// owns the surfaces (Desktop's runtime thread).
#[cfg(all(runmat_surface_host, not(target_arch = "wasm32")))]
pub fn refresh_surface_theme() -> BuiltinResult<()> {
    wasm::refresh_surface_theme_impl()
}

#[cfg(runmat_surface_host)]
fn convert_camera_state(state: runmat_plot::web::PlotSurfaceCameraState) -> PlotSurfaceCameraState {
    PlotSurfaceCameraState {
        active_axes: state.active_axes,
        axes: state
            .axes
            .into_iter()
            .map(|camera| PlotCameraState {
                position: camera.position,
                target: camera.target,
                up: camera.up,
                zoom: camera.zoom,
                aspect_ratio: camera.aspect_ratio,
                projection: match camera.projection {
                    runmat_plot::web::PlotCameraProjection::Perspective { fov, near, far } => {
                        PlotCameraProjection::Perspective { fov, near, far }
                    }
                    runmat_plot::web::PlotCameraProjection::Orthographic {
                        left,
                        right,
                        bottom,
                        top,
                        near,
                        far,
                    } => PlotCameraProjection::Orthographic {
                        left,
                        right,
                        bottom,
                        top,
                        near,
                        far,
                    },
                },
            })
            .collect(),
    }
}

#[cfg(runmat_surface_host)]
fn convert_camera_state_back(
    state: PlotSurfaceCameraState,
) -> runmat_plot::web::PlotSurfaceCameraState {
    runmat_plot::web::PlotSurfaceCameraState {
        active_axes: state.active_axes,
        axes: state
            .axes
            .into_iter()
            .map(|camera| runmat_plot::web::PlotCameraState {
                position: camera.position,
                target: camera.target,
                up: camera.up,
                zoom: camera.zoom,
                aspect_ratio: camera.aspect_ratio,
                projection: match camera.projection {
                    PlotCameraProjection::Perspective { fov, near, far } => {
                        runmat_plot::web::PlotCameraProjection::Perspective { fov, near, far }
                    }
                    PlotCameraProjection::Orthographic {
                        left,
                        right,
                        bottom,
                        top,
                        near,
                        far,
                    } => runmat_plot::web::PlotCameraProjection::Orthographic {
                        left,
                        right,
                        bottom,
                        top,
                        near,
                        far,
                    },
                },
            })
            .collect(),
    }
}

// No render_web_canvas wrapper; web presentation is surface-driven.

pub fn set_surface_presence(
    surface_id: u32,
    frame: runmat_plot::collaboration::PresenceFrame,
) -> BuiltinResult<()> {
    wasm::set_surface_presence_impl(surface_id, frame)
}
pub fn capture_surface_pointer(
    surface_id: u32,
    x: f32,
    y: f32,
) -> BuiltinResult<Option<runmat_plot::collaboration::PointerPosition>> {
    wasm::capture_surface_pointer_impl(surface_id, x, y)
}

#[cfg(all(test, runmat_surface_host, not(target_arch = "wasm32")))]
mod host_theme_tests {
    use runmat_plot::styling::{publish_native_plot_theme_config, PlotThemeConfig, ThemeVariant};

    /// Desktop publishes its palette from a command thread while apps run on the runtime
    /// thread. The runtime thread's app defaults (container backgrounds, text) and surfaces
    /// read that one palette, so a theme switch reaches a mounted app.
    #[test]
    fn a_palette_published_on_another_thread_reaches_the_runtime_thread() {
        for variant in [
            ThemeVariant::ClassicLight,
            ThemeVariant::ModernDark,
            ThemeVariant::ClassicLight,
        ] {
            let published = PlotThemeConfig {
                variant,
                ..PlotThemeConfig::default()
            };
            let sent = published.clone();
            std::thread::spawn(move || publish_native_plot_theme_config(sent).unwrap())
                .join()
                .unwrap();
            let seen = super::current_plot_theme_config();
            assert_eq!(seen.variant, variant);
            assert_eq!(
                seen.container_background_srgb(),
                published.container_background_srgb()
            );
            assert_eq!(seen.text_srgb(), published.text_srgb());
            // No surface on this thread: nothing to repaint.
            super::refresh_surface_theme().unwrap();
        }
        // The runtime's own setter publishes to the same palette other threads read.
        super::set_plot_theme_config(PlotThemeConfig {
            variant: ThemeVariant::ModernDark,
            ..PlotThemeConfig::default()
        })
        .unwrap();
        let read = std::thread::spawn(runmat_plot::styling::current_native_plot_theme_config)
            .join()
            .unwrap();
        assert_eq!(read.variant, ThemeVariant::ModernDark);
        // Leave the default palette for other tests.
        publish_native_plot_theme_config(PlotThemeConfig::default()).unwrap();
    }
}
