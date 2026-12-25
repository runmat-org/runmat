use super::*;
use crate::context::web_surface_routes::{SurfaceRoutes, MAX_WEB_APP_SURFACES};
#[test]
fn selected_surface_lifetime_cannot_rebind_to_same_numeric_id_or_foreign_runtime() {
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        cancellation.token(),
    );
    let foreign = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let installed = Rc::new(());
    let binding = Rc::new(WebSurfaceBinding::default());
    let port = WebSurfacePresentationPort {
        surface: 7,
        lifetime: Rc::downgrade(&installed),
        #[cfg(runmat_surface_host)]
        frame_owner: Rc::new(()),
        selected: RefCell::new(ExactBinding {
            binding: Rc::downgrade(&binding),
            receiver: Some(runmat_value::GraphicsReceiverRef::issued(
                runmat_value::GraphicsReceiverKind::Figure { figure: 7 },
                1,
            )),
            reservation: None,
            watch: Weak::new(),
        }),
        fresh_origin: false,
        context: runtime.local_identity(),
        retired: std::cell::Cell::new(false),
    };
    assert_eq!(port.surface_id(), 7);
    assert!(port.validate(&runtime, &installed, &binding).is_ok());
    assert!(port.validate(&foreign, &installed, &binding).is_err());
    let rebound = Rc::new(WebSurfaceBinding::default());
    assert!(
        port.validate(&runtime, &installed, &rebound).is_err(),
        "A to B to A cannot revive the selected binding"
    );
    assert_eq!(
        port.receiver().unwrap().kind(),
        runmat_value::GraphicsReceiverKind::Figure { figure: 7 }
    );
    let replacement = Rc::new(());
    assert!(port.validate(&runtime, &replacement, &binding).is_err());
    let retired = WebSurfacePresentationPort {
        surface: 7,
        lifetime: Rc::downgrade(&installed),
        #[cfg(runmat_surface_host)]
        frame_owner: Rc::new(()),
        selected: RefCell::new(ExactBinding {
            binding: Rc::downgrade(&binding),
            receiver: port.receiver(),
            reservation: None,
            watch: Weak::new(),
        }),
        fresh_origin: false,
        context: runtime.local_identity(),
        retired: std::cell::Cell::new(false),
    };
    retired.retire();
    assert!(retired.validate(&runtime, &installed, &binding).is_err());
    let reservation = Rc::new(());
    let reservation_weak = Rc::downgrade(&reservation);
    let installed_b = Rc::new(());
    let fresh = WebSurfacePresentationPort {
        surface: 8,
        lifetime: Rc::downgrade(&installed_b),
        #[cfg(runmat_surface_host)]
        frame_owner: Rc::new(()),
        selected: RefCell::new(ExactBinding {
            binding: Rc::downgrade(&binding),
            receiver: None,
            reservation: Some(reservation),
            watch: Weak::new(),
        }),
        fresh_origin: true,
        context: runtime.local_identity(),
        retired: std::cell::Cell::new(false),
    };
    assert!(fresh.receiver().is_none());
    assert!(fresh.reserve_matches(&reservation_weak));
    assert!(!fresh.reserve_matches(&Rc::downgrade(&Rc::new(()))));
    let (port, fresh) = (Rc::new(port), Rc::new(fresh));
    let mut routes = SurfaceRoutes::new(Some((port.surface_id(), port.clone())));
    let opening = routes.begin_opening().unwrap();
    assert!(routes.begin_opening().is_none());
    assert!(!routes.install_provisional(&opening, port.surface_id(), fresh.clone()));
    assert!(routes.install_provisional(&opening, fresh.surface_id(), fresh.clone()));
    assert!(routes.live(fresh.surface_id()).is_none());
    assert!(Rc::ptr_eq(routes.provisional().unwrap(), &fresh));
    assert!(Rc::ptr_eq(routes.live(port.surface_id()).unwrap(), &port));
    assert!(port.validate(&runtime, &installed, &binding).is_ok());
    let receiver = runmat_value::GraphicsReceiverRef::issued(
        runmat_value::GraphicsReceiverKind::Figure { figure: 8 },
        2,
    );
    fresh.bind_first_scene(&rebound, receiver.clone());
    assert!(reservation_weak.upgrade().is_none());
    assert!(fresh.receiver().unwrap().shares_lease(&receiver));
    assert!(fresh.validate(&runtime, &installed_b, &binding).is_err());
    assert!(fresh.validate(&runtime, &installed, &rebound).is_err());
    assert!(fresh.validate(&runtime, &installed_b, &rebound).is_ok());
    assert!(fresh.validate(&foreign, &installed_b, &rebound).is_err());
    assert!(
        routes.live(fresh.surface_id()).is_none(),
        "first paint alone does not publish a route"
    );
    assert!(!routes.publish(&opening, &port));
    assert!(routes.publish(&opening, &fresh));
    assert_eq!(routes.live_routes().count(), 2);
    assert!(routes.remove_live(port.surface_id(), &fresh).is_none());
    let closed = routes.remove_live(port.surface_id(), &port).unwrap();
    closed.retire();
    assert!(routes.live(port.surface_id()).is_none());
    assert!(Rc::ptr_eq(routes.live(fresh.surface_id()).unwrap(), &fresh));
    assert!(fresh.validate(&runtime, &installed_b, &rebound).is_ok());
    assert!(port.validate(&runtime, &installed, &binding).is_err());
    cancellation.cancel(runmat_execution::CancellationReason::User);
    assert!(port.validate(&runtime, &installed, &binding).is_err());
    drop(installed);
    assert!(port.lifetime.upgrade().is_none());
    assert!(port.validate(&runtime, &replacement, &binding).is_err());
}

#[test]
fn web_route_capacity_and_abandonment_preserve_the_old_owner() {
    let mut routes = SurfaceRoutes::new(None::<(u32, Rc<()>)>);
    let expired = routes.begin_opening().unwrap();
    let cancelled = Rc::new(());
    assert!(routes.install_provisional(&expired, 0, cancelled.clone()));
    assert!(Rc::ptr_eq(
        &routes.remove_provisional(&cancelled).unwrap(),
        &cancelled
    ));
    let replacement = routes.begin_opening().unwrap();
    let current = Rc::new(());
    assert!(routes.install_provisional(&replacement, 0, current.clone()));
    assert!(routes.abandon_opening(&expired).is_none());
    assert!(!routes.publish(&expired, &current));
    assert!(routes.owns_provisional(&replacement, &current));
    assert!(routes.publish(&replacement, &current));
    for surface in 1..MAX_WEB_APP_SURFACES as u32 {
        let token = routes.begin_opening().unwrap();
        let route = Rc::new(());
        assert!(routes.install_provisional(&token, surface, route.clone()));
        assert!(routes.begin_opening().is_none());
        assert!(routes.publish(&token, &route));
    }
    assert!(routes.begin_opening().is_none());
    let original = routes.remove_live(0, &current).unwrap();
    assert!(Rc::ptr_eq(&current, &original));
    let spare = routes.begin_opening().unwrap();
    assert!(routes.install_provisional(&spare, 0, current.clone()));
    assert_eq!(routes.drain().count(), MAX_WEB_APP_SURFACES);
    assert!(routes.live(0).is_none());
    assert!(!routes.owns_provisional(&spare, &current));
}

#[test]
fn selected_canvas_loss_is_sticky_but_committed_figure_close_is_not_canvas_loss() {
    use crate::builtins::plotting::{
        state::{close_figure, figure_graphics_receiver, new_figure_handle, reset_plot_state},
        tests::lock_plot_registry,
    };
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    #[derive(Default)]
    struct WakeCount(AtomicUsize);
    impl futures::task::ArcWake for WakeCount {
        fn wake_by_ref(wake: &Arc<Self>) {
            wake.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    let _registry = lock_plot_registry();
    reset_plot_state();
    let wakes = Arc::new(WakeCount::default());
    let waker = futures::task::waker(wakes.clone());
    let mut cx = Context::from_waker(&waker);
    for detach_first in [true, false] {
        let figure = new_figure_handle();
        let receiver = figure_graphics_receiver(figure).unwrap().unwrap();
        let binding = Rc::new(WebSurfaceBinding::default());
        let watch = binding.watch(receiver.clone(), Box::new(|| false)).unwrap();
        assert!(binding.watch(receiver.clone(), Box::new(|| false)).is_err());
        assert!(watch.poll_loss(&mut cx).is_pending());
        let previous_wakes = wakes.0.load(Ordering::Relaxed);
        if detach_first {
            drop(binding.retire());
            assert_eq!(wakes.0.load(Ordering::Relaxed), previous_wakes + 1);
            close_figure(Some(figure)).unwrap();
            assert!(
                watch.poll_loss(&mut cx).is_ready(),
                "later close cannot replace canvas loss"
            );
        } else {
            close_figure(Some(figure)).unwrap();
            assert!(binding.retire().is_none());
            assert_eq!(wakes.0.load(Ordering::Relaxed), previous_wakes);
            assert!(
                watch.poll_loss(&mut cx).is_pending(),
                "the Figure observer owns completion"
            );
        }
        assert!(super::super::super::state::figure_receiver_retired(
            &receiver
        ));
    }

    let figure = new_figure_handle();
    let receiver = figure_graphics_receiver(figure).unwrap().unwrap();
    let binding = Rc::new(WebSurfaceBinding::default());
    let committed = Rc::new(Cell::new(false));
    let probe = Rc::clone(&committed);
    let watch = binding
        .watch(receiver, Box::new(move || probe.get()))
        .unwrap();
    assert!(watch.poll_loss(&mut cx).is_pending());
    committed.set(true);
    assert!(
        binding.retire().is_none(),
        "an earlier property/child result wins"
    );
    assert!(watch.poll_loss(&mut cx).is_pending());
    close_figure(Some(figure)).unwrap();
}
