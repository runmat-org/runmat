//! Exact selected normal-window placement on the AppKit event-loop thread.

use super::*;
use geometry::macos;
use objc2_foundation::NSPoint;
use winit::window::Window;

/// Selected-screen placements for a normal AppKit window. Documented
/// offset units and offscreen/maximized behavior require separate admission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AppKitMovePlacement {
    North,
    South,
    East,
    West,
    Northeast,
    Northwest,
    Southeast,
    Southwest,
    Center,
    Onscreen,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AppKitMoveReceipt {
    pub display_id: u32,
    pub before: AppKitScreenRect,
    pub after: AppKitScreenRect,
}

#[derive(Debug, thiserror::Error)]
pub enum AppKitMoveError {
    #[error(transparent)]
    Geometry(#[from] WindowGeometryError),
    #[error("the selected native window move lost its dispatch authority")]
    SelectionExpired,
    #[error("native placement requires a visible normal AppKit window")]
    WindowMode,
    #[error("AppKit did not select a screen for the window")]
    NoScreen,
    #[error("the native window does not fit on the selected screen's work area")]
    DoesNotFit,
    #[error("requested window placement exceeds the AppKit window-server coordinate range")]
    OutsideAppKitRange,
    #[error("AppKit did not acknowledge the exact requested placement")]
    NotAcknowledged,
}

fn target_origin(
    area: AppKitMonitorWorkArea,
    placement: AppKitMovePlacement,
) -> Result<[f64; 2], AppKitMoveError> {
    let [width, height] = area.window_frame.size;
    let [left, bottom] = area.usable.origin;
    let [usable_width, usable_height] = area.usable.size;
    if width > usable_width || height > usable_height {
        return Err(AppKitMoveError::DoesNotFit);
    }
    let right = left + (usable_width - width);
    let top = bottom + (usable_height - height);
    let middle = left.midpoint(right);
    let center = bottom.midpoint(top);
    let origin = match placement {
        AppKitMovePlacement::North => [middle, top],
        AppKitMovePlacement::South => [middle, bottom],
        AppKitMovePlacement::East => [right, center],
        AppKitMovePlacement::West => [left, center],
        AppKitMovePlacement::Northeast => [right, top],
        AppKitMovePlacement::Northwest => [left, top],
        AppKitMovePlacement::Southeast => [right, bottom],
        AppKitMovePlacement::Southwest => [left, bottom],
        AppKitMovePlacement::Center => [middle, center],
        AppKitMovePlacement::Onscreen => {
            let [x, y] = area.window_frame.origin;
            [x.clamp(left, right), y.clamp(bottom, top)]
        }
    };
    // NSWindow.setFrameOrigin documents a window-server limit of ±16,000
    // screen points. Refuse out-of-range placements before calling it.
    if origin
        .into_iter()
        .any(|point| !(-16_000.0..=16_000.0).contains(&point))
    {
        return Err(AppKitMoveError::OutsideAppKitRange);
    }
    Ok(origin)
}

fn apply_window(
    window: &Window,
    placement: AppKitMovePlacement,
    claim: impl FnOnce() -> bool,
) -> Result<AppKitMoveReceipt, AppKitMoveError> {
    macos::with_window(window, |window| {
        let current = || {
            let (mode, area) = macos::window_screen(window)?;
            if mode != AppKitWindowMode::Normal || !window.isVisible() || window.isMiniaturized() {
                return Err(AppKitMoveError::WindowMode);
            }
            area.ok_or(AppKitMoveError::NoScreen)
        };
        let before = current()?;
        let [x, y] = target_origin(before, placement)?;
        if current()? != before {
            return Err(WindowGeometryError::Unstable.into());
        }
        if !claim() {
            return Err(AppKitMoveError::SelectionExpired);
        }
        // SAFETY: with_window retained the exact, main-thread AppKit window.
        // The usable screen bounds and window extent produced this finite
        // bottom-left point. The Runtime has now admitted the native effect.
        unsafe { window.setFrameOrigin(NSPoint::new(x, y)) };
        let after = current().map_err(|_| AppKitMoveError::NotAcknowledged)?;
        if after.display_id != before.display_id
            || after.usable != before.usable
            || after.screen_backing_scale != before.screen_backing_scale
            || after.window_frame.origin != [x, y]
            || after.window_frame.size != before.window_frame.size
        {
            return Err(AppKitMoveError::NotAcknowledged);
        }
        Ok(AppKitMoveReceipt {
            display_id: after.display_id,
            before: before.window_frame,
            after: after.window_frame,
        })
    })?
}

type AuthorizeDispatch = Box<dyn FnOnce(&dyn Fn() -> bool) -> bool + Send>;

pub(in crate::gui) struct AppKitMoveCommand {
    target: FrameTarget,
    selection: SelectedFrameScene,
    placement: AppKitMovePlacement,
    authorize: Option<AuthorizeDispatch>,
    result: Option<oneshot::Sender<Result<AppKitMoveReceipt, AppKitMoveError>>>,
    state: Arc<FrameState>,
}

impl AppKitMoveCommand {
    pub(in crate::gui) fn window_id(&self) -> Option<WindowId> {
        self.target.window_id()
    }

    pub(in crate::gui) fn apply(
        self,
        lifetime: &Arc<std::sync::atomic::AtomicBool>,
        presented: Option<&SelectedFrameScene>,
        window: &Window,
    ) {
        self.execute(lifetime, presented, |placement, claim| {
            apply_window(window, placement, claim)
        });
    }

    fn execute(
        mut self,
        lifetime: &Arc<std::sync::atomic::AtomicBool>,
        presented: Option<&SelectedFrameScene>,
        apply: impl FnOnce(
            AppKitMovePlacement,
            &mut dyn FnMut() -> bool,
        ) -> Result<AppKitMoveReceipt, AppKitMoveError>,
    ) {
        let result = if self.state.0.load(Ordering::Acquire) == RETIRED {
            return;
        } else if !self.target.matches_window_lifetime(lifetime) {
            Err(WindowGeometryError::WindowClosed.into())
        } else if !presented.is_some_and(|scene| scene.shares_selection(&self.selection)) {
            Err(WindowGeometryError::SceneMismatch.into())
        } else {
            let mut authorize = self.authorize.take();
            let mut claim = || {
                authorize.take().is_some_and(|authorize| {
                    authorize(&|| {
                        self.target.matches_window_lifetime(lifetime) && self.state.begin()
                    })
                })
            };
            apply(self.placement, &mut claim)
        };
        if result.is_ok() {
            self.state.presented();
        }
        let _ = self
            .result
            .take()
            .expect("native move owns a receipt")
            .send(result);
    }
}

impl Drop for AppKitMoveCommand {
    fn drop(&mut self) {
        self.state.abandon();
    }
}

impl FramePort {
    /// Prepare a lazy move for this exact window and presented scene. The
    /// Runtime issuer checks its live scene and claims native dispatch in
    /// one critical section; no Cocoa call runs under the Runtime lock.
    pub fn move_appkit_window(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        placement: AppKitMovePlacement,
        authorize: impl FnOnce(&dyn Fn() -> bool) -> bool + Send + 'static,
    ) -> AppKitMoveTicket {
        let (result, receiver) = oneshot::channel();
        let state = Arc::new(FrameState::default());
        AppKitMoveTicket {
            sender: Arc::clone(&self.sender),
            command: Some(AppKitMoveCommand {
                target: FrameTarget::Window {
                    id: self.window_id,
                    lifetime: Arc::clone(&self.close_signal),
                },
                selection: SelectedFrameScene {
                    figure: figure.clone(),
                    scene: scene.clone(),
                },
                placement,
                authorize: Some(Box::new(authorize)),
                result: Some(result),
                state: Arc::clone(&state),
            }),
            receiver,
            state,
        }
    }
}

/// Abandonment prevents a queued mutation. A dispatched move remains
/// indeterminate until the host verifies the exact applied frame.
pub struct AppKitMoveTicket {
    sender: Arc<dyn FrameCommandSender>,
    command: Option<AppKitMoveCommand>,
    receiver: oneshot::Receiver<Result<AppKitMoveReceipt, AppKitMoveError>>,
    state: Arc<FrameState>,
}

impl AppKitMoveTicket {
    pub fn abandon(&self) -> FrameDisposition {
        self.state.abandon()
    }
}

impl Future for AppKitMoveTicket {
    type Output = Result<AppKitMoveReceipt, AppKitMoveError>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        if let Some(command) = self.command.take() {
            if self
                .sender
                .send(NativeWindowRequest::AppKitMove(command))
                .is_err()
            {
                self.state.abandon();
                return Poll::Ready(Err(WindowGeometryError::WindowClosed.into()));
            }
        }
        match Pin::new(&mut self.receiver).poll(context) {
            Poll::Ready(Ok(result)) => Poll::Ready(result),
            Poll::Ready(Err(_)) => Poll::Ready(Err(WindowGeometryError::WindowClosed.into())),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for AppKitMoveTicket {
    fn drop(&mut self) {
        self.state.abandon();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::GraphicsReceiverKind;
    use std::sync::atomic::AtomicBool;

    fn rect(origin: [f64; 2], size: [f64; 2]) -> AppKitScreenRect {
        AppKitScreenRect { origin, size }
    }

    #[test]
    fn appkit_normal_window_anchors_use_the_usable_area_and_onscreen_clamps_nearest() {
        use AppKitMovePlacement::*;
        let area = AppKitMonitorWorkArea {
            display_id: 2,
            screen: rect([-900.0, -500.0], [900.0, 850.0]),
            usable: rect([-880.0, -460.0], [860.0, 800.0]),
            window_frame: rect([-900.0, 100.0], [360.0, 300.0]),
            window_content: rect([-897.0, 100.0], [354.0, 280.0]),
            screen_backing_scale: 2.0,
            window_backing_scale: 2.0,
            window_mode: AppKitWindowMode::Normal,
        };
        for (placement, expected) in [
            (North, [-630.0, 40.0]),
            (South, [-630.0, -460.0]),
            (East, [-380.0, -210.0]),
            (West, [-880.0, -210.0]),
            (Northeast, [-380.0, 40.0]),
            (Northwest, [-880.0, 40.0]),
            (Southeast, [-380.0, -460.0]),
            (Southwest, [-880.0, -460.0]),
            (Center, [-630.0, -210.0]),
            (Onscreen, [-880.0, 40.0]),
        ] {
            assert_eq!(
                target_origin(area, placement).unwrap(),
                expected,
                "{placement:?}"
            );
        }
        assert!(matches!(
            target_origin(
                AppKitMonitorWorkArea {
                    window_frame: rect(area.window_frame.origin, [900.0, 300.0]),
                    ..area
                },
                Onscreen
            ),
            Err(AppKitMoveError::DoesNotFit)
        ));
        assert!(matches!(
            target_origin(
                AppKitMonitorWorkArea {
                    usable: rect([-16_001.0, 0.0], area.usable.size),
                    ..area
                },
                West
            ),
            Err(AppKitMoveError::OutsideAppKitRange)
        ));
    }

    #[test]
    fn appkit_move_requires_current_registry_claim_and_acknowledged_dispatch() {
        let lifetime = Arc::new(AtomicBool::new(false));
        let selection = SelectedFrameScene {
            figure: GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 7 }, 1),
            scene: GraphicsSceneLease::candidate(7),
        };
        let prepare = |authorize: AuthorizeDispatch| {
            let state = Arc::new(FrameState::default());
            let (result, receiver) = oneshot::channel();
            let command = AppKitMoveCommand {
                target: FrameTarget::Window {
                    id: WindowId::dummy(),
                    lifetime: Arc::clone(&lifetime),
                },
                selection: selection.clone(),
                placement: AppKitMovePlacement::West,
                authorize: Some(authorize),
                result: Some(result),
                state: Arc::clone(&state),
            };
            (command, receiver, state)
        };
        let (command, response, state) = prepare(Box::new(|_| false));
        command.execute(&lifetime, Some(&selection), |_, claim| {
            assert!(!claim());
            Err(AppKitMoveError::SelectionExpired)
        });
        assert!(matches!(
            futures::executor::block_on(response).unwrap(),
            Err(AppKitMoveError::SelectionExpired)
        ));
        assert_eq!(state.disposition(), FrameDisposition::NotPublished);

        let (command, _, state) = prepare(Box::new(|claim| claim()));
        assert_eq!(state.abandon(), FrameDisposition::NotPublished);
        command.execute(&lifetime, Some(&selection), |_, _| {
            panic!("abandoned native move")
        });

        let (command, response, state) = prepare(Box::new(|claim| claim()));
        command.execute(&lifetime, Some(&selection), |_, claim| {
            assert!(claim());
            Err(AppKitMoveError::NotAcknowledged)
        });
        assert!(matches!(
            futures::executor::block_on(response).unwrap(),
            Err(AppKitMoveError::NotAcknowledged)
        ));
        assert_eq!(state.abandon(), FrameDisposition::Indeterminate);

        let (command, response, state) = prepare(Box::new(|claim| claim()));
        let receipt = AppKitMoveReceipt {
            display_id: 2,
            before: rect([-100.0, 10.0], [60.0, 60.0]),
            after: rect([-900.0, 10.0], [60.0, 60.0]),
        };
        command.execute(&lifetime, Some(&selection), |placement, claim| {
            assert_eq!(placement, AppKitMovePlacement::West);
            assert!(claim());
            assert!(!claim());
            Ok(receipt)
        });
        assert_eq!(
            futures::executor::block_on(response).unwrap().unwrap(),
            receipt
        );
        assert_eq!(state.abandon(), FrameDisposition::Published);
    }
}
