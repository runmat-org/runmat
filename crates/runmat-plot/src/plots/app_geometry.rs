//! Runtime-only layout samples from a presented app viewport.

#[cfg(any(feature = "egui-overlay", test))]
use super::app_control::MAX_APP_CONTROLS_PER_FIGURE;
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};

/// Parent-relative logical pixels: left, bottom, width, height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AppControlGeometry {
    pub position: [f64; 4],
    pub inner_position: Option<[f64; 4]>,
}

/// A renderer's bounded observation, without presentation authority.
#[derive(Debug, Default)]
pub struct AppFrameGeometry {
    measured: Vec<(u32, AppControlGeometry)>,
    input_regions: Vec<(u32, [f32; 4])>,
}

impl AppFrameGeometry {
    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn record(&mut self, slot: u32, geometry: AppControlGeometry) {
        let valid =
            |rect: [f64; 4]| rect.iter().all(|x| x.is_finite()) && rect[2] >= 0.0 && rect[3] >= 0.0;
        if (slot as usize) < MAX_APP_CONTROLS_PER_FIGURE
            && valid(geometry.position)
            && geometry.inner_position.is_none_or(valid)
            && self.get(slot).is_none()
        {
            self.measured.push((slot, geometry));
        }
    }

    pub fn get(&self, slot: u32) -> Option<AppControlGeometry> {
        self.measured
            .iter()
            .find_map(|&(measured, geometry)| (measured == slot).then_some(geometry))
    }

    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn record_input(&mut self, slot: u32, rect: [f32; 4]) {
        if (slot as usize) < MAX_APP_CONTROLS_PER_FIGURE
            && rect.iter().all(|v| v.is_finite())
            && rect[2] > rect[0]
            && rect[3] > rect[1]
            && !self.input_regions.iter().any(|&(owner, _)| owner == slot)
        {
            self.input_regions.push((slot, rect));
        }
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn input_regions(&self) -> impl Iterator<Item = [f32; 4]> + '_ {
        self.input_regions.iter().map(|&(_, rect)| rect)
    }
}

/// One presentable surface. The host invalidates it on resize, scale change,
/// rebind, clear or retirement, before applying the viewport change.
#[derive(Clone, Debug, Default)]
pub struct AppGeometrySurface(Arc<SurfaceState>);

#[derive(Debug, Default)]
struct SurfaceState(Mutex<Option<Frame>>);

impl Drop for SurfaceState {
    fn drop(&mut self) {
        if let Some(frame) = self.0.get_mut().expect("app geometry surface poisoned") {
            frame.input.live.store(false, Ordering::Release);
        }
    }
}

#[derive(Debug)]
struct Frame {
    attempt: Arc<()>,
    figure: GraphicsReceiverRef,
    scene: GraphicsSceneLease,
    presented: Option<AppFrameGeometry>,
    input: Arc<InputIdentity>,
}

#[derive(Debug)]
struct InputIdentity {
    live: AtomicBool,
    epoch: u64,
}

impl InputIdentity {
    fn issue() -> Arc<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Arc::new(Self {
            live: AtomicBool::new(true),
            epoch: NEXT.fetch_add(1, Ordering::Relaxed),
        })
    }
}

/// A presenter can acknowledge only the frame this surface started.
#[must_use]
pub struct AppGeometryAttempt {
    id: Arc<()>,
    /// Whether the same selected scene had a presentation before this attempt.
    input_epoch: Option<u64>,
}

impl AppGeometryAttempt {
    #[cfg(feature = "egui-overlay")]
    pub(crate) fn input_epoch(&self) -> Option<u64> {
        self.input_epoch
    }
}

/// A user gesture produced by a presentable, exact Figure surface. The
/// selected runtime still verifies the scene, receiver and callback claim.
#[derive(Clone, Debug)]
pub struct AppControlGesture {
    figure: GraphicsReceiverRef,
    scene: GraphicsSceneLease,
    slot: u32,
    input: Arc<InputIdentity>,
}

impl AppControlGesture {
    pub fn figure(&self) -> &GraphicsReceiverRef {
        &self.figure
    }

    pub fn scene(&self) -> &GraphicsSceneLease {
        &self.scene
    }

    pub fn slot(&self) -> u32 {
        self.slot
    }

    pub fn is_live(&self) -> bool {
        self.input.live.load(Ordering::Acquire)
    }
}

impl AppGeometrySurface {
    pub fn invalidate(&self) {
        if let Some(frame) = self
            .0
             .0
            .lock()
            .expect("app geometry surface poisoned")
            .take()
        {
            frame.input.live.store(false, Ordering::Release);
        }
    }

    pub fn begin(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> Option<AppGeometryAttempt> {
        if figure.kind()
            != (GraphicsReceiverKind::Figure {
                figure: scene.figure(),
            })
        {
            return None;
        }
        let attempt = Arc::new(());
        let mut current = self.0 .0.lock().expect("app geometry surface poisoned");
        let input = current.take().and_then(|previous| {
            if previous.figure.shares_lease(figure)
                && previous.scene.shares_lease(scene)
                && previous.presented.is_some()
            {
                Some(previous.input)
            } else {
                previous.input.live.store(false, Ordering::Release);
                None
            }
        });
        let input_epoch = input.as_ref().map(|identity| identity.epoch);
        *current = Some(Frame {
            attempt: attempt.clone(),
            figure: figure.clone(),
            scene: scene.clone(),
            presented: None,
            input: input.unwrap_or_else(InputIdentity::issue),
        });
        Some(AppGeometryAttempt {
            id: attempt,
            input_epoch,
        })
    }

    /// Acknowledge only after the selected pixels were presented.
    pub fn presented(&self, attempt: AppGeometryAttempt, geometry: AppFrameGeometry) -> bool {
        self.finish_attempt(attempt, geometry, None).is_some()
    }

    /// Issue the gesture only after the painter's own frame presented, and
    /// never from the first frame of a new selection, resize or rebind.
    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn presented_with_gesture(
        &self,
        attempt: AppGeometryAttempt,
        geometry: AppFrameGeometry,
        slot: Option<u32>,
    ) -> Option<AppControlGesture> {
        self.finish_attempt(attempt, geometry, slot).flatten()
    }

    fn finish_attempt(
        &self,
        attempt: AppGeometryAttempt,
        geometry: AppFrameGeometry,
        slot: Option<u32>,
    ) -> Option<Option<AppControlGesture>> {
        let mut frame = self.0 .0.lock().expect("app geometry surface poisoned");
        let current = frame
            .as_mut()
            .filter(|frame| Arc::ptr_eq(&frame.attempt, &attempt.id))?;
        let issued = slot.filter(|&slot| {
            attempt.input_epoch.is_some()
                && geometry
                    .input_regions
                    .iter()
                    .any(|&(owner, _)| owner == slot)
        });
        current.presented = Some(geometry);
        Some(issued.map(|slot| AppControlGesture {
            figure: current.figure.clone(),
            scene: current.scene.clone(),
            slot,
            input: current.input.clone(),
        }))
    }

    /// The caller separately verifies the exact Figure, scene and child in
    /// its selected registry; a slot number alone cannot grant access.
    pub fn read(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        slot: u32,
    ) -> Option<AppControlGeometry> {
        let frame = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = frame.as_ref()?;
        if !frame.figure.shares_lease(figure) || !frame.scene.shares_lease(scene) {
            return None;
        }
        frame.presented.as_ref()?.get(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presentation_is_exact_to_surface_attempt_figure_and_scene() {
        let surface = AppGeometrySurface::default();
        let kind = GraphicsReceiverKind::Figure { figure: 4 };
        let figure = GraphicsReceiverRef::issued(kind, 1);
        let scene = GraphicsSceneLease::candidate(4);
        let geometry = AppControlGeometry {
            position: [15.0, 20.0, 100.0, 50.0],
            inner_position: None,
        };
        let sample = || {
            let mut sample = AppFrameGeometry::default();
            sample.record(3, geometry);
            sample.record_input(3, [0.0, 0.0, 100.0, 50.0]);
            sample
        };
        let before_resize = surface.begin(&figure, &scene).unwrap();
        assert!(surface.read(&figure, &scene, 3).is_none());
        surface.invalidate();
        let after_resize = surface.begin(&figure, &scene).unwrap();
        assert!(!surface.presented(before_resize, sample()));
        let other = AppGeometrySurface::default();
        assert!(!surface.presented(other.begin(&figure, &scene).unwrap(), sample()));
        assert!(surface
            .presented_with_gesture(after_resize, sample(), Some(3))
            .is_none());
        assert_eq!(surface.read(&figure, &scene, 3), Some(geometry));
        assert!(surface
            .read(&GraphicsReceiverRef::issued(kind, 1), &scene, 3)
            .is_none());
        assert!(surface
            .read(&figure, &GraphicsSceneLease::candidate(4), 3)
            .is_none());
        assert!(surface.read(&figure, &scene, 2).is_none());
        let wrong_slot = surface.begin(&figure, &scene).unwrap();
        assert!(surface
            .presented_with_gesture(wrong_slot, sample(), Some(2))
            .is_none());
        let ready = surface.begin(&figure, &scene).unwrap();
        let gesture = surface
            .presented_with_gesture(ready, sample(), Some(3))
            .unwrap();
        assert!(gesture.is_live());
        assert_eq!(gesture.slot(), 3);
        assert!(gesture.figure().shares_lease(&figure));
        assert!(gesture.scene().shares_lease(&scene));
        let redraw = surface.begin(&figure, &scene).unwrap();
        assert!(surface.presented(redraw, sample()));
        assert!(
            gesture.is_live(),
            "same-scene redraw preserves pending input"
        );
        surface.invalidate();
        assert!(!gesture.is_live());
        assert!(surface.read(&figure, &scene, 3).is_none());
    }
}
