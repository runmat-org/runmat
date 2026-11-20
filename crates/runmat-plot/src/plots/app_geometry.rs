//! Runtime-only layout samples from a presented app viewport.

#[cfg(any(feature = "egui-overlay", test))]
use super::app_control::MAX_APP_CONTROLS_PER_FIGURE;
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease};
use std::sync::{Arc, Mutex};

/// Parent-relative logical pixels: left, bottom, width, height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AppControlGeometry {
    pub position: [f64; 4],
    pub inner_position: Option<[f64; 4]>,
}

/// A renderer's bounded observation, without presentation authority.
#[derive(Debug, Default)]
pub struct AppFrameGeometry(Vec<(u32, AppControlGeometry)>);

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
            self.0.push((slot, geometry));
        }
    }

    pub fn get(&self, slot: u32) -> Option<AppControlGeometry> {
        self.0
            .iter()
            .find_map(|&(measured, geometry)| (measured == slot).then_some(geometry))
    }
}

/// One presentable surface. The host invalidates it on resize, scale change,
/// rebind, clear or retirement, before applying the viewport change.
#[derive(Clone, Debug, Default)]
pub struct AppGeometrySurface(Arc<Mutex<Option<Frame>>>);

#[derive(Debug)]
struct Frame {
    attempt: Arc<()>,
    figure: GraphicsReceiverRef,
    scene: GraphicsSceneLease,
    presented: Option<AppFrameGeometry>,
}

/// A presenter can acknowledge only the frame this surface started.
#[must_use]
pub struct AppGeometryAttempt(Arc<()>);

impl AppGeometrySurface {
    pub fn invalidate(&self) {
        *self.0.lock().expect("app geometry surface poisoned") = None;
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
        *self.0.lock().expect("app geometry surface poisoned") = Some(Frame {
            attempt: attempt.clone(),
            figure: figure.clone(),
            scene: scene.clone(),
            presented: None,
        });
        Some(AppGeometryAttempt(attempt))
    }

    /// Acknowledge only after the selected pixels were presented.
    pub fn presented(&self, attempt: AppGeometryAttempt, geometry: AppFrameGeometry) -> bool {
        let mut frame = self.0.lock().expect("app geometry surface poisoned");
        let Some(current) = frame
            .as_mut()
            .filter(|f| Arc::ptr_eq(&f.attempt, &attempt.0))
        else {
            return false;
        };
        current.presented = Some(geometry);
        true
    }

    /// The caller separately verifies the exact Figure, scene and child in
    /// its selected registry; a slot number alone cannot grant access.
    pub fn read(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        slot: u32,
    ) -> Option<AppControlGeometry> {
        let frame = self.0.lock().expect("app geometry surface poisoned");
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
            sample
        };
        let before_resize = surface.begin(&figure, &scene).unwrap();
        assert!(surface.read(&figure, &scene, 3).is_none());
        surface.invalidate();
        let after_resize = surface.begin(&figure, &scene).unwrap();
        assert!(!surface.presented(before_resize, sample()));
        let other = AppGeometrySurface::default();
        assert!(!surface.presented(other.begin(&figure, &scene).unwrap(), sample()));
        assert!(surface.presented(after_resize, sample()));
        assert_eq!(surface.read(&figure, &scene, 3), Some(geometry));
        assert!(surface
            .read(&GraphicsReceiverRef::issued(kind, 1), &scene, 3)
            .is_none());
        assert!(surface
            .read(&figure, &GraphicsSceneLease::candidate(4), 3)
            .is_none());
        assert!(surface.read(&figure, &scene, 2).is_none());
        surface.invalidate();
        assert!(surface.read(&figure, &scene, 3).is_none());
    }
}
