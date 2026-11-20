//! Placement within one host-selected desktop work area.
//!
//! Frame bounds, work-area bounds, and offsets use the same host coordinates:
//! x increases right, y increases down. The adapter owns monitor choice,
//! unit conversion, native rounding, and observation of the final bounds.

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WindowPlacement {
    Edges { x: f64, y: f64 },
    Aligned { x: Anchor, y: Anchor },
    Onscreen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    Start,
    Center,
    End,
}

#[derive(Debug, Clone, Copy)]
#[cfg(any(test, all(windows, feature = "gui")))]
pub(crate) struct DesktopRect {
    pub(crate) left: f64,
    pub(crate) top: f64,
    pub(crate) right: f64,
    pub(crate) bottom: f64,
}

#[derive(Debug, PartialEq, Eq)]
#[cfg(any(test, all(windows, feature = "gui")))]
pub(crate) enum PlacementError {
    InvalidGeometry,
    CannotFit,
}

#[cfg(any(test, all(windows, feature = "gui")))]
impl DesktopRect {
    fn size(self) -> Option<[f64; 2]> {
        let width = self.right - self.left;
        let height = self.bottom - self.top;
        if width.is_finite() && width > 0.0 && height.is_finite() && height > 0.0 {
            Some([width, height])
        } else {
            None
        }
    }
}

impl WindowPlacement {
    pub fn named(name: &str) -> Option<Self> {
        use Anchor::{Center, End, Start};
        if name == "onscreen" {
            return Some(Self::Onscreen);
        }
        let (x, y) = match name {
            "north" => (Center, Start),
            "south" => (Center, End),
            "east" => (End, Center),
            "west" => (Start, Center),
            "northeast" => (End, Start),
            "northwest" => (Start, Start),
            "southeast" => (End, End),
            "southwest" => (Start, End),
            "center" => (Center, Center),
            _ => return None,
        };
        Some(Self::Aligned { x, y })
    }

    #[cfg(any(test, all(windows, feature = "gui")))]
    pub(crate) fn origin(
        self,
        area: DesktopRect,
        frame: DesktopRect,
    ) -> Result<[f64; 2], PlacementError> {
        area.size().ok_or(PlacementError::InvalidGeometry)?;
        let [width, height] = frame.size().ok_or(PlacementError::InvalidGeometry)?;
        let right = area.right - width;
        let bottom = area.bottom - height;
        if !right.is_finite() || !bottom.is_finite() {
            return Err(PlacementError::InvalidGeometry);
        }

        let [left, top] = match self {
            Self::Edges { x, y } => [
                if x < 0.0 { right + x } else { area.left + x },
                if y < 0.0 { area.top - y } else { bottom - y },
            ],
            Self::Aligned { x, y } => [x.select(area.left, right), y.select(area.top, bottom)],
            Self::Onscreen if right < area.left || bottom < area.top => {
                return Err(PlacementError::CannotFit);
            }
            Self::Onscreen => [
                frame.left.clamp(area.left, right),
                frame.top.clamp(area.top, bottom),
            ],
        };
        if left.is_finite() && top.is_finite() {
            Ok([left, top])
        } else {
            Err(PlacementError::InvalidGeometry)
        }
    }
}

#[cfg(any(test, all(windows, feature = "gui")))]
impl Anchor {
    fn select(self, start: f64, end: f64) -> f64 {
        match self {
            Self::Start => start,
            Self::Center => start.midpoint(end),
            Self::End => end,
        }
    }
}

#[test]
fn placement_uses_work_area_edges_and_keeps_the_closest_onscreen_origin() {
    use Anchor::{Center, End, Start};
    use WindowPlacement::{Aligned, Edges, Onscreen};
    let area = DesktopRect {
        left: -1200.0,
        top: 24.0,
        right: -200.0,
        bottom: 664.0,
    };
    let frame = DesktopRect {
        left: -1300.0,
        top: 47.0,
        right: -1100.0,
        bottom: 147.0,
    };
    for (command, expected) in [
        (Edges { x: 150.0, y: -50.0 }, [-1050.0, 74.0]),
        (Edges { x: -150.0, y: 50.0 }, [-550.0, 514.0]),
        (Edges { x: 0.0, y: -0.0 }, [-1200.0, 564.0]),
        (Aligned { x: End, y: Start }, [-400.0, 24.0]),
        (Aligned { x: Center, y: End }, [-800.0, 564.0]),
        (Onscreen, [-1200.0, 47.0]),
    ] {
        assert_eq!(command.origin(area, frame), Ok(expected));
    }
    let already_inside = DesktopRect {
        left: -1100.0,
        right: -900.0,
        ..frame
    };
    assert_eq!(Onscreen.origin(area, already_inside), Ok([-1100.0, 47.0]));
    let oversize = DesktopRect {
        bottom: 1000.0,
        ..frame
    };
    assert_eq!(
        Onscreen.origin(area, oversize),
        Err(PlacementError::CannotFit)
    );
    assert_eq!(
        Edges {
            x: f64::NAN,
            y: 0.0
        }
        .origin(area, frame),
        Err(PlacementError::InvalidGeometry)
    );
}
