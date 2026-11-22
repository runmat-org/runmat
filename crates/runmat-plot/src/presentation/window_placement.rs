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
#[cfg(any(
    test,
    all(
        any(windows, target_os = "macos", target_os = "linux"),
        feature = "gui"
    )
))]
pub(crate) struct DesktopRect {
    pub(crate) left: f64,
    pub(crate) top: f64,
    pub(crate) right: f64,
    pub(crate) bottom: f64,
}

#[derive(Debug, PartialEq, Eq)]
#[cfg(any(
    test,
    all(
        any(windows, target_os = "macos", target_os = "linux"),
        feature = "gui"
    )
))]
pub(crate) enum PlacementError {
    InvalidGeometry,
    CannotFit,
}

#[cfg(any(
    test,
    all(
        any(windows, target_os = "macos", target_os = "linux"),
        feature = "gui"
    )
))]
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

    #[cfg(any(test, windows, target_os = "macos"))]
    pub(crate) fn contains_frame(self, frame: Self) -> bool {
        self.size().is_some()
            && frame.size().is_some()
            && self.left <= frame.left
            && self.top <= frame.top
            && self.right >= frame.right
            && self.bottom >= frame.bottom
    }

    #[cfg(any(test, windows, target_os = "linux"))]
    pub(crate) fn figure_content_pixels(
        self,
        primary_left: f64,
        primary_bottom: f64,
        scale: f64,
    ) -> Option<[f64; 4]> {
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let [width, height] = self.size()?;
        let result = [
            (self.left - primary_left) / scale,
            (primary_bottom - self.bottom) / scale,
            width / scale,
            height / scale,
        ];
        result
            .iter()
            .all(|value| value.is_finite())
            .then_some(result)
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

    #[cfg(any(
        test,
        all(
            any(windows, target_os = "macos", target_os = "linux"),
            feature = "gui"
        )
    ))]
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

#[cfg(any(test, all(any(windows, target_os = "macos"), feature = "gui")))]
pub(crate) fn maximized_onscreen_frame(
    mut area: DesktopRect,
    frame: DesktopRect,
    corner_gap: f64,
) -> Result<DesktopRect, PlacementError> {
    let [width, height] = frame.size().ok_or(PlacementError::InvalidGeometry)?;
    if !corner_gap.is_finite() || corner_gap <= 0.0 {
        return Err(PlacementError::InvalidGeometry);
    }
    let [left, top] = [area.left, area.top];
    area.left += corner_gap;
    area.top += corner_gap;
    if area.left <= left || area.top <= top {
        return Err(PlacementError::InvalidGeometry);
    }
    let [available_width, available_height] = area.size().ok_or(PlacementError::CannotFit)?;
    // Only the maximized onscreen case can shrink. Keep the largest extent
    // that fits with the upper-left clearance, then move the least distance.
    let fitted_width = width.min(available_width);
    let fitted_height = height.min(available_height);
    let fitted = DesktopRect {
        right: frame.left + fitted_width,
        bottom: frame.top + fitted_height,
        ..frame
    };
    let [left, top] = WindowPlacement::Onscreen.origin(area, fitted)?;
    Ok(DesktopRect {
        left,
        top,
        right: left + fitted_width,
        bottom: top + fitted_height,
    })
}

#[cfg(any(
    test,
    all(
        any(windows, target_os = "macos", target_os = "linux"),
        feature = "gui"
    )
))]
impl Anchor {
    fn select(self, start: f64, end: f64) -> f64 {
        match self {
            Self::Start => start,
            Self::Center => start.midpoint(end),
            Self::End => end,
        }
    }
}

#[cfg(any(test, all(target_os = "macos", feature = "gui")))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AppKitFrame {
    pub(crate) origin: [f64; 2],
    pub(crate) size: [f64; 2],
}

#[cfg(any(test, all(target_os = "macos", feature = "gui")))]
impl AppKitFrame {
    fn desktop_rect(self) -> DesktopRect {
        let [x, y] = self.origin;
        let [width, height] = self.size;
        DesktopRect {
            left: x,
            top: -(y + height),
            right: x + width,
            bottom: -y,
        }
    }

    pub(crate) fn placed_origin(
        self,
        area: Self,
        placement: WindowPlacement,
    ) -> Result<[f64; 2], PlacementError> {
        // MATLAB screen pixels are nominally 1/96 inch; AppKit user-space
        // points are based on 1/72 inch. Neither is a physical backing pixel.
        let placement = match placement {
            WindowPlacement::Edges { x, y } => WindowPlacement::Edges {
                x: x * (72.0 / 96.0),
                y: y * (72.0 / 96.0),
            },
            other => other,
        };
        let [left, top] = placement.origin(area.desktop_rect(), self.desktop_rect())?;
        Self::checked_origin([left, -top - self.size[1]])
    }

    pub(crate) fn maximized_onscreen(self, area: Self) -> Result<Self, PlacementError> {
        // AppKit points are the selected display's logical coordinates. One
        // point is our minimum visual clearance; MATLAB specifies no amount.
        let fitted = maximized_onscreen_frame(area.desktop_rect(), self.desktop_rect(), 1.0)?;
        Ok(Self {
            origin: Self::checked_origin([fitted.left, -fitted.bottom])?,
            size: fitted.size().ok_or(PlacementError::InvalidGeometry)?,
        })
    }

    pub(crate) fn fits_onscreen(self, area: Self) -> bool {
        area.desktop_rect().contains_frame(self.desktop_rect())
    }

    fn checked_origin(origin: [f64; 2]) -> Result<[f64; 2], PlacementError> {
        // The window server limits each requested origin coordinate to ±16000.
        if origin.iter().all(|coordinate| coordinate.abs() <= 16000.0) {
            Ok(origin)
        } else {
            Err(PlacementError::InvalidGeometry)
        }
    }

    pub(crate) fn observes(self, origin: [f64; 2], unchanged_size: [f64; 2]) -> bool {
        // Allow floating-point arithmetic error, not positional rounding by
        // the compositor. A different observed frame is not an acknowledgement.
        const EPSILON: f64 = 16.0 * 16000.0 * f64::EPSILON;
        self.origin
            .iter()
            .zip(origin)
            .all(|(actual, expected)| (actual - expected).abs() <= EPSILON)
            && self.size == unchanged_size
    }

    /// AppKit screen points are already relative to the primary display's
    /// bottom-left corner. Convert the observed content, not the outer frame.
    pub(crate) fn figure_content_pixels(self) -> Option<[f64; 4]> {
        let [left, bottom] = self.origin;
        let [width, height] = self.size;
        let result = [left, bottom, width, height].map(|value| value * (96.0 / 72.0));
        (width > 0.0 && height > 0.0 && result.iter().all(|value| value.is_finite()))
            .then_some(result)
    }
}

#[test]
fn appkit_placement_converts_logical_offsets_and_checks_observed_outer_frame() {
    let area = AppKitFrame {
        origin: [-1400.0, -178.0],
        size: [1000.0, 780.0],
    };
    let frame = AppKitFrame {
        origin: [-1450.0, 77.5],
        size: [321.0, 172.25],
    };
    let commands = [
        (
            WindowPlacement::Edges { x: 96.0, y: -64.0 },
            [-1328.0, 381.75],
        ),
        (
            WindowPlacement::Edges { x: -48.0, y: 32.0 },
            [-757.0, -154.0],
        ),
        (
            WindowPlacement::named("center").unwrap(),
            [-1060.5, 125.875],
        ),
        (WindowPlacement::Onscreen, [-1400.0, 77.5]),
    ];
    for (command, origin) in commands {
        assert_eq!(frame.placed_origin(area, command), Ok(origin));
        let observed = AppKitFrame { origin, ..frame };
        assert!(observed.observes(origin, frame.size));
        assert!(!observed.observes([origin[0], origin[1] + 0.5], frame.size));
        assert!(!observed.observes(origin, [frame.size[0] + 1.0, frame.size[1]]));
    }
    let placed = AppKitFrame {
        origin: frame
            .placed_origin(area, WindowPlacement::Onscreen)
            .unwrap(),
        ..frame
    };
    assert!(placed.fits_onscreen(area));
    let dock_changed = AppKitFrame {
        origin: [area.origin[0] + 1.0, area.origin[1]],
        size: [area.size[0] - 1.0, area.size[1]],
    };
    assert!(placed.observes(placed.origin, placed.size));
    assert!(!placed.fits_onscreen(dock_changed));
    assert_eq!(
        frame.placed_origin(area, WindowPlacement::Edges { x: 30000.0, y: 0.0 }),
        Err(PlacementError::InvalidGeometry)
    );
    let content = AppKitFrame {
        origin: [-900.0, 40.5],
        size: [600.0, 300.0],
    };
    assert_eq!(
        content.figure_content_pixels(),
        Some([-1200.0, 54.0, 800.0, 400.0])
    );

    // An actually zoomed window can start flush with the negative-origin
    // secondary display. Preserve the usable bottom/right edges and expose
    // the top-left corner without selecting another monitor.
    let zoomed = area.maximized_onscreen(area).unwrap();
    assert_eq!(
        zoomed,
        AppKitFrame {
            origin: [-1399.0, -178.0],
            size: [999.0, 779.0],
        }
    );
    assert!(!area.observes(zoomed.origin, zoomed.size));
    assert!(zoomed.observes(zoomed.origin, zoomed.size));
    let overhanging = AppKitFrame {
        origin: [-1401.0, -179.0],
        size: [1002.0, 782.0],
    };
    assert_eq!(overhanging.maximized_onscreen(area), Ok(zoomed));
    let already_onscreen = AppKitFrame {
        origin: [-1398.0, -170.0],
        size: [800.0, 760.0],
    };
    assert_eq!(
        already_onscreen.maximized_onscreen(area),
        Ok(already_onscreen)
    );
    let too_small = AppKitFrame {
        size: [1.0, 780.0],
        ..area
    };
    assert_eq!(
        area.maximized_onscreen(too_small),
        Err(PlacementError::CannotFit)
    );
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
    assert_eq!(
        frame.figure_content_pixels(0.0, 1000.0, 2.0),
        Some([-650.0, 426.5, 100.0, 50.0])
    );
    assert_eq!(frame.figure_content_pixels(0.0, 1000.0, 0.0), None);
    assert_eq!(Onscreen.origin(area, already_inside), Ok([-1100.0, 47.0]));
    let edge_fit = DesktopRect {
        left: area.left,
        right: area.left + 200.0,
        ..frame
    };
    assert!(area.contains_frame(edge_fit));
    assert!(!DesktopRect {
        left: area.left + 1.0,
        ..area
    }
    .contains_frame(edge_fit));
    assert!(DesktopRect {
        right: area.right - 1.0,
        ..area
    }
    .contains_frame(edge_fit));
    assert!(!area.contains_frame(DesktopRect {
        left: f64::NAN,
        ..edge_fit
    }));
    let oversize = DesktopRect {
        bottom: 1000.0,
        ..frame
    };
    assert_eq!(
        Onscreen.origin(area, oversize),
        Err(PlacementError::CannotFit)
    );

    // Win32 can include invisible borders outside a maximized work area.
    // At 144 DPI, the chosen nominal-pixel clearance rounds up to two
    // physical pixels. Keep the selected negative-origin monitor and usable
    // bottom/right edges while fitting the complete outer frame.
    let win32_zoomed = DesktopRect {
        left: -1208.0,
        top: 16.0,
        right: -192.0,
        bottom: 672.0,
    };
    let fit = maximized_onscreen_frame(area, win32_zoomed, (144.0_f64 / 96.0).ceil()).unwrap();
    assert_eq!(
        [fit.left, fit.top, fit.right, fit.bottom],
        [-1198.0, 26.0, -200.0, 664.0]
    );
    assert_eq!(fit.size(), Some([998.0, 638.0]));
    assert_eq!(
        Edges {
            x: f64::NAN,
            y: 0.0
        }
        .origin(area, frame),
        Err(PlacementError::InvalidGeometry)
    );
}
