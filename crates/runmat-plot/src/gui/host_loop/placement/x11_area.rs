//! Convert EWMH desktop geometry into the selected monitor's usable area.

/// A half-open rectangle in physical X11 root coordinates. Use i64 for
/// endpoint arithmetic so a CARDINAL extent cannot wrap a signed origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PixelRect {
    pub(super) left: i64,
    pub(super) top: i64,
    pub(super) right: i64,
    pub(super) bottom: i64,
}

impl PixelRect {
    pub(super) fn from_origin_size(origin: [i32; 2], size: [u32; 2]) -> Option<Self> {
        let [left, top] = origin.map(i64::from);
        Self {
            left,
            top,
            right: left + i64::from(size[0]),
            bottom: top + i64::from(size[1]),
        }
        .nonempty()
    }

    fn nonempty(self) -> Option<Self> {
        (self.left < self.right && self.top < self.bottom).then_some(self)
    }

    fn intersection(self, other: Self) -> Option<Self> {
        Self {
            left: self.left.max(other.left),
            top: self.top.max(other.top),
            right: self.right.min(other.right),
            bottom: self.bottom.min(other.bottom),
        }
        .nonempty()
    }

    pub(super) fn contains(self, rect: Self) -> bool {
        self.intersection(rect) == Some(rect)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Strut {
    distances: [u32; 4],
    spans: [[u32; 2]; 4],
}

impl Strut {
    /// `_NET_WM_STRUT_PARTIAL` distances are measured from root edges.
    /// Each span's final physical pixel is included.
    pub(super) fn partial(values: [u32; 12]) -> Self {
        let [l, r, t, b, ly1, ly2, ry1, ry2, tx1, tx2, bx1, bx2] = values;
        Self {
            distances: [l, r, t, b],
            spans: [[ly1, ly2], [ry1, ry2], [tx1, tx2], [bx1, bx2]],
        }
    }

    /// The older `_NET_WM_STRUT` reserves the whole length of each edge.
    pub(super) fn full(distances: [u32; 4], root: PixelRect) -> Option<Self> {
        let vertical = [0, u32::try_from(root.bottom - 1).ok()?];
        let horizontal = [0, u32::try_from(root.right - 1).ok()?];
        Some(Self {
            distances,
            spans: [vertical, vertical, horizontal, horizontal],
        })
    }

    fn reserve(self, root: PixelRect, monitor: PixelRect, area: &mut PixelRect) -> Option<bool> {
        let [left, right, top, bottom] = self.distances.map(i64::from);
        let vertical = root.bottom - root.top;
        let horizontal = root.right - root.left;
        let spans = self
            .spans
            .map(|[start, end]| [i64::from(start), i64::from(end) + 1]);
        let depths = [left, right, top, bottom];
        let span_lengths = [vertical, vertical, horizontal, horizontal];
        let max_depths = [horizontal, horizontal, vertical, vertical];
        let bounds = [
            root.left + left,
            root.right - right,
            root.top + top,
            root.bottom - bottom,
        ];
        let mut reserved = false;
        for (edge, [start, end]) in spans.into_iter().enumerate() {
            let depth = depths[edge];
            if depth == 0 {
                continue;
            }
            if depth > max_depths[edge] || start >= end || end > span_lengths[edge] {
                return None;
            }
            let covers_span = if edge < 2 {
                start < monitor.bottom && end > monitor.top
            } else {
                start < monitor.right && end > monitor.left
            };
            if covers_span {
                // Restrict the affected side of this monitor, even when the
                // desktop spans displays with different heights or offsets.
                match edge {
                    0 => area.left = area.left.max(bounds[edge]),
                    1 => area.right = area.right.min(bounds[edge]),
                    2 => area.top = area.top.max(bounds[edge]),
                    _ => area.bottom = area.bottom.min(bounds[edge]),
                }
            }
            reserved = true;
        }
        Some(reserved)
    }
}

pub(super) fn monitor_work_area(
    root: PixelRect,
    monitor: PixelRect,
    desktop_work_area: PixelRect,
    single_monitor: bool,
    struts: impl IntoIterator<Item = Strut>,
) -> Option<PixelRect> {
    if root.left != 0 || root.top != 0 || root.intersection(monitor) != Some(monitor) {
        return None;
    }
    if single_monitor {
        return monitor.intersection(desktop_work_area);
    }
    let mut area = monitor;
    let mut any_reservation = false;
    for strut in struts {
        any_reservation |= strut.reserve(root, monitor, &mut area)?;
    }
    if !any_reservation && root.intersection(desktop_work_area) != Some(root) {
        // A rectangle for the whole desktop cannot tell us which monitor
        // the window manager reserved space on. Do not use it as if it can.
        return None;
    }
    area.nonempty()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: i32, y: i32, w: u32, h: u32) -> PixelRect {
        PixelRect::from_origin_size([x, y], [w, h]).unwrap()
    }

    #[test]
    fn strut_on_a_shorter_secondary_monitor_does_not_shrink_the_primary() {
        let root = rect(0, 0, 2304, 1024);
        let primary = rect(0, 0, 1280, 1024);
        let secondary = rect(1280, 0, 1024, 768);
        let taskbar = Strut::partial([0, 0, 0, 306, 0, 0, 0, 0, 0, 0, 1280, 2303]);
        let global = rect(0, 0, 2304, 718);
        assert_eq!(
            monitor_work_area(root, primary, global, false, [taskbar]),
            Some(primary)
        );
        let work_area = monitor_work_area(root, secondary, global, false, [taskbar]).unwrap();
        assert_eq!(work_area, rect(1280, 0, 1024, 718));
        assert!(work_area.contains(rect(1280, 0, 1024, 718)));
        assert!(!work_area.contains(rect(1280, 0, 1024, 719)));
        assert!(monitor_work_area(root, secondary, global, false, []).is_none());
    }

    #[test]
    fn full_span_struts_follow_root_edges_and_invalid_inputs_never_wrap() {
        let root = rect(0, 0, 1920, 1080);
        let left = rect(0, 0, 960, 1080);
        let right = rect(960, 0, 960, 1080);
        let dock = Strut::full([40, 0, 0, 0], root).unwrap();
        let global = rect(40, 0, 1880, 1080);
        assert_eq!(
            monitor_work_area(root, root, global, true, []),
            Some(global)
        );
        assert_eq!(
            monitor_work_area(root, left, global, false, [dock]),
            Some(rect(40, 0, 920, 1080))
        );
        assert_eq!(
            monitor_work_area(root, right, global, false, [dock]),
            Some(right)
        );
        let oversized = Strut::full([u32::MAX, 0, 0, 0], root).unwrap();
        assert!(monitor_work_area(root, right, global, false, [oversized]).is_none());
        assert!(monitor_work_area(root, rect(-1, 0, 960, 1080), global, false, [dock]).is_none());
    }
}
