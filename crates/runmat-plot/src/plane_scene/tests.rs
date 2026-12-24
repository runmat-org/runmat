use super::cpu::CpuPainter;
use super::frame::{zoom_limits, Placed, View};
use super::plane::Plane;
use super::state::State;
use super::text::font::PlaneFont;
use runmat_types::plane::SceneEdit;

const SIZE: [u32; 2] = [200, 160];

fn plane(items: &str) -> Plane {
    let font = PlaneFont::parse(crate::ui_font_data::INTER_REGULAR).expect("font");
    let mut plane = Plane::new(font);
    plane.edit(edit(&format!(r#"[{{"new":[{items}]}}]"#)));
    plane
}

fn edit(parts: &str) -> SceneEdit {
    let text = format!(
        r#"{{"layers":["B.Cu","F.Cu","Pads.TH","Drills","F.SilkS","DRC"],
        "bounds":{{"minX":0,"minY":0,"maxX":20,"maxY":16}},"parts":{parts}}}"#
    );
    serde_json::from_str(&text).expect("scene")
}

fn state(text: &str) -> State {
    serde_json::from_str(text).expect("state")
}

const VIEW: View = View {
    x: 0.0,
    y: 16.0,
    zoom: 10.0,
    size: SIZE,
    ratio: 1.0,
};

fn track(id: &str, layer: &str, points: &str) -> String {
    format!(
        r#"{{"id":"{id}","kind":"track","layer":"{layer}","style":"track","net":"A","width":1,
        "shape":{{"type":"polyline","points":{points}}}}}"#
    )
}

/// Everything a board draws: crossing tracks, a pad with a drill, a pour with a hole, a dashed
/// outline, text level, turned and seen from below, and a finding.
fn board() -> String {
    [
        track("track:1", "B.Cu", "[1,1,10,1,10,6]"),
        track("track:2", "B.Cu", "[10,6,18,12]"),
        track("track:3", "F.Cu", "[2,12,18,3]"),
        r#"{"id":"pad:1","kind":"pad","layer":"Pads.TH","layers":["F.Cu","B.Cu"],"style":"padth","net":"A",
            "shape":{"type":"circle","x":4,"y":6,"r":1.5}}"#.into(),
        r#"{"id":"pad:1","kind":"pad","layer":"Drills","style":"drill","shape":{"type":"circle","x":4,"y":6,"r":0.7}}"#.into(),
        r#"{"id":"zone:1","kind":"zone","layer":"F.Cu","style":"fill","net":"B",
            "shape":{"type":"polygon","rings":[[11,1,19,1,19,7,15,4,11,7],[13,2,14,2,14,3,13,3]]}}"#.into(),
        r#"{"id":"zone:1","kind":"zone","layer":"F.Cu","style":"zone","net":"B",
            "shape":{"type":"polyline","closed":true,"points":[11,1,19,1,19,7,15,4,11,7]}}"#.into(),
        r#"{"kind":"label","layer":"F.SilkS","style":"silktext","shape":{"type":"text","x":1,"y":13.5,"text":"R17 kΩ","size":1.4}}"#.into(),
        r#"{"kind":"label","layer":"F.SilkS","style":"silktext","shape":{"type":"text","x":17,"y":11,"text":"C#4}","size":1.2,"rotation":90,"mirrored":true}}"#.into(),
        r#"{"id":"drc:0","kind":"drc","layer":"DRC","style":"drc","shape":{"type":"circle","x":8,"y":13,"r":0.55}}"#.into(),
    ]
    .join(",")
}

fn painter(plane: &Plane) -> CpuPainter {
    let mut painter = CpuPainter::default();
    painter.take_drawing(plane);
    painter
}

fn painted(plane: &Plane, view: &View) -> Vec<u8> {
    painter(plane).paint(plane, view).bytes().to_vec()
}

fn pixel(pixels: &[u8], x: usize, y: usize) -> [u8; 3] {
    let at = (y * SIZE[0] as usize + x) * 4;
    [pixels[at], pixels[at + 1], pixels[at + 2]]
}

/// A dimmed layer keeps one strength where its tracks cross, turn and meet.
#[test]
fn shapes_of_one_layer_blend_once() {
    let mut plane = plane(&board());
    plane.show(state(r#"{"activeLayer":"F.Cu","layerDisplay":"dim"}"#));
    let pixels = painted(&plane, &VIEW);
    let along = pixel(&pixels, 50, 150);
    assert_eq!(pixel(&pixels, 100, 150), along, "the corner");
    assert_eq!(pixel(&pixels, 100, 100), along, "where two tracks meet");
    assert_ne!(along, pixel(&pixels, 5, 80), "the track shows");
}

/// A part of the board draws the same alone as in the whole view: what a view leaves out is outside it.
#[test]
fn a_part_draws_as_in_the_whole() {
    let plane = plane(&board());
    let near = View {
        zoom: 80.0,
        size: [1600, 1280],
        ..VIEW
    };
    let whole = painted(&plane, &near);
    let size = [160_u32, 160];
    for (across, down) in (0..10).flat_map(|i| (0..8).map(move |k| (i * 160, k * 160))) {
        let part = View {
            x: f64::from(across) / 80.0,
            y: 16.0 - f64::from(down) / 80.0,
            size,
            ..near
        };
        let alone = painted(&plane, &part);
        for row in 0..size[1] {
            let from = ((down + row) * 1600 + across) as usize * 4;
            let to = (row * size[0]) as usize * 4;
            let far = whole[from..from + 640].iter().zip(&alone[to..to + 640]);
            // The hatch is measured from the view's corner to the nearest pixel, the same in both.
            assert!(
                far.clone().all(|(a, b)| a.abs_diff(*b) <= 2),
                "row {row} of the part at {across}, {down}"
            );
        }
    }
}

/// The graphics card and the processor draw the same picture: they differ only at edges, by the
/// graphics card's four steps a pixel.
#[test]
fn both_painters_agree() {
    let mut plane = plane(&board());
    plane.show(state(
        r#"{"activeLayer":"F.Cu","selected":["track:3"],"hovered":"zone:1","grid":0.5,"drawing":[[2,2],[9,14]]}"#,
    ));
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()));
    let Some(adapter) = adapter else {
        eprintln!("no graphics adapter: not compared");
        return;
    };
    let (device, queue) =
        pollster::block_on(adapter.request_device(&Default::default(), None)).expect("device");
    for ratio in [1.0, 2.0] {
        let view = View {
            zoom: 10.0 / ratio,
            ratio,
            ..VIEW
        };
        let cpu = painted(&plane, &view);
        let gpu = drawn(&device, &queue, &plane, &view);
        let far = |step: i32| {
            let pairs = cpu.chunks_exact(4).zip(gpu.chunks_exact(4));
            pairs
                .filter(|(a, b)| (0..3).any(|k| (i32::from(a[k]) - i32::from(b[k])).abs() > step))
                .count()
        };
        // An edge's share is off by at most a quarter and a bit; inside a shape nothing is.
        assert!(far(110) == 0, "{} pixels far off at {ratio}x", far(110));
        assert!(
            far(3) < cpu.len() / 4 / 6,
            "{} pixels off at {ratio}x",
            far(3)
        );
    }
}

fn drawn(device: &wgpu::Device, queue: &wgpu::Queue, plane: &Plane, view: &View) -> Vec<u8> {
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut painter = super::gpu::PlanePainter::new(device.clone(), queue.clone(), format);
    painter.take_drawing(plane);
    for (text, picture) in &plane.pictures {
        painter.take_picture(text, picture);
    }
    let size = wgpu::Extent3d {
        width: view.size[0],
        height: view.size[1],
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    painter.draw(
        plane,
        &plane.frame(view),
        &texture.create_view(&Default::default()),
        view.size,
    );
    let row = (size.width * 4).div_ceil(256) * 256;
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * size.height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &read,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("read"));
    let _ = device.poll(wgpu::Maintain::Wait);
    let bytes = read.slice(..).get_mapped_range();
    let rows = bytes.chunks_exact(row as usize);
    rows.flat_map(|r| r[..size.width as usize * 4].to_vec())
        .collect()
}

/// A line the font has no letters for is asked for at its size on the view, and its picture lands on
/// the line's own pixels.
#[test]
fn a_hosted_line_is_asked_for_and_placed() {
    let mut plane = plane(
        r#"{"kind":"label","layer":"F.SilkS","style":"silktext","shape":{"type":"text","x":2,"y":8,"text":"抵抗","size":2}}"#,
    );
    let wanted = plane.wanted(&VIEW);
    assert_eq!(
        (wanted.len(), wanted[0].text.as_str(), wanted[0].size),
        (1, "抵抗", 20.0)
    );
    let ink = (0..24 * 20)
        .map(|i| if i % 24 < 12 { 255 } else { 0 })
        .collect();
    let picture = super::text::picture::Picture {
        size: 20.0,
        width: 24,
        height: 20,
        origin: [0.0, 16.0],
        run: 24.0,
        ink,
    };
    plane.pictures.insert("抵抗".into(), picture);
    assert!(plane.wanted(&VIEW).is_empty());
    let pixels = painted(&plane, &VIEW);
    let silk = [240, 240, 240];
    // The line starts at pixel 20 on the baseline 80.
    assert_eq!(pixel(&pixels, 20, 64), silk);
    assert_eq!(pixel(&pixels, 31, 83), silk);
    assert_ne!(pixel(&pixels, 32, 70), silk);
    assert_ne!(pixel(&pixels, 19, 70), silk);
    assert_ne!(pixel(&pixels, 25, 84), silk);
    let nearer = View { zoom: 20.0, ..VIEW };
    assert_eq!(plane.wanted(&nearer)[0].size, 40.0);
}

/// An edit keeps the runs it names, and the drawing is as if sent whole.
#[test]
fn an_edit_keeps_what_it_names() {
    let mut edited = plane(&board());
    let moved = track("track:2", "B.Cu", "[10,6,12,15]");
    edited.edit(edit(&format!(
        r#"[{{"keep":[0,1]}},{{"new":[{moved}]}},{{"keep":[2,8]}}]"#
    )));
    let whole = plane(&board().replace("[10,6,18,12]", "[10,6,12,15]"));
    assert_eq!(painted(&edited, &VIEW), painted(&whole, &VIEW));
}

#[test]
fn picks_take_the_smallest_kind_first() {
    let mut plane = plane(&board());
    // The drill over the pad: both are the pad, the last drawn first.
    assert_eq!(plane.at(4.0, 6.0, 0.1), [4, 3]);
    // In the pour's copper under its outline, and in its hole, where only the outline is.
    assert_eq!(plane.at(12.0, 3.0, 0.1), [6, 5]);
    assert_eq!(plane.at(13.5, 2.5, 0.1), [6]);
    // Just past the track's edge, within reach and out of it.
    assert_eq!(plane.at(5.0, 1.55, 0.1), [0]);
    assert!(plane.at(5.0, 1.65, 0.1).is_empty());
}

fn off(one: &[u8], two: &[u8]) -> u8 {
    assert_eq!(one.len(), two.len());
    let steps = one.iter().zip(two).map(|(a, b)| a.abs_diff(*b));
    steps.max().unwrap_or(0)
}

/// A drag by whole pixels gives the picture a fresh painting gives, new edges and corners included.
#[test]
fn a_dragged_picture_is_the_painted_one() {
    let plane = plane(&board());
    let mut painter = painter(&plane);
    painter.paint(&plane, &VIEW);
    let mut view = VIEW;
    for [across, down] in [
        [3.0, -2.0],
        [-17.0, 5.0],
        [0.0, 40.0],
        [60.0, 0.0],
        [500.0, 0.0],
    ] {
        view.x += across / view.zoom;
        view.y += down / view.zoom;
        let moved = painter.moving(&plane, &view).bytes().to_vec();
        let step = off(&moved, &painted(&plane, &view));
        assert!(step <= 2, "{step} off after {across}, {down}");
    }
}

/// A drag by parts of a pixel stays within half a pixel of its place however long it goes on, and
/// the picture says which place it shows.
#[test]
fn a_long_drag_does_not_drift() {
    let plane = plane(&board());
    let mut painter = painter(&plane);
    painter.paint(&plane, &VIEW);
    let mut view = VIEW;
    for step in 0..200 {
        view.x += 0.037;
        view.y -= if step % 2 == 0 { 0.021 } else { -0.013 };
        let shown = painter.moving(&plane, &view).view;
        let far = [shown.x - view.x, shown.y - view.y].map(|v| (v * view.zoom).abs());
        assert!(far.iter().all(|v| *v <= 0.501), "{far:?} at step {step}");
    }
    let shown = painter.shown().expect("a picture").clone();
    let step = off(shown.bytes(), &painted(&plane, &shown.view));
    assert!(step <= 2, "{step} off");
}

/// Zooming out leaves no edge blank, and what the last picture gives is in its place: a wide shape's
/// inside has its own color there. Each zoom starts from a painted picture, whose edges blur by one
/// pixel; a gesture's many steps blur them further.
#[test]
fn a_zoomed_picture_fills_the_view() {
    let plane = plane(&board());
    for ratio in [1.0, 2.0] {
        let mut painter = painter(&plane);
        let full = View {
            zoom: 10.0 / ratio,
            ratio,
            ..VIEW
        };
        for zoom in [0.8, 1.0, 1.3] {
            painter.paint(&plane, &full);
            let view = View {
                x: full.x - 1.0,
                y: full.y + 1.0,
                zoom: full.zoom * zoom,
                ..full
            };
            let moved = painter.moving(&plane, &view).clone();
            assert_eq!(moved.view.size, SIZE.map(|v| (f64::from(v) / ratio) as u32));
            let fresh = painted(&plane, &moved.view);
            // Only pixels by an edge differ: none is off where its neighbors are all one color.
            let [w, h] = moved.view.size.map(|v| v as usize);
            let at = |p: &[u8], x: usize, y: usize| [0, 1, 2].map(|k| p[(y * w + x) * 4 + k]);
            let mut flat = 0;
            for (x, y) in (3..h - 3).flat_map(|y| (3..w - 3).map(move |x| (x, y))) {
                let own = at(&fresh, x, y);
                let mut near = (y - 3..=y + 3).flat_map(|j| (x - 3..=x + 3).map(move |i| (i, j)));
                if near.all(|(i, j)| at(&fresh, i, j) == own) {
                    flat += 1;
                    assert!(
                        off(&at(moved.bytes(), x, y), &own) <= 2,
                        "{x}, {y} at {zoom}: {:?}, {own:?}",
                        at(moved.bytes(), x, y)
                    );
                }
            }
            assert!(flat > w * h / 10, "{flat} pixels compared");
        }
    }
}

/// A picture sharpened a few rows at a time is the one painted at once, and an edit starts it over.
#[test]
fn a_picture_sharpens_in_steps() {
    let mut plane = plane(&board());
    let mut painter = painter(&plane);
    let whole = painter.paint(&plane, &VIEW).clone();
    let mut steps = 1;
    while !painter.sharpen(&plane, &VIEW, 37) {
        steps += 1;
    }
    assert_eq!(steps, 5);
    let shown = painter.shown().expect("a picture");
    assert!(off(shown.bytes(), whole.bytes()) <= 2);
    assert!(!painter.sharpen(&plane, &VIEW, 150));
    plane.show(state(r#"{"selected":["track:1"]}"#));
    painter.take_raised(&plane);
    assert!(!painter.sharpen(&plane, &VIEW, 150));
    assert!(painter.sharpen(&plane, &VIEW, 10));
    let shown = painter.shown().expect("a picture").bytes();
    assert!(off(shown, &painted(&plane, &VIEW)) <= 2);
}

/// Where a point of the drawing shows on the page: from the middle of the view across, and from the
/// top of the page down.
fn on_page(view: &View, at: &Placed, [x, y]: [f64; 2]) -> [f64; 2] {
    let across = (x - view.x) * view.zoom - at.width / 2.0;
    [across, at.top + (view.y - y) * view.zoom]
}

#[test]
fn what_opens_around_a_view_leaves_the_drawing_on_the_page() {
    let view = View {
        x: -3.0,
        y: 41.5,
        zoom: 7.3,
        size: [900, 600],
        ratio: 2.0,
    };
    let from = Placed {
        top: 100.0,
        width: 900.0,
        height: 600.0,
        window: [1280.0, 800.0],
    };
    let point = [12.0, 7.0];
    let was = on_page(&view, &from, point);
    let moved = |to: Placed| on_page(&view.kept_on_page(&from, &to), &to, point);
    let near = |a: [f64; 2], b: [f64; 2]| {
        assert!(
            (a[0] - b[0]).abs().max((a[1] - b[1]).abs()) < 1e-9,
            "{a:?} {b:?}"
        );
    };
    // A strip above, one below, both at once, and a pane beside the view.
    for (top, height, width) in [
        (136.0, 564.0, 900.0),
        (100.0, 560.0, 900.0),
        (136.0, 524.0, 900.0),
        (100.0, 600.0, 640.0),
    ] {
        near(
            moved(Placed {
                top,
                height,
                width,
                ..from
            }),
            was,
        );
    }
    // A taller window keeps the point at the middle in the middle.
    let taller = Placed {
        height: 700.0,
        window: [1280.0, 900.0],
        ..from
    };
    near(moved(taller), [was[0], was[1] + 50.0]);
}

#[test]
fn a_view_zooms_out_to_a_tenth_of_its_fit_and_far_in() {
    assert_eq!(zoom_limits(20.0), [2.0, 40000.0]);
}

/// What `show` draws at a point of the board, in millimeters.
fn shown_at(show: &str, points: &[[f64; 2]]) -> Vec<[u8; 3]> {
    let mut plane = plane(&board());
    plane.show(state(show));
    let pixels = painted(&plane, &VIEW);
    let at = |v: f64| (v * VIEW.zoom).round() as usize;
    let one = |[x, y]: &[f64; 2]| pixel(&pixels, at(*x), at(VIEW.y - y));
    points.iter().map(one).collect()
}

/// How far a color is from the board's dark field.
fn strength(color: [u8; 3], field: [u8; 3]) -> u32 {
    let off = |(a, b): (u8, u8)| u32::from(a.abs_diff(b));
    color.into_iter().zip(field).map(off).sum()
}

#[test]
fn a_layer_hides_fades_and_takes_its_set_color() {
    let bottom = [[5.0, 1.0], [0.5, 8.0]];
    let of = |view: &str| {
        let show = format!(r#"{{"activeLayer":"F.Cu","layerDisplay":"all","layerView":{view}}}"#);
        let seen = shown_at(&show, &bottom);
        (seen[0], strength(seen[0], seen[1]))
    };
    let (_, full) = of("{}");
    let (_, faint) = of(r#"{"single":true}"#);
    assert_eq!(of(r#"{"hidden":["B.Cu"]}"#).1, 0, "a hidden layer");
    assert!(faint > 0 && faint * 3 < full, "{faint} of {full}");
    let ([r, g, b], _) = of(r##"{"colors":{"B.Cu":"#3fbf5f"}}"##);
    assert!(g > r && g > b, "its set color: {r} {g} {b}");
}

/// A picked pour is tinted, so what lies over it still reads; its outline takes the accent.
#[test]
fn a_picked_pour_is_tinted() {
    let outline = [[15.0, 1.0]];
    for (key, accent) in [("hovered", [110, 199, 255]), ("selected", [250, 115, 31])] {
        let id = if key == "hovered" {
            r#""zone:1""#
        } else {
            r#"["zone:1"]"#
        };
        let show = format!(r#"{{"layerDisplay":"all","{key}":{id}}}"#);
        assert!(
            strength(shown_at(&show, &outline)[0], accent) < 60,
            "{key} outline"
        );
        let inside: Vec<[f64; 2]> = (0..12).map(|i| [16.0 + f64::from(i) * 0.1, 3.0]).collect();
        let solid = |c: &[u8; 3]| strength(*c, accent) < 60;
        assert!(!shown_at(&show, &inside).iter().any(solid), "{key} fill");
    }
}

/// A finding keeps its strength while a focus dims the rest, and with one in focus the others fade.
#[test]
fn findings_stand_out() {
    // A point of the mark that is its red, found on the plain board.
    let around: Vec<[f64; 2]> = (0..400)
        .map(|i| {
            [
                7.0 + f64::from(i % 20) * 0.1,
                12.0 + f64::from(i / 20) * 0.1,
            ]
        })
        .collect();
    let red = |show: &str| {
        let is = |c: &&[u8; 3]| c[0] > 200 && c[1] < 100 && c[2] < 100;
        shown_at(show, &around).iter().filter(is).count()
    };
    let plain = red("{}");
    assert!(plain > 0);
    assert_eq!(red(r#"{"focus":["drc:0"]}"#), plain, "the one in focus");
    assert_eq!(red(r#"{"focus":["pad:1"]}"#), 0, "another in focus");
    let all = r#"{"focus":["pad:1"],"allFindings":true}"#;
    assert_eq!(red(all), plain, "every finding asked for");
}
