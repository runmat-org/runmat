// Flat drawings. Shapes are measured from their tile; `places` puts each tile on the view in device
// pixels, y down. Lines and fills cover four samples a pixel. Letters cover their exact share of it.

struct Frame {
    size: vec2<f32>,
    hatch: vec2<f32>,
}

struct Place {
    at: vec2<f32>,
    scale: f32,
    up: f32,
}

struct Curve {
    a: vec2<f32>,
    b: vec2<f32>,
    c: vec2<f32>,
}

struct Paint {
    color: vec4<f32>,
    dash: vec4<f32>,
    half_width: f32,
    // Rises with every draw, so a pixel takes each draw's color once.
    depth: f32,
    // 1: hatched, or a circle's rim.
    kind: u32,
    dashed: u32,
    // A picture's place, and its left, bottom, right and top from the line's start.
    axes: vec4<f32>,
    at: vec4<f32>,
    bounds: vec4<f32>,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> places: array<Place>;
@group(0) @binding(2) var<storage, read> curves: array<Curve>;
@group(1) @binding(0) var<uniform> paint: Paint;

fn on_view(pixel: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(pixel.x / frame.size.x * 2.0 - 1.0, 1.0 - pixel.y / frame.size.y * 2.0, paint.depth, 1.0);
}

fn to_pixels(at: vec2<f32>, tile: u32) -> vec2<f32> {
    let place = places[tile];
    return place.at + vec2<f32>(at.x, -at.y * place.up) * place.scale;
}

fn corner_of(index: u32) -> vec2<f32> {
    return vec2<f32>(f32(index & 1u), f32(index >> 1u));
}

// Fills and hatches.

@vertex
fn fill_vertex(@location(0) at: vec2<f32>, @location(1) tile: u32) -> @builtin(position) vec4<f32> {
    return on_view(to_pixels(at, tile));
}

@fragment
fn fill_pixel(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    if (paint.kind == 0u) {
        return paint.color;
    }
    // Diagonals a pixel wide every six pixels: the share of this pixel the nearest one covers.
    let sum = floor(at.x) - frame.hatch.x + floor(at.y) - frame.hatch.y + 1.0;
    let nth = i32(round(sum - 6.0 * floor(sum / 6.0))) % 6;
    var share = 0.0;
    if (nth == 0) {
        share = 0.914;
    } else if (nth == 1 || nth == 5) {
        share = 0.25;
    } else {
        discard;
    }
    return vec4<f32>(paint.color.rgb, paint.color.a * share);
}

// Lines with round ends, and rims.

struct Capsule {
    @location(0) a: vec2<f32>,
    @location(1) b: vec2<f32>,
    @location(2) start: f32,
    @location(3) radius: f32,
    @location(4) tile: u32,
}

struct Line {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) a: vec2<f32>,
    @location(1) @interpolate(flat) b: vec2<f32>,
    // Start along the whole line, and radius.
    @location(2) @interpolate(flat) run: vec2<f32>,
}

@vertex
fn line_vertex(@builtin(vertex_index) index: u32, shape: Capsule) -> Line {
    var out: Line;
    let scale = places[shape.tile].scale;
    out.a = to_pixels(shape.a, shape.tile);
    out.b = to_pixels(shape.b, shape.tile);
    out.run = vec2<f32>(shape.start, shape.radius) * scale;
    let reach = paint.half_width + out.run.y + 1.0;
    let way = out.b - out.a;
    let length = length(way);
    var along = vec2<f32>(1.0, 0.0);
    if (length > 1e-6) {
        along = way / length;
    }
    let side = vec2<f32>(-along.y, along.x);
    let corner = corner_of(index);
    let end = mix(out.a - along * reach, out.b + along * reach, corner.x);
    out.position = on_view(end + side * reach * (corner.y * 2.0 - 1.0));
    return out;
}

// How far `p` is outside the line's edge.
fn beyond(line: Line, p: vec2<f32>) -> f32 {
    let way = line.b - line.a;
    let long = length(way);
    if (long < 1e-6) {
        let away = length(p - line.a);
        return select(away - line.run.y, abs(away - line.run.y), paint.kind == 1u) - paint.half_width;
    }
    let along = way / long;
    let off = p - line.a;
    let u = dot(off, along);
    let v = dot(off, vec2<f32>(-along.y, along.x));
    var gap = max(max(-u, u - long), 0.0);
    if (paint.dashed == 1u) {
        let period = paint.dash.x + paint.dash.y + paint.dash.z + paint.dash.w;
        let held = clamp(u, 0.0, long);
        var best = 1e9;
        for (var i = 0; i < 2; i++) {
            let half_dash = select(paint.dash.z, paint.dash.x, i == 0) * 0.5;
            let middle = select(paint.dash.x + paint.dash.y + half_dash, half_dash, i == 0);
            var d = held + line.run.x - middle;
            d = d - period * round(d / period);
            best = min(best, max(abs(d) - half_dash, 0.0));
        }
        gap = max(gap, best);
    }
    return length(vec2<f32>(gap, v)) - paint.half_width;
}

struct Sampled {
    @location(0) color: vec4<f32>,
    @builtin(sample_mask) mask: u32,
}

@fragment
fn line_pixel(line: Line) -> Sampled {
    let corner = floor(line.position.xy);
    var mask = 0u;
    // The four places a pixel is sampled at.
    mask |= select(0u, 1u, beyond(line, corner + vec2<f32>(0.375, 0.125)) <= 0.0);
    mask |= select(0u, 2u, beyond(line, corner + vec2<f32>(0.875, 0.375)) <= 0.0);
    mask |= select(0u, 4u, beyond(line, corner + vec2<f32>(0.125, 0.625)) <= 0.0);
    mask |= select(0u, 8u, beyond(line, corner + vec2<f32>(0.625, 0.875)) <= 0.0);
    if (mask == 0u) {
        discard;
    }
    return Sampled(paint.color, mask);
}

// Letters. `coverage` is the sum in text/coverage.rs.

struct Letter {
    @location(0) axes: vec4<f32>,
    @location(1) at: vec2<f32>,
    @location(2) curves: vec2<u32>,
    @location(3) bounds: vec4<f32>,
    @location(4) tile: u32,
}

struct Inked {
    @builtin(position) position: vec4<f32>,
    // Outline to device pixels, y down.
    @location(0) @interpolate(flat) axes: vec4<f32>,
    @location(1) @interpolate(flat) at: vec2<f32>,
    @location(2) @interpolate(flat) curves: vec2<u32>,
}

@vertex
fn letter_vertex(@builtin(vertex_index) index: u32, letter: Letter) -> Inked {
    let place = places[letter.tile];
    let axes = letter.axes * vec4<f32>(1.0, -place.up, 1.0, -place.up) * place.scale;
    var at = to_pixels(letter.at, letter.tile);
    // A level or upright line sits on whole pixels, so its letters keep sharp feet.
    if (abs(axes.y) < 1e-3 * abs(axes.x)) {
        at.y = round(at.y);
    } else if (abs(axes.x) < 1e-3 * abs(axes.y)) {
        at.x = round(at.x);
    }
    let corner = corner_of(index);
    let em = mix(letter.bounds.xy, letter.bounds.zw, corner);
    let grow = corner * 2.0 - 1.0;
    // A pixel more on every side, whichever way the axes point.
    let across = axes.xy / max(length(axes.xy), 1e-6);
    let up = axes.zw / max(length(axes.zw), 1e-6);
    var out: Inked;
    out.position = on_view(at + axes.xy * em.x + axes.zw * em.y + 1.5 * (across * grow.x + up * grow.y));
    out.axes = axes;
    out.at = at;
    out.curves = letter.curves;
    return out;
}

fn area_to(x: f32) -> f32 {
    let held = clamp(x, 0.0, 1.0);
    return min(x, 0.0) + held - held * held * 0.5;
}

fn chord(a: vec2<f32>, b: vec2<f32>) -> f32 {
    let low = clamp(a.y, 0.0, 1.0);
    let high = clamp(b.y, 0.0, 1.0);
    let rise = high - low;
    if (rise == 0.0) {
        return 0.0;
    }
    let slope = (b.x - a.x) / (b.y - a.y);
    let x0 = a.x + (low - a.y) * slope;
    let x1 = a.x + (high - a.y) * slope;
    let across = x1 - x0;
    if (abs(across) < 1e-3) {
        return rise * clamp(1.0 - (x0 + x1) * 0.5, 0.0, 1.0);
    }
    return rise * (area_to(x1) - area_to(x0)) / across;
}

fn coverage(letter: Inked, corner: vec2<f32>) -> f32 {
    var sum = 0.0;
    let shift = letter.at - corner;
    let last = letter.curves.x + letter.curves.y;
    for (var i = letter.curves.x; i < last; i++) {
        let curve = curves[i];
        let a = shift + letter.axes.xy * curve.a.x + letter.axes.zw * curve.a.y;
        let b = shift + letter.axes.xy * curve.b.x + letter.axes.zw * curve.b.y;
        let c = shift + letter.axes.xy * curve.c.x + letter.axes.zw * curve.c.y;
        if (max(a.y, max(b.y, c.y)) <= 0.0 || min(a.y, min(b.y, c.y)) >= 1.0 || min(a.x, min(b.x, c.x)) >= 1.0) {
            continue;
        }
        let stray = length(a - 2.0 * b + c) * 0.25;
        let chords = clamp(ceil(sqrt(stray / 0.02)), 1.0, 16.0);
        var from_point = a;
        for (var k = 1.0; k <= chords; k += 1.0) {
            let t = k / chords;
            let s = 1.0 - t;
            let to_point = s * s * a + 2.0 * s * t * b + t * t * c;
            sum += chord(from_point, to_point);
            from_point = to_point;
        }
    }
    return min(abs(sum), 1.0);
}

@fragment
fn letter_pixel(letter: Inked) -> @location(0) vec4<f32> {
    let share = coverage(letter, floor(letter.position.xy));
    if (share <= 0.0) {
        discard;
    }
    return vec4<f32>(paint.color.rgb, paint.color.a * share);
}

// Lines the host drew.

@group(2) @binding(0) var ink: texture_2d<f32>;
@group(2) @binding(1) var ink_sampler: sampler;

struct Pictured {
    @builtin(position) position: vec4<f32>,
    @location(0) at: vec2<f32>,
}

@vertex
fn picture_vertex(@builtin(vertex_index) index: u32) -> Pictured {
    let corner = corner_of(index);
    let p = mix(paint.bounds.xy, paint.bounds.zw, corner);
    var out: Pictured;
    out.position = on_view(paint.at.xy + paint.axes.xy * p.x + paint.axes.zw * p.y);
    out.at = vec2<f32>(corner.x, 1.0 - corner.y);
    return out;
}

@fragment
fn picture_pixel(in: Pictured) -> @location(0) vec4<f32> {
    let share = textureSampleLevel(ink, ink_sampler, in.at, 0.0).r;
    return vec4<f32>(paint.color.rgb, paint.color.a * share);
}
