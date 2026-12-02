pub const F32: &str = r#"const WORKGROUP_SIZE: u32 = {{WORKGROUP_SIZE}}u;
{{FINITE_F32_HELPER}}

const VERTICES_PER_BAR: u32 = 6u;

struct VertexRaw {
    data: array<f32, 12u>,
};

struct BarParams {
    color: vec4<f32>,
    bar_width: f32,
    row_count: u32,
    series_index: u32,
    series_count: u32,
    source_row_count: u32,
    transpose_source: u32,
    group_index: u32,
    group_count: u32,
    orientation: u32,
    bar_layout: u32,
    has_positions: u32,
};

@group(0) @binding(0)
var<storage, read> values: array<f32>;

@group(0) @binding(1)
var<storage, read_write> out_vertices: array<VertexRaw>;

@group(0) @binding(2)
var<uniform> params: BarParams;

// Bar centers from X (bar(x, y)); unused when has_positions is 0.
@group(0) @binding(3)
var<storage, read> positions: array<f32>;

fn bar_center(idx: u32) -> f32 {
    if (params.has_positions == 1u) {
        return positions[idx];
    }
    return f32(idx) + 1.0;
}

fn encode_vertex(position: vec3<f32>) -> VertexRaw {
    var vertex: VertexRaw;
    vertex.data[0u] = position.x;
    vertex.data[1u] = position.y;
    vertex.data[2u] = position.z;
    vertex.data[3u] = params.color.x;
    vertex.data[4u] = params.color.y;
    vertex.data[5u] = params.color.z;
    vertex.data[6u] = params.color.w;
    vertex.data[7u] = 0.0;
    vertex.data[8u] = 0.0;
    vertex.data[9u] = 1.0;
    vertex.data[10u] = 0.0;
    vertex.data[11u] = 0.0;
    return vertex;
}

fn write_vertices(base_index: u32, quad: array<vec3<f32>, 4u>) {
    out_vertices[base_index + 0u] = encode_vertex(quad[0u]);
    out_vertices[base_index + 1u] = encode_vertex(quad[1u]);
    out_vertices[base_index + 2u] = encode_vertex(quad[2u]);
    out_vertices[base_index + 3u] = encode_vertex(quad[0u]);
    out_vertices[base_index + 4u] = encode_vertex(quad[2u]);
    out_vertices[base_index + 5u] = encode_vertex(quad[3u]);
}

fn build_vertical_quad(idx: u32, start: f32, end: f32, per_group_width: f32, local_offset: f32) -> array<vec3<f32>, 4u> {
    let center = bar_center(idx) + local_offset;
    let half = per_group_width * 0.5;
    let left = center - half;
    let right = center + half;
    let bottom = min(start, end);
    let top = max(start, end);

    return array<vec3<f32>, 4u>(
        vec3<f32>(left, bottom, 0.0),
        vec3<f32>(right, bottom, 0.0),
        vec3<f32>(right, top, 0.0),
        vec3<f32>(left, top, 0.0),
    );
}

fn build_horizontal_quad(idx: u32, start: f32, end: f32, per_group_width: f32, local_offset: f32) -> array<vec3<f32>, 4u> {
    let center = bar_center(idx) + local_offset;
    let half = per_group_width * 0.5;
    let bottom = center - half;
    let top = center + half;
    let left = min(start, end);
    let right = max(start, end);

    return array<vec3<f32>, 4u>(
        vec3<f32>(left, bottom, 0.0),
        vec3<f32>(right, bottom, 0.0),
        vec3<f32>(right, top, 0.0),
        vec3<f32>(left, top, 0.0),
    );
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.row_count) {
        return;
    }

    let safe_group_count = max(params.group_count, 1u);
    let per_group_width = max(params.bar_width / f32(safe_group_count), 0.01);
    let group_offset_start = -params.bar_width * 0.5;
    let local_offset = group_offset_start
        + per_group_width * f32(min(params.group_index, safe_group_count - 1u))
        + per_group_width * 0.5;
    let source_stride = max(params.source_row_count, 1u);
    var value_index: u32;
    if (params.transpose_source == 1u) {
        value_index = idx * source_stride + params.series_index;
    } else {
        value_index = params.series_index * source_stride + idx;
    }
    let value = values[value_index];

    var base_pos = 0.0;
    var base_neg = 0.0;
    if (params.bar_layout == 1u && params.series_index > 0u) {
        var col: u32 = 0u;
        loop {
            if (col >= params.series_index) {
                break;
            }
            var prev_index: u32;
            if (params.transpose_source == 1u) {
                prev_index = idx * source_stride + col;
            } else {
                prev_index = col * source_stride + idx;
            }
            let prev = values[prev_index];
            if (isFinite(prev)) {
                if (prev >= 0.0) {
                    base_pos += prev;
                } else {
                    base_neg += prev;
                }
            }
            col = col + 1u;
        }
    }

    var start = 0.0;
    var end = 0.0;
    if (!isFinite(value)) {
        start = 0.0;
        end = 0.0;
    } else if (params.bar_layout == 1u) {
        if (value >= 0.0) {
            start = base_pos;
            end = base_pos + value;
        } else {
            start = base_neg + value;
            end = base_neg;
        }
    } else {
        start = 0.0;
        end = value;
    }

    var quad: array<vec3<f32>, 4u>;
    if (params.orientation == 0u) {
        quad = build_vertical_quad(idx, start, end, per_group_width, local_offset);
    } else {
        quad = build_horizontal_quad(idx, start, end, per_group_width, local_offset);
    }

    let base_index = idx * VERTICES_PER_BAR;
    write_vertices(base_index, quad);
}
"#;

pub const F64: &str = r#"const WORKGROUP_SIZE: u32 = {{WORKGROUP_SIZE}}u;
{{FINITE_F32_HELPER}}

const VERTICES_PER_BAR: u32 = 6u;

struct VertexRaw {
    data: array<f32, 12u>,
};

struct BarParams {
    color: vec4<f32>,
    bar_width: f32,
    row_count: u32,
    series_index: u32,
    series_count: u32,
    source_row_count: u32,
    transpose_source: u32,
    group_index: u32,
    group_count: u32,
    orientation: u32,
    bar_layout: u32,
    has_positions: u32,
};

@group(0) @binding(0)
var<storage, read> values: array<f64>;

@group(0) @binding(1)
var<storage, read_write> out_vertices: array<VertexRaw>;

@group(0) @binding(2)
var<uniform> params: BarParams;

// Bar centers from X (bar(x, y)); unused when has_positions is 0.
@group(0) @binding(3)
var<storage, read> positions: array<f32>;

fn bar_center(idx: u32) -> f32 {
    if (params.has_positions == 1u) {
        return positions[idx];
    }
    return f32(idx) + 1.0;
}

fn encode_vertex(position: vec3<f32>) -> VertexRaw {
    var vertex: VertexRaw;
    vertex.data[0u] = position.x;
    vertex.data[1u] = position.y;
    vertex.data[2u] = position.z;
    vertex.data[3u] = params.color.x;
    vertex.data[4u] = params.color.y;
    vertex.data[5u] = params.color.z;
    vertex.data[6u] = params.color.w;
    vertex.data[7u] = 0.0;
    vertex.data[8u] = 0.0;
    vertex.data[9u] = 1.0;
    vertex.data[10u] = 0.0;
    vertex.data[11u] = 0.0;
    return vertex;
}

fn write_vertices(base_index: u32, quad: array<vec3<f32>, 4u>) {
    out_vertices[base_index + 0u] = encode_vertex(quad[0u]);
    out_vertices[base_index + 1u] = encode_vertex(quad[1u]);
    out_vertices[base_index + 2u] = encode_vertex(quad[2u]);
    out_vertices[base_index + 3u] = encode_vertex(quad[0u]);
    out_vertices[base_index + 4u] = encode_vertex(quad[2u]);
    out_vertices[base_index + 5u] = encode_vertex(quad[3u]);
}

fn build_vertical_quad(idx: u32, start: f32, end: f32, per_group_width: f32, local_offset: f32) -> array<vec3<f32>, 4u> {
    let center = bar_center(idx) + local_offset;
    let half = per_group_width * 0.5;
    let left = center - half;
    let right = center + half;
    let bottom = min(start, end);
    let top = max(start, end);

    return array<vec3<f32>, 4u>(
        vec3<f32>(left, bottom, 0.0),
        vec3<f32>(right, bottom, 0.0),
        vec3<f32>(right, top, 0.0),
        vec3<f32>(left, top, 0.0),
    );
}

fn build_horizontal_quad(idx: u32, start: f32, end: f32, per_group_width: f32, local_offset: f32) -> array<vec3<f32>, 4u> {
    let center = bar_center(idx) + local_offset;
    let half = per_group_width * 0.5;
    let bottom = center - half;
    let top = center + half;
    let left = min(start, end);
    let right = max(start, end);

    return array<vec3<f32>, 4u>(
        vec3<f32>(left, bottom, 0.0),
        vec3<f32>(right, bottom, 0.0),
        vec3<f32>(right, top, 0.0),
        vec3<f32>(left, top, 0.0),
    );
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.row_count) {
        return;
    }

    let safe_group_count = max(params.group_count, 1u);
    let per_group_width = max(params.bar_width / f32(safe_group_count), 0.01);
    let group_offset_start = -params.bar_width * 0.5;
    let local_offset = group_offset_start
        + per_group_width * f32(min(params.group_index, safe_group_count - 1u))
        + per_group_width * 0.5;
    let source_stride = max(params.source_row_count, 1u);
    var value_index: u32;
    if (params.transpose_source == 1u) {
        value_index = idx * source_stride + params.series_index;
    } else {
        value_index = params.series_index * source_stride + idx;
    }
    let value = f32(values[value_index]);

    var base_pos = 0.0;
    var base_neg = 0.0;
    if (params.bar_layout == 1u && params.series_index > 0u) {
        var col: u32 = 0u;
        loop {
            if (col >= params.series_index) {
                break;
            }
            var prev_index: u32;
            if (params.transpose_source == 1u) {
                prev_index = idx * source_stride + col;
            } else {
                prev_index = col * source_stride + idx;
            }
            let prev = f32(values[prev_index]);
            if (isFinite(prev)) {
                if (prev >= 0.0) {
                    base_pos += prev;
                } else {
                    base_neg += prev;
                }
            }
            col = col + 1u;
        }
    }

    var start = 0.0;
    var end = 0.0;
    if (!isFinite(value)) {
        start = 0.0;
        end = 0.0;
    } else if (params.bar_layout == 1u) {
        if (value >= 0.0) {
            start = base_pos;
            end = base_pos + value;
        } else {
            start = base_neg + value;
            end = base_neg;
        }
    } else {
        start = 0.0;
        end = value;
    }

    var quad: array<vec3<f32>, 4u>;
    if (params.orientation == 0u) {
        quad = build_vertical_quad(idx, start, end, per_group_width, local_offset);
    } else {
        quad = build_horizontal_quad(idx, start, end, per_group_width, local_offset);
    }

    let base_index = idx * VERTICES_PER_BAR;
    write_vertices(base_index, quad);
}
"#;

/// Binary64 words, decoded to f32 in the shader, for devices without SHADER_F64.
/// Native F64 gpuArray buffers can live on an F32 provider; the packer then reads
/// each value as two u32 words instead of compiling an f64 shader the device rejects.
const F64_WORDS_DECODER: &str = r#"var<storage, read> values: array<vec2<u32>>;

// Round a binary64 value (little-endian words) to binary32 without f64 support.
fn f64_words_to_f32(words: vec2<u32>) -> f32 {
    let low = words.x;
    let high = words.y;
    let sign_bit = high & 0x80000000u;
    let sign = select(1.0, -1.0, sign_bit != 0u);
    let exponent = i32((high >> 20u) & 0x7ffu);
    let mantissa_high = high & 0xfffffu;
    if (exponent == 0x7ff) {
        if (mantissa_high == 0u && low == 0u) {
            return bitcast<f32>(sign_bit | 0x7f800000u);
        }
        return bitcast<f32>(sign_bit | 0x7fc00000u);
    }
    // Binary64 subnormals lie below the binary32 range.
    if (exponent == 0) {
        return 0.0 * sign;
    }
    let e = exponent - 1023;
    if (e > 127) {
        return bitcast<f32>(sign_bit | 0x7f800000u);
    }
    if (e < -149) {
        return 0.0 * sign;
    }
    let mantissa = 1.0 + f32(mantissa_high) * (1.0 / 1048576.0) + f32(low) * (1.0 / 4503599627370496.0);
    return sign * ldexp(mantissa, e);
}"#;

/// The F32 template reading binary64 values through [`F64_WORDS_DECODER`].
pub fn f64_words() -> String {
    F32.replace("var<storage, read> values: array<f32>;", F64_WORDS_DECODER)
        .replace(
            "values[value_index]",
            "f64_words_to_f32(values[value_index])",
        )
        .replace("values[prev_index]", "f64_words_to_f32(values[prev_index])")
}
