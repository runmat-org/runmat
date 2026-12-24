//! 3x3 tensor arithmetic of the impact kernels. Matrices are row major; symmetric tensors are
//! ordered xx, yy, zz, yz, xz, xy with tensor (not engineering) shear.

pub(super) type Mat3 = [[f64; 3]; 3];
pub(super) type Sym3 = [f64; 6];

pub(super) const IDENTITY_SYM: Sym3 = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];

#[inline(always)]
pub(super) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
pub(super) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
pub(super) fn add_scaled(a: [f64; 3], scale: f64, b: [f64; 3]) -> [f64; 3] {
    [
        a[0] + scale * b[0],
        a[1] + scale * b[1],
        a[2] + scale * b[2],
    ]
}

#[inline(always)]
pub(super) fn scaled(a: [f64; 3], scale: f64) -> [f64; 3] {
    [a[0] * scale, a[1] * scale, a[2] * scale]
}

#[inline(always)]
pub(super) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
pub(super) fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// `a` divided by its length, or `None` when the length is zero or not finite.
#[inline(always)]
pub(super) fn unit(a: [f64; 3]) -> Option<[f64; 3]> {
    let length = norm(a);
    (length.is_finite() && length > 0.0).then(|| scaled(a, length.recip()))
}

#[inline(always)]
pub(super) fn multiply(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

/// Inverse and determinant. The inverse is meaningless when the determinant is not positive;
/// callers test the determinant.
#[inline(always)]
pub(super) fn invert(m: &Mat3) -> (Mat3, f64) {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let determinant = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let r = determinant.recip();
    (
        [
            [
                c00 * r,
                (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * r,
                (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * r,
            ],
            [
                c01 * r,
                (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * r,
                (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * r,
            ],
            [
                c02 * r,
                (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * r,
                (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * r,
            ],
        ],
        determinant,
    )
}

/// `a b^T`.
#[inline(always)]
pub(super) fn multiply_transposed(a: &Mat3, b: &Mat3) -> Mat3 {
    a.map(|row| b.map(|other| dot(row, other)))
}

/// Adds the outer product `x g^T`.
#[inline(always)]
pub(super) fn add_outer(out: &mut Mat3, x: &[f64; 3], g: &[f64; 3]) {
    for (row, x) in out.iter_mut().zip(x) {
        for (entry, g) in row.iter_mut().zip(g) {
            *entry += x * g;
        }
    }
}

#[inline(always)]
pub(super) fn full(s: &Sym3) -> Mat3 {
    [[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]]
}

/// `a s a^T` for symmetric `s`.
#[inline(always)]
pub(super) fn push_forward(a: &Mat3, s: &Sym3) -> Sym3 {
    let t = multiply(a, &full(s));
    let entry = |i: usize, j: usize| t[i][0] * a[j][0] + t[i][1] * a[j][1] + t[i][2] * a[j][2];
    [
        entry(0, 0),
        entry(1, 1),
        entry(2, 2),
        entry(1, 2),
        entry(0, 2),
        entry(0, 1),
    ]
}

/// `a a^T`.
#[inline(always)]
pub(super) fn outer_gram(a: &Mat3) -> Sym3 {
    let entry = |i: usize, j: usize| a[i][0] * a[j][0] + a[i][1] * a[j][1] + a[i][2] * a[j][2];
    [
        entry(0, 0),
        entry(1, 1),
        entry(2, 2),
        entry(1, 2),
        entry(0, 2),
        entry(0, 1),
    ]
}

#[inline(always)]
pub(super) fn trace(s: &Sym3) -> f64 {
    s[0] + s[1] + s[2]
}

/// Deviator of `s` and one third of its trace.
#[inline(always)]
pub(super) fn deviator(s: &Sym3) -> (Sym3, f64) {
    let mean = trace(s) / 3.0;
    (
        [s[0] - mean, s[1] - mean, s[2] - mean, s[3], s[4], s[5]],
        mean,
    )
}

/// `s : s` with tensor shear counted twice.
#[inline(always)]
pub(super) fn contraction(s: &Sym3) -> f64 {
    s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])
}

#[inline(always)]
pub(super) fn determinant_sym(s: &Sym3) -> f64 {
    s[0] * (s[1] * s[2] - s[3] * s[3]) - s[5] * (s[5] * s[2] - s[3] * s[4])
        + s[4] * (s[5] * s[3] - s[1] * s[4])
}

/// Mean `m` and spread `p` of a symmetric tensor: its largest eigenvalue is `m + 2 p cos(phi)`
/// with `phi` between 0 and 60 degrees.
#[inline(always)]
fn spectrum(s: &Sym3) -> (Sym3, f64, f64) {
    let (d, mean) = deviator(s);
    (d, mean, (contraction(&d) / 6.0).sqrt())
}

/// Upper bound of the largest eigenvalue, without trigonometry.
#[inline(always)]
pub(super) fn largest_eigenvalue_bound(s: &Sym3) -> f64 {
    let (_, mean, spread) = spectrum(s);
    mean + 2.0 * spread
}

/// Largest eigenvalue of a symmetric tensor.
pub(super) fn largest_eigenvalue(s: &Sym3) -> f64 {
    let (d, mean, spread) = spectrum(s);
    if spread <= f64::EPSILON * mean.abs() {
        return mean;
    }
    let cosine = (0.5 * determinant_sym(&d) / (spread * spread * spread)).clamp(-1.0, 1.0);
    mean + 2.0 * spread * (cosine.acos() / 3.0).cos()
}
