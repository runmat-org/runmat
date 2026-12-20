use super::integer_symmetry;
use runmat_value::SparseTensor;

/// Compare every stored entry with its transpose partner. Missing entries
/// have value zero, so a one-sided nonzero is still checked.
pub(super) fn check(s: &SparseTensor, hermitian: bool, skew: bool, tol: f64) -> bool {
    if s.rows != s.cols {
        return false;
    }
    let integers = s.integer_storage().map(|a| a.exact_values());
    let real = (!s.is_complex() && integers.is_none()).then(|| s.materialize_f64());
    let pair = |k: usize| {
        if let Some(v) = &real {
            (v[k], 0.)
        } else {
            let runmat_value::ComplexElement(x, y) =
                s.complex_value_at(k).expect("complex storage");
            (x, y)
        }
    };
    for col in 0..s.cols {
        for i in s.col_ptrs[col]..s.col_ptrs[col + 1] {
            let row = s.row_indices[i];
            let start = s.col_ptrs[row];
            let partner = s.row_indices[start..s.col_ptrs[row + 1]]
                .binary_search(&col)
                .ok()
                .map(|j| start + j);
            if let Some(v) = &integers {
                let ok = match partner {
                    None => integer_symmetry::zero_within(&v[i], tol),
                    Some(j) if skew => integer_symmetry::negated_equal_within(&v[i], &v[j], tol),
                    Some(j) => integer_symmetry::equal_within(&v[i], &v[j], tol),
                };
                if !ok {
                    return false;
                }
                continue;
            }
            let (a, b) = pair(i);
            if row == col {
                if a.is_nan() || b.is_nan() {
                    return false;
                }
                let residual = match (hermitian, skew) {
                    (false, false) => 0.,
                    (false, true) => a.hypot(b),
                    (true, false) => b.abs(),
                    (true, true) => a.abs(),
                };
                if residual > tol {
                    return false;
                }
            } else {
                let (c, d) = partner.map(&pair).unwrap_or_default();
                let x = if skew { -c } else { c };
                let y = if skew != hermitian { -d } else { d };
                if !super::issymmetric::complex_within(a, b, x, y, tol) {
                    return false;
                }
            }
        }
    }
    true
}
