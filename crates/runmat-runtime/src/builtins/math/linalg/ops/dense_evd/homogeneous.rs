//! Project the homogeneous EVD result without an absolute zero threshold.
use num_complex::Complex64;

pub(crate) fn homogeneous_eigenvalue(alpha: Complex64, beta: Complex64) -> Complex64 {
    if beta.re == 0.0 && beta.im == 0.0 {
        return if alpha.re == 0.0 && alpha.im == 0.0 {
            Complex64::new(f64::NAN, f64::NAN)
        } else {
            // Preserve eig's existing signed-component infinity convention.
            fn infinite(value: f64) -> f64 {
                if value == 0.0 {
                    value
                } else {
                    value.signum() * f64::INFINITY
                }
            }
            Complex64::new(infinite(alpha.re), infinite(alpha.im))
        };
    }
    match super::super::complex_division::divide_finite_components(
        alpha.re, alpha.im, beta.re, beta.im,
    ) {
        Some((real, imag)) => Complex64::new(real, imag),
        // Coefficients are checked finite at the numerical boundary. Keep
        // existing IEEE propagation for a nonfinite numerical solver result.
        None => alpha / beta,
    }
}

#[cfg(test)]
mod tests;
