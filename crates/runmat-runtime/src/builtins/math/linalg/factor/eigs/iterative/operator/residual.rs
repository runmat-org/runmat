//! Independent original-pencil residual; callable products are not replayed.
use super::{BuiltinResult, Coefficient, Operator, PencilNorms, Scalar, Work};
impl<T: Scalar> Operator<'_, T> {
    /// Verify the original matrix pencil, not merely the inverse action's
    /// Ritz residual. Callable inverse actions cannot manufacture an A view;
    /// their actual cached product transcript supplies the residual instead.
    pub async fn verify_matrix(
        &self,
        values: &[num_complex::Complex64],
        vectors: &[num_complex::Complex64],
        flags: &mut [usize],
        native: &mut [T],
        complex: &mut [num_complex::Complex64],
        norms: Option<PencilNorms>,
        tolerance: f64,
        work: &mut Work<'_>,
    ) -> BuiltinResult<()> {
        use num_complex::Complex64;
        let Coefficient::Matrix(a) = &self.coefficient else {
            return Ok(());
        };
        let n = a.rows();
        let (input, tail) = native.split_at_mut(n);
        let (output, scratch) = tail.split_at_mut(n);
        let (av, bv) = complex.split_at_mut(n);
        for (column, &lambda) in values.iter().enumerate() {
            for value in av.iter_mut().chain(bv.iter_mut()) {
                *value = Complex64::new(0.0, 0.0);
                work.tick().await?;
            }
            let vector = &vectors[column * n..(column + 1) * n];
            for imaginary in [false, true] {
                if imaginary && T::COMPLEX {
                    continue;
                }
                let phase = if imaginary {
                    Complex64::new(0.0, 1.0)
                } else {
                    Complex64::new(1.0, 0.0)
                };
                for (destination, &source) in input.iter_mut().zip(vector) {
                    let source = if T::COMPLEX {
                        source
                    } else {
                        Complex64::new(if imaginary { source.im } else { source.re }, 0.0)
                    };
                    *destination = T::native(source)
                        .ok_or_else(|| super::super::invalid("Ritz vector exceeds native range"))?;
                    work.tick().await?;
                }
                a.apply_converted(input, output, T::native, work.runtime)
                    .await
                    .map_err(|e| super::super::operator_error(work.runtime, e))?;
                for (target, &value) in av.iter_mut().zip(output.iter()) {
                    *target += phase * value.complex();
                    work.tick().await?;
                }
                if self.is_generalized() {
                    self.apply_mass(input, output, scratch, work).await?;
                    for (target, &value) in bv.iter_mut().zip(output.iter()) {
                        *target += phase * value.complex();
                        work.tick().await?;
                    }
                }
            }
            let mut anorm = super::super::residual_norm::Norm::new();
            let mut bnorm = anorm;
            let mut residual = anorm;
            let mut residual_inf = 0.0_f64;
            let mut vector_inf = 0.0_f64;
            for row in 0..n {
                let b = if self.is_generalized() {
                    bv[row]
                } else {
                    vector[row]
                };
                anorm.add(av[row]);
                bnorm.add(b);
                let difference = av[row] - lambda * b;
                residual.add(difference);
                if norms.is_some() {
                    residual_inf = include_magnitude(residual_inf, difference);
                    vector_inf = include_magnitude(vector_inf, vector[row]);
                }
                work.tick().await?;
            }
            let relative = || {
                super::super::residual_norm::converged(residual, anorm, lambda, bnorm, tolerance)
            };
            let converged = match norms {
                Some(PencilNorms { a, b }) => {
                    let magnitude = lambda.norm();
                    let scale = (a + magnitude * b) * vector_inf;
                    if scale.is_finite() && scale > 0.0 {
                        runmat_sparse_solvers::backward_error::eigenpair_backward_error(
                            residual_inf,
                            magnitude,
                            a,
                            b,
                            vector_inf,
                        ) <= tolerance
                    } else {
                        // The scale-free action test still works if the
                        // explicit denominator cannot be represented.
                        relative()
                    }
                }
                None => relative(),
            };
            flags[column] = usize::from(converged);
        }
        work.flush().await
    }
}

fn include_magnitude(previous: f64, value: num_complex::Complex64) -> f64 {
    let magnitude = value.norm();
    if magnitude.is_finite() {
        previous.max(magnitude)
    } else {
        f64::INFINITY
    }
}
