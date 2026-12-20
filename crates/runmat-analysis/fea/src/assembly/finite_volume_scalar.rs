//! Bounded cell-centred transport of one scalar on a finite-volume cell complex:
//! steady advection, diffusion and a linearised source,
//!
//! ```text
//! ∇·(ṁ φ) − φ ∇·ṁ = ∇·(Γ ∇φ) + S_c + S_p φ,   S_p ≤ 0,
//! ```
//!
//! discretised so the matrix is an M-matrix (positive diagonal, non-positive off-diagonals,
//! weakly diagonally dominant). Convection is first-order upwind in the non-conservative form,
//! which subtracts the discrete continuity defect so a mass imbalance cannot make the diagonal
//! negative. Diffusion takes the orthogonal (over-relaxed) part of each face gradient
//! implicitly; the non-orthogonal remainder, from the previous iterate's gradient, goes to the
//! right side (deferred correction), so the operator is consistent on skewed tetrahedra while
//! the matrix stays an M-matrix. Sources
//! enter with `S_c ≥ 0` on the right and `−S_p ≥ 0` on the diagonal (Patankar's rule). From
//! any non-negative start the solution is then non-negative, and positive wherever a positive
//! source or inflow value reaches. Turbulence quantities, passive scalars and fluid
//! temperature share this assembly; their physics supplies the coefficients.
use crate::{
    algebra::{
        spmv, ContributionDomain, ContributionId, ContributionProvenance, MatrixProperties,
        OperatorRole, RealSparseAssembler, RealSparseMatrix, SparsePattern,
    },
    solve::shared_sparse::{ambient_plan, control, with_plan, CsrArrays},
    topology::FiniteVolumeTopology,
};
use runmat_sparse_solvers::{
    krylov::{gmres, GmresOptions, KrylovOptions, PreconditionerSide},
    precond::Ilu0,
    SolverError,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ScalarTransportError {
    #[error("scalar transport input inventory or value is invalid: {0}")]
    Invalid(&'static str),
    #[error("scalar transport operator failed: {0}")]
    Operator(String),
    #[error("scalar transport linear solve did not converge: iterations={iterations}, relative_residual={relative_residual}")]
    NotConverged {
        iterations: usize,
        relative_residual: f64,
    },
    #[error("scalar transport cancelled")]
    Cancelled,
}

/// The cell adjacency pattern of a finite-volume complex: each row holds its cell and the
/// cells across its faces, columns sorted. Every cell-centred operator with a one-ring stencil
/// shares it.
pub fn cell_pattern(
    topology: &FiniteVolumeTopology,
) -> Result<SparsePattern, ScalarTransportError> {
    let n = topology.cells.len();
    let mut offsets = Vec::with_capacity(n + 1);
    let mut columns = Vec::with_capacity(n * 5);
    offsets.push(0);
    let mut row = Vec::new();
    for (c, cell) in topology.cells.iter().enumerate() {
        row.clear();
        row.push(c);
        for incidence in cell.faces {
            let face = &topology.faces[incidence.face_index];
            if face.owner != c {
                row.push(face.owner);
            } else if let Some(other) = face.neighbor {
                row.push(other);
            }
        }
        row.sort_unstable();
        row.dedup();
        columns.extend(row.iter().map(|&v| v as u64));
        offsets.push(columns.len() as u64);
    }
    SparsePattern::try_new(n as u64, n as u64, offsets, columns)
        .map_err(|e| ScalarTransportError::Operator(e.to_string()))
}

/// The scalar's condition on one face of the cell complex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarFace {
    /// A face between two cells.
    Interior,
    /// The face value: diffusion toward it, and convection of it where mass enters.
    Value(f64),
    /// No diffusive flux. Mass leaving carries the cell value; mass entering carries `inflow`.
    ZeroGradient { inflow: f64 },
}

/// One steady transport equation's coefficients, all in canonical cell and face order.
pub struct ScalarTransport<'a> {
    pub topology: &'a FiniteVolumeTopology,
    /// Cell adjacency pattern (each row: the cell and its face neighbours).
    pub pattern: &'a SparsePattern,
    /// Mass flux through each face, kg/s, outward from the face owner.
    pub face_mass_flux: &'a [f64],
    /// Diffusivity Γ at each face (kg/(m·s) for a specific quantity).
    pub face_diffusivity: &'a [f64],
    pub faces: &'a [ScalarFace],
    /// Constant source density `S_c ≥ 0` per cell (per unit volume).
    pub source_constant: &'a [f64],
    /// Implicit source coefficient `S_p ≤ 0` per cell (per unit volume).
    pub source_linear: &'a [f64],
    /// Cells whose value is imposed (row replaced by the identity), such as near-wall ω.
    pub fixed: &'a [(usize, f64)],
    /// Cell gradients of the previous iterate for the deferred non-orthogonal diffusion
    /// correction; `None` keeps only the orthogonal part.
    pub previous_gradient: Option<&'a [[f64; 3]]>,
}

/// The assembled system `A φ = b` of one transport equation.
pub struct ScalarSystem {
    pub matrix: RealSparseMatrix,
    pub rhs: Vec<f64>,
    /// Imposed cell values, restored exactly after a solve.
    pub fixed: Vec<(usize, f64)>,
}

impl ScalarTransport<'_> {
    fn validate(&self) -> Result<(), ScalarTransportError> {
        let (cells, faces) = (self.topology.cells.len(), self.topology.faces.len());
        if self.face_mass_flux.len() != faces
            || self.face_diffusivity.len() != faces
            || self.faces.len() != faces
            || self.source_constant.len() != cells
            || self.source_linear.len() != cells
            || self.pattern.rows() != cells
        {
            return Err(ScalarTransportError::Invalid("coefficient inventory"));
        }
        if self.face_mass_flux.iter().any(|v| !v.is_finite())
            || self
                .face_diffusivity
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
            || self
                .source_constant
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
            || self
                .source_linear
                .iter()
                .any(|v| !v.is_finite() || *v > 0.0)
            || self
                .fixed
                .iter()
                .any(|(c, v)| *c >= cells || !v.is_finite())
        {
            return Err(ScalarTransportError::Invalid("coefficient sign or value"));
        }
        for (face, condition) in self.topology.faces.iter().zip(self.faces) {
            let boundary_value = match condition {
                ScalarFace::Interior => None,
                ScalarFace::Value(v) | ScalarFace::ZeroGradient { inflow: v } => Some(*v),
            };
            if face.neighbor.is_some() != boundary_value.is_none()
                || boundary_value.is_some_and(|v| !v.is_finite())
            {
                return Err(ScalarTransportError::Invalid("face condition"));
            }
        }
        Ok(())
    }

    /// Assembles the M-matrix system. With `relaxation` α in (0, 1], the diagonal becomes
    /// `a_P/α` and `(1−α)/α a_P φ_P` joins the right side (implicit under-relaxation toward
    /// `previous`), which keeps the M-matrix property.
    pub fn assemble(
        &self,
        relaxation: f64,
        previous: &[f64],
    ) -> Result<ScalarSystem, ScalarTransportError> {
        self.validate()?;
        let topology = self.topology;
        let n = topology.cells.len();
        if !(relaxation > 0.0 && relaxation <= 1.0) || previous.len() != n {
            return Err(ScalarTransportError::Invalid(
                "relaxation or previous iterate",
            ));
        }
        let mut diagonal = vec![0.0; n];
        let mut rhs = vec![0.0; n];
        let mut off = Vec::with_capacity(2 * topology.faces.len());
        for (f, face) in topology.faces.iter().enumerate() {
            let area = face.owner_area_vector_m2;
            let area_squared = dot(area, area);
            let flux = self.face_mass_flux[f];
            let gamma = self.face_diffusivity[f];
            let owner = face.owner;
            match face.neighbor {
                Some(neighbor) => {
                    let d = sub(
                        topology.cells[neighbor].centroid_m,
                        topology.cells[owner].centroid_m,
                    );
                    let projected = dot(d, area);
                    if projected <= 0.0 || projected.is_nan() {
                        return Err(ScalarTransportError::Invalid("face orientation"));
                    }
                    let diffusion = gamma * area_squared / projected;
                    if let Some(g) = self.previous_gradient {
                        // Γ ∇φ_f·(A − α d) with α = |A|²/(d·A), flux from owner to neighbour.
                        let to_face = norm(sub(face.centroid_m, topology.cells[owner].centroid_m));
                        let to_neighbor =
                            norm(sub(topology.cells[neighbor].centroid_m, face.centroid_m));
                        let w = to_neighbor / (to_face + to_neighbor);
                        let gradient: [f64; 3] =
                            std::array::from_fn(|k| w * g[owner][k] + (1.0 - w) * g[neighbor][k]);
                        let remainder: [f64; 3] =
                            std::array::from_fn(|k| area[k] - area_squared / projected * d[k]);
                        let correction = gamma * dot(gradient, remainder);
                        rhs[owner] += correction;
                        rhs[neighbor] -= correction;
                    }
                    // Owner row: inflow from the neighbour is −flux when flux < 0.
                    let into_owner = diffusion + (-flux).max(0.0);
                    let into_neighbor = diffusion + flux.max(0.0);
                    diagonal[owner] += into_owner;
                    diagonal[neighbor] += into_neighbor;
                    off.push((owner, neighbor, -into_owner));
                    off.push((neighbor, owner, -into_neighbor));
                }
                None => {
                    let inflow = (-flux).max(0.0);
                    match self.faces[f] {
                        ScalarFace::Value(value) => {
                            let d = sub(face.centroid_m, topology.cells[owner].centroid_m);
                            let projected = dot(d, area);
                            if projected <= 0.0 || projected.is_nan() {
                                return Err(ScalarTransportError::Invalid(
                                    "boundary face orientation",
                                ));
                            }
                            let coefficient = gamma * area_squared / projected + inflow;
                            diagonal[owner] += coefficient;
                            rhs[owner] += coefficient * value;
                            if let Some(g) = self.previous_gradient {
                                let remainder: [f64; 3] = std::array::from_fn(|k| {
                                    area[k] - area_squared / projected * d[k]
                                });
                                rhs[owner] += gamma * dot(g[owner], remainder);
                            }
                        }
                        ScalarFace::ZeroGradient { inflow: value } => {
                            diagonal[owner] += inflow;
                            rhs[owner] += inflow * value;
                        }
                        ScalarFace::Interior => {
                            return Err(ScalarTransportError::Invalid("face condition"));
                        }
                    }
                }
            }
        }
        for (c, cell) in topology.cells.iter().enumerate() {
            diagonal[c] -= self.source_linear[c] * cell.volume_m3;
            rhs[c] += self.source_constant[c] * cell.volume_m3;
            if diagonal[c] <= 0.0 || diagonal[c].is_nan() {
                return Err(ScalarTransportError::Invalid(
                    "cell without diffusion, inflow or sink coupling",
                ));
            }
            let relaxed = diagonal[c] / relaxation;
            rhs[c] += (relaxed - diagonal[c]) * previous[c];
            diagonal[c] = relaxed;
            // The deferred non-orthogonal correction is the only explicit term that can be
            // negative. A negative explicit part b < 0 joins the diagonal as the sink
            // (−b/φ*)·φ at the previous iterate φ* > 0 (Patankar's linearisation): the
            // equation is unchanged at φ = φ*, so the converged field is the same, and the
            // system keeps a non-negative right side and a positive solution.
            if rhs[c] < 0.0 && previous[c] > 0.0 {
                diagonal[c] -= rhs[c] / previous[c];
                rhs[c] = 0.0;
            }
        }
        let mut fixed = vec![None; n];
        for &(c, value) in self.fixed {
            fixed[c] = Some(value);
        }
        let mut assembler = RealSparseAssembler::with_pattern(
            self.pattern.clone(),
            OperatorRole::EffectiveTangent,
            MatrixProperties::GENERAL,
        )
        .map_err(|e| ScalarTransportError::Operator(e.to_string()))?;
        assembler.add_contribution(ContributionProvenance {
            domain: ContributionDomain::Fluid,
            contribution_id: ContributionId("finite-volume-scalar-transport".into()),
        });
        for c in 0..n {
            // A fixed cell's row is `a_P φ = a_P value`: scaled like the cell's own equation, so
            // a relative tolerance on the system weighs the transported cells, whose rows scale
            // with their coefficients, and not only the fixed values.
            if let Some(value) = fixed[c] {
                assembler.add(c, c, diagonal[c]);
                rhs[c] = diagonal[c] * value;
            } else {
                assembler.add(c, c, diagonal[c]);
            }
        }
        for (row, column, value) in off {
            if fixed[row].is_none() {
                assembler.add(row, column, value);
            }
        }
        let matrix = assembler
            .finish()
            .map_err(|e| ScalarTransportError::Operator(e.to_string()))?;
        Ok(ScalarSystem {
            matrix,
            rhs,
            fixed: self.fixed.to_vec(),
        })
    }
}

impl ScalarSystem {
    /// `‖b − Aφ‖ / max(‖b‖, ‖Aφ‖)`: the unrelaxed equation's relative residual at `phi`.
    pub fn relative_residual(&self, phi: &[f64]) -> Result<f64, ScalarTransportError> {
        let action =
            spmv(&self.matrix, phi).map_err(|e| ScalarTransportError::Operator(e.into()))?;
        let defect = self
            .rhs
            .iter()
            .zip(&action)
            .fold(0.0f64, |sum, (b, a)| sum.hypot(b - a));
        let scale = norm2(&self.rhs).max(norm2(&action));
        Ok(if scale > 0.0 { defect / scale } else { 0.0 })
    }

    /// Solves from `start` to `relative_tolerance` by GMRES with ILU(0) on the M-matrix.
    /// `lower_bound` clips the Krylov round-off below a bound the exact solution respects
    /// (an M-matrix system with a non-negative right side has a non-negative solution).
    /// Returns the solution and the iterations.
    pub fn solve(
        &self,
        start: &[f64],
        relative_tolerance: f64,
        maximum_iterations: usize,
        lower_bound: Option<f64>,
    ) -> Result<(Vec<f64>, usize), ScalarTransportError> {
        if start.len() != self.rhs.len() || start.iter().any(|v| !v.is_finite()) {
            return Err(ScalarTransportError::Invalid("starting iterate"));
        }
        let arrays = CsrArrays::of(&self.matrix);
        let view = arrays.view();
        let rhs = &self.rhs;
        let solved = with_plan(ambient_plan(), || {
            let preconditioner = Ilu0::new(view, false)?;
            let mut x = start.to_vec();
            let report = gmres(
                &view,
                Some(&preconditioner),
                rhs,
                &mut x,
                &KrylovOptions {
                    rtol: relative_tolerance,
                    max_iterations: maximum_iterations,
                    ..KrylovOptions::default()
                },
                &GmresOptions {
                    restart: 64,
                    side: PreconditionerSide::Right,
                    ..GmresOptions::default()
                },
                control(),
            )?;
            Ok::<_, SolverError>((x, report))
        });
        let (mut x, report) = solved.map_err(|error| match error {
            SolverError::Cancelled => ScalarTransportError::Cancelled,
            other => ScalarTransportError::Operator(other.to_string()),
        })?;
        if !report.converged() {
            return Err(ScalarTransportError::NotConverged {
                iterations: report.iterations,
                relative_residual: report.relative_residual,
            });
        }
        for &(c, value) in &self.fixed {
            x[c] = value;
        }
        for v in &mut x {
            if !v.is_finite() {
                return Err(ScalarTransportError::Invalid("nonfinite scalar solution"));
            }
            if let Some(bound) = lower_bound {
                *v = v.max(bound);
            }
        }
        Ok((x, report.iterations))
    }
}

/// Weighted least-squares cell gradients of `phi`, exact for a linear field: each cell fits
/// the differences to its face neighbours and to the values of its `Value` faces, weighted by
/// 1/|d|². A zero-gradient face asks for zero normal derivative. A cell whose fit is singular
/// takes the Green–Gauss gradient.
pub fn cell_gradient(
    topology: &FiniteVolumeTopology,
    phi: &[f64],
    faces: &[ScalarFace],
) -> Result<Vec<[f64; 3]>, ScalarTransportError> {
    if phi.len() != topology.cells.len() || faces.len() != topology.faces.len() {
        return Err(ScalarTransportError::Invalid("gradient inventory"));
    }
    let mut out = Vec::with_capacity(phi.len());
    for (c, cell) in topology.cells.iter().enumerate() {
        let mut m = [[0.0; 3]; 3];
        let mut b = [0.0; 3];
        let mut green_gauss = [0.0; 3];
        for incidence in cell.faces {
            let face = &topology.faces[incidence.face_index];
            let (d, difference, face_value) = match face.neighbor {
                Some(_) => {
                    let other = if face.owner == c {
                        face.neighbor.unwrap_or(c)
                    } else {
                        face.owner
                    };
                    let d = sub(topology.cells[other].centroid_m, cell.centroid_m);
                    let to_face = norm(sub(face.centroid_m, cell.centroid_m));
                    let w = to_face
                        / (to_face + norm(sub(topology.cells[other].centroid_m, face.centroid_m)));
                    (d, phi[other] - phi[c], (1.0 - w) * phi[c] + w * phi[other])
                }
                None => match faces[incidence.face_index] {
                    ScalarFace::Value(v) => (sub(face.centroid_m, cell.centroid_m), v - phi[c], v),
                    _ => {
                        let area = face.owner_area_vector_m2;
                        let unit = dot(area, area).sqrt();
                        let normal = [area[0] / unit, area[1] / unit, area[2] / unit];
                        let reach = dot(sub(face.centroid_m, cell.centroid_m), normal);
                        (
                            [normal[0] * reach, normal[1] * reach, normal[2] * reach],
                            0.0,
                            phi[c],
                        )
                    }
                },
            };
            let sign = f64::from(incidence.sign);
            for (g, a) in green_gauss.iter_mut().zip(face.owner_area_vector_m2) {
                *g += sign * face_value * a;
            }
            let weight = 1.0 / dot(d, d);
            for r in 0..3 {
                b[r] += weight * d[r] * difference;
                for s in 0..3 {
                    m[r][s] += weight * d[r] * d[s];
                }
            }
        }
        out.push(solve3(m, b).unwrap_or_else(|| green_gauss.map(|g| g / cell.volume_m3)));
    }
    Ok(out)
}

/// Solution of the symmetric 3×3 system `m x = b` by Cramer's rule, `None` when `m` is
/// numerically singular.
fn solve3(m: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = |a: [[f64; 3]; 3]| {
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    };
    let scale = m.iter().flatten().fold(0.0f64, |s, v| s.max(v.abs()));
    let d = det(m);
    if d.abs().partial_cmp(&(1e-12 * scale.powi(3))) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let column = |k: usize| {
        let mut a = m;
        for r in 0..3 {
            a[r][k] = b[r];
        }
        det(a) / d
    };
    Some([column(0), column(1), column(2)])
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm2(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |sum, x| sum.hypot(*x))
}

#[cfg(test)]
mod tests;
