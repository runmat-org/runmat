/// How smoothed-aggregation multigrid groups the unknowns: the degrees of freedom per node and
/// the near-nullspace its tentative prolongators reproduce exactly.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MultigridLayout<'a> {
    /// Degrees of freedom per node: 1 for a scalar field, 3 for a translational solid.
    pub block_size: usize,
    /// Near-nullspace vectors, such as a solid's six rigid-body modes. `None` keeps one constant
    /// per component.
    pub near_nullspace: Option<&'a runmat_sparse_solvers::precond::NearNullspace>,
}

impl<'a> MultigridLayout<'a> {
    /// One unknown per node with the constant near-nullspace.
    pub(crate) const SCALAR: Self = Self {
        block_size: 1,
        near_nullspace: None,
    };

    /// Nodal blocks without a near-nullspace beyond the per-component constants.
    pub(crate) const fn blocks(block_size: usize) -> Self {
        Self {
            block_size,
            near_nullspace: None,
        }
    }

    /// A translational solid with node-major rows (`u_x, u_y, u_z` per node) and its rigid-body
    /// modes: the layout the elastic plan sizes its hierarchy for (`estimate::amg_bytes(.., 3)`).
    pub(crate) const fn translational_solid(
        rigid_body_modes: &'a runmat_sparse_solvers::precond::NearNullspace,
    ) -> Self {
        Self {
            block_size: 3,
            near_nullspace: Some(rigid_body_modes),
        }
    }

    pub(crate) fn amg_options(&self) -> runmat_sparse_solvers::precond::AmgOptions {
        let block_size = self.block_size.max(1);
        runmat_sparse_solvers::precond::AmgOptions {
            block_size,
            near_nullspace: self.near_nullspace.cloned(),
            strength_threshold: if block_size > 1 { 0.02 } else { 0.0 },
            ..Default::default()
        }
    }
}
