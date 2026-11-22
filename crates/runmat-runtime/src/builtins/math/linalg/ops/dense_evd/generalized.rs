//! Full generalized EVD: native ZGGEV or pinned portable caller-owned GEVD.
//! Both retain homogeneous eigenvalues through normalization and use the
//! same exact-zero, scale-safe public eigenvalue projection.
use super::{workspace::Buffer, DenseEvdError};
use crate::context::{
    host_allocation::{HostAllocationError, HostAllocationReceipt, HostTypedWorkspace},
    RuntimeContext,
};
use faer::dyn_stack::StackReq;
use num_complex::Complex64;

#[cfg(all(feature = "blas-lapack", not(target_arch = "wasm32")))]
mod native {
    use super::*;
    pub(in crate::builtins::math::linalg::ops::dense_evd) struct Workspace {
        pub real: Buffer<f64>,
        pub work: Option<Buffer<Complex64>>,
    }
    pub(in crate::builtins::math::linalg::ops::dense_evd) fn bytes(
        n: usize,
        _left: bool,
    ) -> Result<u64, HostAllocationError> {
        HostTypedWorkspace::<f64>::quoted_bytes(
            n.checked_mul(8).ok_or(HostAllocationError::Overflow)?,
        )
    }
    impl Workspace {
        pub(in crate::builtins::math::linalg::ops::dense_evd) async fn new(
            n: usize,
            _left: bool,
            runtime: Option<&RuntimeContext>,
            receipt: Option<&HostAllocationReceipt>,
        ) -> Result<Self, DenseEvdError> {
            Ok(Self {
                real: Buffer::new(
                    n.checked_mul(8).ok_or(HostAllocationError::Overflow)?,
                    runtime,
                    receipt,
                )
                .await?,
                work: None,
            })
        }
    }
}

mod portable {
    use super::*;
    pub(in crate::builtins::math::linalg::ops::dense_evd) struct Workspace {
        pub beta: Buffer<Complex64>,
        pub original_mass: Option<Buffer<Complex64>>,
        #[cfg(all(feature = "blas-lapack", not(target_arch = "wasm32")))]
        pub native: Option<super::native::Workspace>,
    }
    pub(in crate::builtins::math::linalg::ops::dense_evd) fn bytes(
        n: usize,
        left: bool,
        control: super::super::threading::Control,
    ) -> Result<u64, HostAllocationError> {
        let mut bytes = HostTypedWorkspace::<Complex64>::quoted_bytes(n)?;
        #[cfg(all(feature = "blas-lapack", not(target_arch = "wasm32")))]
        if control.uses_native() {
            bytes = super::super::add(bytes, super::native::bytes(n, left)?)?;
        }
        let _ = control;
        if left {
            bytes = super::super::add(
                bytes,
                HostTypedWorkspace::<Complex64>::quoted_bytes(
                    n.checked_mul(n).ok_or(HostAllocationError::Overflow)?,
                )?,
            )?;
        }
        Ok(bytes)
    }
    impl Workspace {
        pub(in crate::builtins::math::linalg::ops::dense_evd) async fn new(
            n: usize,
            left: bool,
            control: super::super::threading::Control,
            runtime: Option<&RuntimeContext>,
            receipt: Option<&HostAllocationReceipt>,
        ) -> Result<Self, DenseEvdError> {
            let _ = control;
            Ok(Self {
                #[cfg(all(feature = "blas-lapack", not(target_arch = "wasm32")))]
                native: if control.uses_native() {
                    Some(super::native::Workspace::new(n, left, runtime, receipt).await?)
                } else {
                    None
                },
                beta: Buffer::new(n, runtime, receipt).await?,
                original_mass: if left {
                    Some(
                        Buffer::new(
                            n.checked_mul(n).ok_or(HostAllocationError::Overflow)?,
                            runtime,
                            receipt,
                        )
                        .await?,
                    )
                } else {
                    None
                },
            })
        }
    }
}

pub(super) use portable::{bytes, Workspace};

pub(super) fn requirement(n: usize, left: bool, control: super::threading::Control) -> StackReq {
    if n == 0 {
        return StackReq::EMPTY;
    }
    if control.uses_native() {
        StackReq::EMPTY
    } else {
        super::generalized_kernel::requirement(n, left)
    }
}

#[cfg(all(feature = "blas-lapack", not(target_arch = "wasm32")))]
fn zggev(
    owner: &mut super::workspace::Workspace,
    query: bool,
) -> Result<usize, super::NumericalFailure> {
    if !owner.threading.uses_native() {
        return Err(super::NumericalFailure::Dimension);
    }
    let n = owner.order;
    if n == 0 {
        return Ok(1);
    }
    let order = i32::try_from(n).map_err(|_| super::NumericalFailure::Dimension)?;
    let state = owner.generalized.as_mut().expect("generalized workspace");
    let native = state
        .native
        .as_mut()
        .ok_or(super::NumericalFailure::Dimension)?;
    let mut query_word = [Complex64::new(0.0, 0.0)];
    let mut unused_left = [Complex64::new(0.0, 0.0)];
    let left = owner.left.as_mut().map(Buffer::get_mut);
    let require_left = left.is_some();
    let left = left.unwrap_or(&mut unused_left);
    let work = if query {
        &mut query_word[..]
    } else {
        native.work.as_mut().expect("queried work").get_mut()
    };
    let lwork = if query {
        -1
    } else {
        i32::try_from(work.len()).map_err(|_| super::NumericalFailure::Dimension)?
    };
    let mut info = 0;
    #[cfg(target_os = "macos")]
    let single = owner.threading.native_single();
    // SAFETY: exact n*n coefficient/right/optional-left arrays, n-element
    // alpha/beta and 8*n real scratch are admitted and initialized. All leading
    // dimensions and work lengths are checked before entering the same ZGGEV.
    let mut call = || unsafe {
        lapack::zggev(
            if require_left { b'V' } else { b'N' },
            b'V',
            order,
            owner.matrix.get_mut(),
            order,
            owner.mass.as_mut().expect("generalized B").get_mut(),
            order,
            owner.values.get_mut(),
            state.beta.get_mut(),
            left,
            if require_left { order } else { 1 },
            owner.right.get_mut(),
            order,
            work,
            lwork,
            native.real.get_mut(),
            &mut info,
        );
    };
    #[cfg(target_os = "macos")]
    if single {
        crate::lapack::accelerate_threading::with_single_thread(call)
            .map_err(super::NumericalFailure::NativeThreading)?;
    } else {
        call();
    }
    #[cfg(not(target_os = "macos"))]
    call();
    if info != 0 {
        return Err(if query {
            super::NumericalFailure::LapackQuery(info)
        } else {
            super::NumericalFailure::LapackFailure(info)
        });
    }
    if query {
        let requested = query_word[0].re;
        if !requested.is_finite()
            || requested < 1.0
            || requested.fract() != 0.0
            || requested > f64::from(i32::MAX)
        {
            return Err(super::NumericalFailure::Dimension);
        }
        Ok(requested as usize)
    } else {
        Ok(0)
    }
}

#[cfg(all(feature = "blas-lapack", not(target_arch = "wasm32")))]
pub(super) fn query(
    owner: &mut super::workspace::Workspace,
) -> Result<usize, super::NumericalFailure> {
    if let Some(original) = &mut owner
        .generalized
        .as_mut()
        .expect("generalized")
        .original_mass
    {
        original
            .get_mut()
            .copy_from_slice(owner.mass.as_ref().expect("B").get());
    }
    zggev(owner, true)
}

/// Retain alpha/beta until residual-preserving normalization completes.
/// Tests inspect this internal boundary without a second alpha backing.
pub(super) fn compute_homogeneous(
    owner: &mut super::workspace::Workspace,
) -> Result<(), super::NumericalFailure> {
    #[cfg(all(feature = "blas-lapack", not(target_arch = "wasm32")))]
    if owner.threading.uses_native() {
        zggev(owner, false)?;
        return Ok(());
    }
    {
        super::generalized_kernel::compute(owner).map_err(super::NumericalFailure::Gevd)?;
    }
    Ok(())
}

pub(super) fn compute(
    owner: &mut super::workspace::Workspace,
) -> Result<(), super::NumericalFailure> {
    if owner.order == 0 {
        return Ok(());
    }
    compute_homogeneous(owner)?;
    let state = owner.generalized.as_ref().expect("generalized workspace");
    if let Some(left) = &mut owner.left {
        super::normalization::left(
            left.get_mut(),
            owner.right.get(),
            owner.order,
            super::normalization::Metric::Pencil {
                mass: state
                    .original_mass
                    .as_ref()
                    .expect("left normalization B")
                    .get(),
                beta: state.beta.get(),
            },
        );
    }
    for (alpha, &beta) in owner.values.get_mut().iter_mut().zip(state.beta.get()) {
        *alpha = super::homogeneous_eigenvalue(*alpha, beta);
    }
    Ok(())
}
