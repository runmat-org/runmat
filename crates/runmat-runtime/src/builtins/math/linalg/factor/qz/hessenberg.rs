//! Ordinary Hessenberg reduction and the shared generalized pencil stage.
//!
//! Pencil callers own the matrices and transforms, validate finite
//! coefficients, and reserve scratch. The pencil stage does not allocate
//! or run the subsequent Schur iteration.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::evd::{hessenberg, tridiag};
use faer::linalg::gevd;
use faer::linalg::gevd::gen_hessenberg::GeneralizedHessenbergParams;
use faer::mat::{AsMatMut, MatMut};
use faer::prelude::{Reborrow, ReborrowMut};
use faer::traits::{
    math_utils::{conj, from_real, real},
    ComplexField,
};
use faer::{Mat, Par};

pub(super) fn ordinary_scratch<T: ComplexField>(n: usize, transform: bool) -> StackReq {
    if n < 2 {
        return StackReq::EMPTY;
    }
    let width = n - 1;
    let block = faer::linalg::qr::no_pivoting::factor::recommended_block_size::<T>(width, width);
    // Admission precedes copying the input into backend storage. Reserve
    // the larger legal workspace, not both, before classifying its symmetry.
    ordinary_stage_scratch::<T>(n, width, block, transform, false).or(ordinary_stage_scratch::<T>(
        n, width, block, transform, true,
    ))
}

/// Peak of the sequential QR/reflector stage and generalized reduction.
/// Unlike GEVD, a Hessenberg call has no subsequent Schur stage.
pub(super) fn pencil_scratch<T: ComplexField>(
    n: usize,
    params: GeneralizedHessenbergParams,
) -> StackReq {
    if n == 0 {
        return StackReq::EMPTY;
    }
    use faer::linalg::{householder, qr::no_pivoting::factor, temp_mat_scratch};
    let block = factor::recommended_block_size::<T>(n, n);
    let qr = factor::qr_in_place_scratch::<T>(n, n, block, Par::Seq, Default::default());
    let apply_left = householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(
        n, block, n,
    );
    let apply_transpose =
        householder::apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<T>(
            n, block, n,
        );
    temp_mat_scratch::<T>(block, n)
        .and(qr.or(apply_left).or(apply_transpose))
        .or(gevd::gen_hessenberg::generalized_hessenberg_scratch::<T>(
            n, params,
        ))
}

fn ordinary_stage_scratch<T: ComplexField>(
    n: usize,
    width: usize,
    block: usize,
    transform: bool,
    self_adjoint: bool,
) -> StackReq {
    let reduction = if self_adjoint {
        tridiag::tridiag_in_place_scratch::<T>(n, Par::Seq, Default::default())
    } else {
        hessenberg::hessenberg_in_place_scratch::<T>(n, block, Par::Seq, Default::default())
    };
    let apply = if transform {
        faer::linalg::householder::apply_block_householder_sequence_on_the_right_in_place_scratch::<T>(
            width, block, width,
        )
    } else {
        StackReq::EMPTY
    };
    faer::linalg::temp_mat_scratch::<T>(block, width).and(reduction.or(apply))
}

/// Ordinary similarity reduction. Exactly symmetric or Hermitian inputs
/// use the self-adjoint reduction; no tolerance can erase an authored entry
/// from a nonsymmetric input. Both routes share the retained reflector basis.
pub(super) fn reduce_matrix<T: ComplexField + Copy>(
    mut h: Mat<T>,
    transform: bool,
    zero: T,
    one: T,
) -> Result<(Mat<T>, Option<Mat<T>>), &'static str> {
    let n = h.nrows();
    if h.ncols() != n {
        return Err("Hessenberg input must be square");
    }
    let mut p = transform.then(|| Mat::from_fn(n, n, |i, j| if i == j { one } else { zero }));
    if n < 2 {
        return Ok((h, p));
    }
    let width = n - 1;
    let block = faer::linalg::qr::no_pivoting::factor::recommended_block_size::<T>(width, width);
    let self_adjoint = (0..n).all(|j| (j..n).all(|i| h[(i, j)] == conj(&h[(j, i)])));
    let mut memory = MemBuffer::try_new(ordinary_stage_scratch::<T>(
        n,
        width,
        block,
        transform,
        self_adjoint,
    ))
    .map_err(|_| "Hessenberg workspace allocation failed")?;
    let stack = MemStack::new(&mut memory);
    let (mut householder, stack) =
        unsafe { faer::linalg::temp_mat_uninit::<T, _, _>(block, width, stack) };
    let mut householder = householder.as_mat_mut();
    if self_adjoint {
        tridiag::tridiag_in_place(
            h.as_mut(),
            householder.rb_mut(),
            Par::Seq,
            stack,
            Default::default(),
        );
    } else {
        hessenberg::hessenberg_in_place(
            h.as_mut(),
            householder.rb_mut(),
            Par::Seq,
            stack,
            Default::default(),
        );
    }
    if let Some(p) = p.as_mut() {
        faer::linalg::householder::apply_block_householder_sequence_on_the_right_in_place_with_conj(
            h.as_ref().submatrix(1, 0, width, width),
            householder.rb(),
            faer::Conj::No,
            p.as_mut().submatrix_mut(1, 1, width, width),
            Par::Seq,
            stack,
        );
    }
    for j in 0..n {
        if self_adjoint {
            // The self-adjoint kernel stores its factor in the diagonal
            // and subdiagonal. Drop diagonal imaginary roundoff and recover
            // the upper triangle from the stored subdiagonal.
            h[(j, j)] = from_real::<T>(&real(&h[(j, j)]));
            if j != 0 {
                for i in 0..(j - 1) {
                    h[(i, j)] = zero;
                }
                let below = h[(j, j - 1)];
                h[(j - 1, j)] = conj(&below);
            }
        }
        for i in (j + 2)..n {
            h[(i, j)] = zero;
        }
    }
    Ok((h, p))
}

/// Reduce the pair with `A = left * H * right^H` and
/// `B = left * T * right^H`. An absent left transform preserves the existing
/// right-eigenvector-only QZ path. Both transforms, when present, accumulate
/// into caller-owned storage rather than replacing its authority.
pub(super) fn reduce_pencil_in_place<T: ComplexField + Copy>(
    mut aa: MatMut<'_, T>,
    mut bb: MatMut<'_, T>,
    mut left: Option<MatMut<'_, T>>,
    right: MatMut<'_, T>,
    stack: &mut MemStack,
    params: GeneralizedHessenbergParams,
    zero: T,
) -> Result<(), &'static str> {
    let n = aa.nrows();
    if aa.ncols() != n
        || bb.nrows() != n
        || bb.ncols() != n
        || left
            .as_ref()
            .is_some_and(|q| q.nrows() != n || q.ncols() != n)
        || right.nrows() != n
        || right.ncols() != n
    {
        return Err("generalized Hessenberg factor dimensions are invalid");
    }
    if n == 0 {
        return Ok(());
    }
    let block_size = faer::linalg::qr::no_pivoting::factor::recommended_block_size::<T>(n, n);
    {
        let (mut householder, stack) =
            unsafe { faer::linalg::temp_mat_uninit::<T, _, _>(block_size, n, stack) };
        let mut householder = householder.as_mat_mut();
        faer::linalg::qr::no_pivoting::factor::qr_in_place(
            bb.rb_mut(),
            householder.rb_mut(),
            Par::Seq,
            stack,
            Default::default(),
        );
        faer::linalg::householder::apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
            bb.rb(), householder.rb(), faer::Conj::Yes, aa.rb_mut(), Par::Seq, stack,
        );
        if let Some(left) = left.as_mut() {
            faer::linalg::householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
                bb.rb(), householder.rb(), faer::Conj::No, left.rb_mut(), Par::Seq, stack,
            );
        }
        for j in 0..n {
            for i in (j + 1)..n {
                bb[(i, j)] = zero;
            }
        }
    }
    gevd::gen_hessenberg::generalized_hessenberg(
        aa,
        bb,
        left,
        Some(right),
        Par::Seq,
        stack,
        params,
    );
    Ok(())
}
