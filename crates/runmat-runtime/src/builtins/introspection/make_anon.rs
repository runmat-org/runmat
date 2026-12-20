pub use runmat_builtins::MAKE_ANON_DESCRIPTOR;
use runmat_macros::runtime_builtin;
use runmat_value::Value;

pub async fn make_anon_builtin(params: String, body: String) -> crate::BuiltinResult<Value> {
    crate::make_anon_builtin(params, body).await
}

#[runtime_builtin(
    name = "make_anon",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::make_anon"
)]
pub async fn make_anon_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &MAKE_ANON_DESCRIPTOR,
        &runmat_builtins::MAKE_ANON_ERROR_OUTPUTS,
        "make_anon",
    )?;
    if args.len() != 2 {
        return Err(crate::runtime_descriptor_error(
            "make_anon",
            &runmat_builtins::MAKE_ANON_ERROR_ARITY,
        ));
    }
    use crate::context::host_allocation::{
        host_allocation_runtime_error, HostAllocationPolicy, HostAllocationReceipt,
    };
    let policy = HostAllocationReceipt::policy(runtime.as_ref()).map_err(|cause| {
        host_allocation_runtime_error(
            runtime.as_ref(),
            "RunMat:Placement:ResourceLimit",
            "make_anon: allocation authority unavailable",
            cause,
        )
    })?;
    if policy == HostAllocationPolicy::Managed {
        return Err(crate::build_runtime_error(
            "make_anon: construction backing has no certified finite-resource bound",
        )
        .with_builtin("make_anon")
        .with_identifier("RunMat:Placement:InsufficientResourceEvidence")
        .build());
    }
    let future = async {
        let first: String = (&args[0]).try_into()?;
        let second: String = (&args[1]).try_into()?;
        let result = make_anon_builtin(first, second).await;
        drop(args);
        result
    };
    match runtime.as_ref() {
        Some(context) => context.scope(future).await,
        None => future.await,
    }
}

#[cfg(test)]
mod canonical_tests;
