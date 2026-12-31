//! TCP close admission. Public object properties never authorize a socket.

use crate::context::{RuntimeContext, RuntimeTcpCloseScope, RuntimeTcpIssuer};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_builtins::{
    CloseNetworkSelector, CLOSE_NETWORK_SELECTOR_EXTENSION, CLOSE_TCP_CELL_EXTENSION,
    TCPCLIENT_CLASS, TCPSERVER_CLASS,
};
use runmat_value::{ForeignRef, Value};

#[derive(Clone)]
enum Target {
    Endpoint(ForeignRef),
    Scope(RuntimeTcpCloseScope),
}

fn invalid_handle() -> RuntimeError {
    build_runtime_error("close: invalid TCP handle")
        .with_builtin("close")
        .with_identifier("RunMat:close:InvalidHandle")
        .build()
}

fn invalid_argument() -> RuntimeError {
    build_runtime_error("close: invalid networking target")
        .with_builtin("close")
        .with_identifier("RunMat:close:InvalidArgument")
        .build()
}

fn selector(text: &str) -> Option<RuntimeTcpCloseScope> {
    match CloseNetworkSelector::parse(text)? {
        CloseNetworkSelector::Clients => Some(RuntimeTcpCloseScope::Clients),
        CloseNetworkSelector::Servers => Some(RuntimeTcpCloseScope::Servers),
    }
}

fn selector_value(value: &Value) -> Option<RuntimeTcpCloseScope> {
    let text = crate::builtins::common::validation::value_text_scalar_string(value)?;
    selector(&text)
}

fn is_network_target(value: &Value) -> bool {
    match value {
        Value::Object(object) => {
            object.class_name().is(TCPCLIENT_CLASS) || object.class_name().is(TCPSERVER_CLASS)
        }
        Value::Struct(_) => true,
        Value::String(_) | Value::CharArray(_) | Value::StringArray(_) => {
            selector_value(value).is_some()
        }
        Value::Cell(cell) => !cell.data().is_empty() && cell.data().iter().all(is_network_target),
        _ => false,
    }
}

fn collect(value: &Value, targets: &mut Vec<Target>) -> BuiltinResult<()> {
    match value {
        Value::Object(object)
            if object.class_name().is(TCPCLIENT_CLASS)
                || object.class_name().is(TCPSERVER_CLASS) =>
        {
            let authority = object.tcp_authority().cloned().ok_or_else(invalid_handle)?;
            targets.push(Target::Endpoint(authority));
        }
        Value::Struct(_) => return Err(invalid_handle()),
        Value::String(_) | Value::CharArray(_) | Value::StringArray(_) => {
            let scope = selector_value(value).ok_or_else(invalid_argument)?;
            crate::compatibility::ensure_builtin_extension_enabled(
                &CLOSE_NETWORK_SELECTOR_EXTENSION,
                "close",
            )?;
            targets.push(Target::Scope(scope));
        }
        Value::Cell(cell) if !cell.data().is_empty() => {
            crate::compatibility::ensure_builtin_extension_enabled(
                &CLOSE_TCP_CELL_EXTENSION,
                "close",
            )?;
            for value in cell.data() {
                collect(value, targets)?;
            }
        }
        _ => return Err(invalid_argument()),
    }
    Ok(())
}

pub(crate) async fn close_if_network_targets(
    runtime: Option<&RuntimeContext>,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Option<f64>> {
    if args.is_empty() || !args.iter().all(is_network_target) {
        return Ok(None);
    }
    let mut targets = Vec::new();
    for value in args {
        collect(value, &mut targets)?;
    }
    crate::context::outside_effects::admit_network(runtime, "close")?;
    let service = super::transport::service(runtime, "close")?;
    let issuer = RuntimeTcpIssuer::from_context(runtime);
    let mut work = super::transport::NetCooperation::new(runtime, "close");
    let mut any_closed = false;
    for target in targets {
        work.completed(0).await?;
        let result = match target {
            Target::Endpoint(endpoint) => {
                let future = service.close(issuer.clone(), endpoint);
                let outcome = work
                    .await_service(future)
                    .await
                    .map_err(|failure| failure.into_runtime_error("close"))?;
                outcome.map_err(transport_error)?
            }
            Target::Scope(scope) => {
                let future = service.close_scope(issuer.clone(), scope);
                let outcome = work
                    .await_service(future)
                    .await
                    .map_err(|failure| failure.into_runtime_error("close"))?;
                outcome.map_err(transport_error)? != 0
            }
        };
        any_closed |= result;
        work.completed(1).await?;
    }
    Ok(Some(if any_closed { 1.0 } else { 0.0 }))
}

fn transport_error(source: crate::tcp::TcpTransportError) -> RuntimeError {
    build_runtime_error(format!("close: TCP close failed ({source})"))
        .with_builtin("close")
        .with_source(source)
        .build()
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "close/admission_tests.rs"]
mod admission_tests;

#[cfg(test)]
mod tests;
