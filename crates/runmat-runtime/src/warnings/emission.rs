use crate::console::{record_console_line, ConsoleStream};
use crate::warning_store::{self, RuntimeWarning};
use crate::{build_runtime_error, RuntimeError};

use super::policy::{with_policy, WarningAction};

pub(crate) struct WarningRequest<'a> {
    pub(crate) builtin: &'a str,
    pub(crate) identifier: &'a str,
    pub(crate) message: &'a str,
    pub(crate) show_identifier: bool,
}

pub(crate) fn emit(request: WarningRequest<'_>) -> Result<(), RuntimeError> {
    let warning = RuntimeWarning {
        identifier: request.identifier.to_string(),
        message: request.message.to_string(),
    };
    let action = with_policy(|policy| {
        let action = policy.action_for(request.identifier);
        // Display policy controls output. lastwarn observes even a suppressed warning.
        policy.record_last(warning.clone());
        action
    });

    match action {
        WarningAction::Suppress => Ok(()),
        WarningAction::Display => {
            display(&warning, request.show_identifier)?;
            warning_store::push(&warning.identifier, &warning.message);
            if let Some(context) = crate::context::legacy::active() {
                context.observe_debugger_warning(&warning.identifier);
                if context.strict_tests() {
                    crate::testing::record_strict_warning_failure(&warning);
                }
            }
            notify_host(warning);
            Ok(())
        }
        WarningAction::AsError => {
            warning_store::push(&warning.identifier, &warning.message);
            notify_host(warning.clone());
            Err(build_runtime_error(warning.message)
                .with_builtin(request.builtin)
                .with_identifier(warning.identifier)
                .build())
        }
    }
}

fn display(warning: &RuntimeWarning, show_identifier: bool) -> Result<(), RuntimeError> {
    let (backtrace, verbose) =
        with_policy(|policy| (policy.backtrace_enabled(), policy.verbose_enabled()));
    emit_line(format!("Warning: {}", warning.message))?;
    if show_identifier {
        emit_line(format!("identifier: {}", warning.identifier))?;
    }
    if verbose {
        emit_line(format!(
            "(Type \"warning('off','{}')\" to suppress this warning.)",
            warning.identifier
        ))?;
    }
    for frame in crate::debug_context::current_frames() {
        if frame.line == 0 {
            continue;
        }
        let name = if frame.function.is_empty() {
            frame.file
        } else {
            frame.function
        };
        emit_line(format!("In {name} (line {})", frame.line))?;
        if !backtrace {
            break;
        }
    }
    Ok(())
}

fn notify_host(warning: RuntimeWarning) {
    if let Some(context) = crate::context::legacy::active() {
        if let Some(host) = context.service_ports().host() {
            host.warning(warning);
        }
    }
}

fn emit_line(line: String) -> Result<(), RuntimeError> {
    tracing::warn!("{line}");
    record_console_line(ConsoleStream::Stdout, line)
}
