//! The selected local mail command runs through the invocation's process owner.

use std::path::PathBuf;

use runmat_process_host::environment::EnvironmentPolicy;
use runmat_process_host::HostCommand;

use super::{sendmail_error, sendmail_error_with_source, BuiltinResult, SendmailFailure};
use crate::context::process_invocation::{self, ProcessInvocationError};
use crate::context::RuntimeContext;

pub(super) async fn run(
    runtime: Option<&RuntimeContext>,
    executable: PathBuf,
    executable_authority: Option<&runmat_filesystem::CapturedNativePath>,
    recipients: &[String],
    message: String,
) -> BuiltinResult<()> {
    let mut command = HostCommand::new(executable.clone());
    command.arguments = vec!["-t".into(), "-oi".into()];
    command.environment_policy = EnvironmentPolicy::Inherit;
    let output = process_invocation::output_complete(
        runtime,
        command,
        Some(message.into_bytes()),
        executable_authority,
    )
    .await
    .map_err(mail_process_error)?;
    if output.exit.success {
        return Ok(());
    }
    let detail = String::from_utf8_lossy(&output.stderr);
    Err(sendmail_error(
        SendmailFailure::Command,
        format!(
            "sendmail: {} failed for {} ({})",
            executable.display(),
            recipients.join(", "),
            detail.trim()
        ),
    ))
}

fn mail_process_error(source: ProcessInvocationError) -> crate::RuntimeError {
    match source {
        ProcessInvocationError::ResourceEvidence => crate::build_runtime_error(
            "sendmail: complete command output has no certified finite resource bound",
        )
        .with_identifier("RunMat:Placement:InsufficientResourceEvidence")
        .with_builtin("sendmail")
        .build(),
        ProcessInvocationError::Capability(source) => source.into_runtime_error(),
        ProcessInvocationError::Execution(source) => source.into_runtime_error(),
        ProcessInvocationError::DirectoryCapture(source)
        | ProcessInvocationError::StaleDirectory(source) => sendmail_error_with_source(
            SendmailFailure::Command,
            format!("sendmail: process directory unavailable: {source}"),
            source,
        ),
        ProcessInvocationError::Host(source) => sendmail_error_with_source(
            SendmailFailure::Command,
            format!("sendmail: {source}"),
            source,
        ),
        ProcessInvocationError::NoNativeDirectory | ProcessInvocationError::NoRevocation => {
            sendmail_error(SendmailFailure::Command, format!("sendmail: {source}"))
        }
        ProcessInvocationError::ForeignExecutableOwner
        | ProcessInvocationError::WrongExecutableGrant
        | ProcessInvocationError::NoExecutableRevocation => {
            sendmail_error(SendmailFailure::Command, format!("sendmail: {source}"))
        }
        ProcessInvocationError::StaleExecutable(source) => sendmail_error_with_source(
            SendmailFailure::Command,
            format!("sendmail: local executable authority revoked: {source}"),
            source,
        ),
        ProcessInvocationError::ReadArgument(source) => sendmail_error_with_source(
            SendmailFailure::Command,
            format!("sendmail: {source}"),
            source,
        ),
    }
}

#[cfg(test)]
#[path = "sendmail_process_tests.rs"]
mod tests;
