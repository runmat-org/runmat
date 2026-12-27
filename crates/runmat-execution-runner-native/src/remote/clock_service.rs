//! Answers the clock commands of the waves while the program of the driver goes on.

use std::sync::Arc;
use std::time::Duration;

use runmat_execution_transport_native::control::{DriverAuthority, DriverControlPlane};

use super::clock_observer::{observe_end, ClockCommand};
use super::config::DriverClockParent;
use super::pool_wait::{await_running_operation, ExecutionFuture, RunningWait};
use super::recovery::RemoteRecoveryPublisher;
use super::RemotePoolDriver;
use crate::{NativeExecutionError, NativeExecutionResult};

/// What the driver answers clock commands with.
pub(super) struct ClockService<'a, 'p> {
    pub(super) control: &'a dyn DriverControlPlane,
    pub(super) authority: &'a DriverAuthority,
    pub(super) parent: Option<&'a DriverClockParent>,
    pub(super) publisher: Option<&'a RemoteRecoveryPublisher<'p>>,
    /// How long an answer may take.
    pub(super) patience: Duration,
}

impl ClockService<'_, '_> {
    /// Answer one command. `execution` is polled meanwhile: when it ends, it writes the final
    /// checkpoint and holds the publication that a command also needs. An answer that did not
    /// poll it would wait for it forever, and no cancellation would be seen.
    pub(super) async fn serve<'e>(
        &self,
        command: ClockCommand,
        execution: &mut ExecutionFuture<'e>,
        driver_ticks: &mut tokio::time::Interval,
        pool: &Arc<RemotePoolDriver>,
        cancellation: &mut tokio::sync::watch::Receiver<bool>,
        cancellation_requested: &mut bool,
    ) -> NativeExecutionResult<RunningWait<()>> {
        await_running_operation(
            self.answer(command),
            execution,
            driver_ticks,
            pool,
            cancellation,
            cancellation_requested,
            tokio::time::Instant::now() + self.patience,
        )
        .await
    }

    /// A wave that is gone needs no answer.
    async fn answer(&self, command: ClockCommand) {
        match command {
            ClockCommand::Begin(reply) if !reply.is_closed() => {
                let result = match self.parent {
                    Some(parent) => parent.begin(self.authority, self.control).await,
                    None => Err(protocol("wave clock has no node observer")),
                };
                let _ = reply.send(result);
            }
            ClockCommand::Checkpoint(reply) if !reply.is_closed() => {
                let result = match self.publisher {
                    Some(publisher) => publisher.publish_pool().await.map(|_| ()),
                    None => Err(protocol("wave clock requires a recovery publisher")),
                };
                let _ = reply.send(result);
            }
            ClockCommand::Close(tasks, reply) if !reply.is_closed() => {
                let result = match self.publisher {
                    Some(publisher) => publisher.publish_closed_wave(&tasks).await,
                    None => Err(protocol("closed wave requires a recovery publisher")),
                };
                let _ = reply.send(result);
            }
            ClockCommand::End { start, respond } if !respond.is_closed() => {
                let result = match self.parent {
                    Some(parent) => observe_end(self.control, self.authority, parent, &start).await,
                    None => Err(protocol("wave clock has no node observer")),
                };
                let _ = respond.send(result);
            }
            ClockCommand::Begin(_)
            | ClockCommand::Checkpoint(_)
            | ClockCommand::Close(..)
            | ClockCommand::End { .. } => {}
        }
    }
}

fn protocol(error: impl std::fmt::Display) -> NativeExecutionError {
    NativeExecutionError::Protocol(error.to_string())
}
