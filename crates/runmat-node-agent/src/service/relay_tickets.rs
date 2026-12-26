//! Answers the requests of workers for a new relay ticket.
//!
//! The question to the server runs in a task of its own, because the loop that
//! calls `answer` keeps the clocks of all runs. Whatever a worker's program
//! does to its folder is a fault of its allocation alone.

use std::collections::BTreeMap;
use std::future::Future;
use std::time::Duration;

use runmat_execution_transport_native::control::{
    NodeAllocation, RelayTicket, RelayTicketAnswer, RelayTicketFolder, WorkerBootstrapCredential,
};
use runmat_execution_transport_native::{TransportError, TransportResult};
use tokio::task::JoinSet;
use tokio::time::Instant;

use crate::{AgentError, AgentResult};

const SERVER_ANSWER: Duration = Duration::from_secs(20);
/// Between two questions for the same allocation.
const PAUSE: Duration = Duration::from_secs(1);

struct Scope {
    allocation: NodeAllocation,
    folder: RelayTicketFolder,
    answered: u64,
    asking: bool,
    next_question: Instant,
}

type Reply = (String, u64, TransportResult<WorkerBootstrapCredential>);

#[derive(Default)]
pub(super) struct RelayTickets {
    scopes: BTreeMap<String, Scope>,
    questions: JoinSet<Reply>,
}

impl RelayTickets {
    /// An allocation starts one worker process at most, so its id names the process.
    pub(super) fn watch(&mut self, allocation: &NodeAllocation, folder: RelayTicketFolder) {
        self.scopes.insert(
            allocation.id.clone(),
            Scope {
                allocation: allocation.clone(),
                folder,
                answered: 0,
                asking: false,
                next_question: Instant::now(),
            },
        );
    }

    /// Never waits. Returns the faults of single allocations.
    pub(super) fn answer<F>(
        &mut self,
        runs: impl Fn(&str) -> bool,
        ask: impl Fn(NodeAllocation) -> F,
        validate: impl Fn(&NodeAllocation, &WorkerBootstrapCredential) -> AgentResult<()>,
    ) -> Vec<(String, AgentError)>
    where
        F: Future<Output = TransportResult<WorkerBootstrapCredential>> + Send + 'static,
    {
        let mut faults = Vec::new();
        self.scopes.retain(|id, scope| {
            let running = runs(id);
            if !running {
                scope.folder.clear();
            }
            running
        });
        while let Some(joined) = self.questions.try_join_next() {
            let Ok((id, request, reply)) = joined else {
                continue;
            };
            // The process can have ended in the meantime.
            let Some(scope) = self.scopes.get_mut(&id) else {
                continue;
            };
            scope.asking = false;
            if let Err(error) = scope.deliver(request, reply, &validate) {
                faults.push((id, error));
            }
        }
        for (id, scope) in &mut self.scopes {
            if scope.asking || Instant::now() < scope.next_question {
                continue;
            }
            let request = match scope.folder.newest_request(scope.answered) {
                Ok((request, problem)) => {
                    faults.extend(problem.map(|error| (id.clone(), error.into())));
                    request
                }
                Err(error) => {
                    faults.push((id.clone(), error.into()));
                    continue;
                }
            };
            let Some(request) = request else { continue };
            scope.asking = true;
            scope.next_question = Instant::now() + PAUSE;
            let question = ask(scope.allocation.clone());
            let id = id.clone();
            self.questions.spawn(async move {
                let reply = tokio::time::timeout(SERVER_ANSWER, question)
                    .await
                    .unwrap_or_else(|_| {
                        Err(TransportError::Unreachable("no answer in time".into()))
                    });
                (id, request, reply)
            });
        }
        faults
    }
}

impl Scope {
    fn deliver(
        &mut self,
        request: u64,
        reply: TransportResult<WorkerBootstrapCredential>,
        validate: impl Fn(&NodeAllocation, &WorkerBootstrapCredential) -> AgentResult<()>,
    ) -> AgentResult<()> {
        let bootstrap = match reply {
            Ok(bootstrap) => bootstrap,
            // The request stays and is asked again until the worker gives up.
            Err(
                TransportError::NotReady
                | TransportError::StaleAuthority
                | TransportError::Unavailable(_)
                | TransportError::Unreachable(_),
            ) => return Ok(()),
            Err(error) => {
                self.answered = request;
                self.folder
                    .answer(request, RelayTicketAnswer::Refused("server_refused".into()))?;
                return Err(error.into());
            }
        };
        validate(&self.allocation, &bootstrap)?;
        if !self.folder.is_requested(request) {
            return Ok(());
        }
        self.answered = request;
        self.folder.answer(
            request,
            RelayTicketAnswer::Ticket(RelayTicket {
                relay_path: bootstrap.relay_path,
                relay_protocol: bootstrap.relay_protocol,
                relay_ticket: bootstrap.relay_ticket,
            }),
        )?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "relay_tickets/tests.rs"]
mod tests;
