use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use futures::channel::{mpsc as async_mpsc, oneshot};
use futures::{FutureExt, StreamExt};
use runmat_mex::{MexDiagnostic, MexModuleRetirement, MxBoundaryCodec, MxValueContext};
use runmat_process_host::ipc::{
    authenticate_host_blocking, read_payload_blocking, write_payload_blocking, FrameLimits,
    HostHandshake, SessionSecret,
};
use runmat_process_host::shared_memory::SharedSnapshotStore;

use super::{
    decode_value_transfer_rooted_value, decode_value_transfers_rooted, encode_value_transfer,
    DriverMessage, HostMessage, MexBinaryTier, MexCallbackCancellation, MexCallbackOperation,
    MexCallbackOutput, MexCallbackRequest, MexCallbackResult, MexInvocationOutput,
    MexInvocationRequest, MexInvocationResult, MexLifecycleOutcome, MexLifecycleResult,
    MexWireDiagnostic, MexWireError, MEX_HOST_MAX_MESSAGE_BYTES, MEX_HOST_PROTOCOL,
    MEX_HOST_SCHEMA_VERSION, MEX_HOST_SECRET_ENV, MEX_HOST_SNAPSHOT_ROOT_ENV,
};
use crate::execution::RootedValue;
use crate::foreign::mex::native_lane::{NativeMexLane, NativeModuleLoadError};
use crate::foreign::MexCallbackAncestry;

mod origin;
use origin::IsolatedOriginBoundaryAdapter;

pub async fn run_mex_extension_host() -> Result<(), String> {
    let encoded_secret = std::env::var(MEX_HOST_SECRET_ENV)
        .map_err(|_| "extension host bootstrap secret is unavailable".to_string())?;
    std::env::remove_var(MEX_HOST_SECRET_ENV);
    let secret = SessionSecret::from_hex(&encoded_secret).map_err(|error| error.to_string())?;
    drop(encoded_secret);
    let snapshot_root = std::env::var_os(MEX_HOST_SNAPSHOT_ROOT_ENV)
        .ok_or_else(|| "extension host snapshot root is unavailable".to_string())?;
    std::env::remove_var(MEX_HOST_SNAPSHOT_ROOT_ENV);
    let snapshots = Rc::new(
        SharedSnapshotStore::open_existing(PathBuf::from(snapshot_root))
            .map_err(|error| error.to_string())?,
    );

    let control = runmat_process_host::ipc::private_control::connect_host_blocking()
        .map_err(|error| error.to_string())?;
    let mut reader = control.reader;
    let mut writer = control.writer;
    let session = authenticate_host_blocking(
        &mut reader,
        &mut writer,
        HostHandshake::new(
            MEX_HOST_PROTOCOL,
            MEX_HOST_SCHEMA_VERSION,
            MEX_HOST_MAX_MESSAGE_BYTES,
        ),
        &secret,
    )
    .map_err(|error| error.to_string())?;
    let writer = Rc::new(RefCell::new(HostWriter {
        writer,
        limits: session.limits,
    }));
    // Ends this process when the program that started it is gone.
    let reader = super::super::super::isolation_input::EndsWithChannel(reader);
    let callback_waiters = Arc::new(Mutex::new(HashMap::new()));
    let (driver_tx, mut driver_rx) = async_mpsc::unbounded();
    spawn_driver_reader(
        reader,
        session.limits,
        driver_tx,
        Arc::clone(&callback_waiters),
    )?;
    let lane = Rc::new(NativeMexLane::spawn()?);
    {
        let mut values = HashMap::<PathBuf, Rc<MxValueContext>>::new();
        let mut background_services_available = true;
        loop {
            let message = if background_services_available {
                let driver = driver_rx.next().fuse();
                let background = lane.service_background_once().fuse();
                futures::pin_mut!(driver, background);
                futures::select! {
                    message = driver => message,
                    serviced = background => {
                        background_services_available = serviced;
                        continue;
                    }
                }
            } else {
                driver_rx.next().await
            };
            let Some(message) = message else {
                return Err("extension host driver transport closed".to_string());
            };
            match message {
                DriverMessage::Invoke(request) => {
                    let request_id = request.request_id;
                    let outcome = invoke(
                        &lane,
                        &mut values,
                        request,
                        Rc::clone(&writer),
                        Arc::clone(&callback_waiters),
                        Rc::clone(&snapshots),
                    )
                    .await;
                    writer.borrow_mut().write_host(&HostMessage::Invocation(
                        MexInvocationResult {
                            request_id,
                            outcome,
                        },
                    ))?;
                }
                DriverMessage::Clear {
                    request_id,
                    module_path,
                    callback_ancestry_depth,
                } => {
                    let outcome = clear(
                        &lane,
                        &mut values,
                        request_id,
                        &module_path,
                        callback_ancestry_depth,
                        Rc::clone(&writer),
                        Arc::clone(&callback_waiters),
                        Rc::clone(&snapshots),
                    )
                    .await;
                    writer.borrow_mut().write_host(&HostMessage::Lifecycle(
                        MexLifecycleResult {
                            request_id,
                            outcome,
                        },
                    ))?;
                }
                DriverMessage::Shutdown { request_id } => {
                    let retirement = shutdown(
                        &lane,
                        &mut values,
                        request_id,
                        Rc::clone(&writer),
                        Arc::clone(&callback_waiters),
                        Rc::clone(&snapshots),
                    )
                    .await;
                    writer.borrow_mut().write_host(&HostMessage::Lifecycle(
                        MexLifecycleResult {
                            request_id,
                            outcome: retirement.outcome,
                        },
                    ))?;
                    if retirement.complete {
                        super::super::super::isolation_input::work_reported();
                        return Ok(());
                    }
                }
                DriverMessage::CallbackResult(_) => {
                    return Err("callback result arrived outside an active callback".into());
                }
            }
        }
    }
}

async fn invoke<W: Write + 'static>(
    lane: &NativeMexLane,
    values: &mut HashMap<PathBuf, Rc<MxValueContext>>,
    request: MexInvocationRequest,
    writer: Rc<RefCell<HostWriter<W>>>,
    callback_waiters: CallbackWaiters,
    snapshots: Rc<SharedSnapshotStore>,
) -> Result<MexInvocationOutput, MexWireError> {
    request.validate().map_err(protocol_error)?;
    let ancestry =
        MexCallbackAncestry::from_wire(request.callback_ancestry_depth).ok_or_else(|| {
            wire_error(
                "RunMat:MEX:CallbackDepth",
                "callback ancestry exceeds the protocol limit",
                None,
            )
        })?;
    let path = canonical_module_path(&request.module_path)?;
    let compatible_isolated = request.tier == MexBinaryTier::RunMatCompatibleIsolated;
    let metadata = lane
        .load_with_policy(&path, compatible_isolated)
        .await
        .map_err(native_load_error)?;
    let mode = request.api.map_or(metadata.mode, |api| {
        if api.uses_interleaved_complex() {
            runmat_mex::MxApiMode::InterleavedComplex
        } else {
            runmat_mex::MxApiMode::SeparateComplex
        }
    });
    let value_context = values
        .entry(path.clone())
        .or_insert_with(|| Rc::new(MxValueContext::new()))
        .clone();
    let arguments = decode_value_transfers_rooted(&request.arguments, &snapshots)?;
    let inputs = arguments
        .values()
        .iter()
        .map(|value| value_context.encode(value, mode, metadata.interface))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| wire_error("RunMat:MEX:Conversion", error.to_string(), None))?;
    let host = Rc::new(IsolatedMexHostServices::new(
        request.request_id,
        ancestry,
        writer,
        callback_waiters,
        Rc::clone(&snapshots),
    ));
    let codec = Rc::new(MxBoundaryCodec::new(
        value_context.clone(),
        mode,
        metadata.interface,
    ));
    let services = Rc::new(IsolatedOriginBoundaryAdapter::new(host, codec));
    let invocation = lane
        .invoke(&path, inputs, request.requested_outputs as usize, services)
        .await
        .map_err(|error| wire_error("RunMat:MEX:Invocation", error.to_string(), None))?;
    let mut outputs = Vec::with_capacity(invocation.outputs.len());
    for output in &invocation.outputs {
        let value = value_context
            .decode(output)
            .map_err(|error| wire_error("RunMat:MEX:Conversion", error.to_string(), None))?;
        let value = RootedValue::new(value)
            .map_err(|error| wire_error("RunMat:MEX:ValueRoot", error.to_string(), None))?;
        outputs.push(encode_value_transfer(&value, &snapshots)?);
    }
    Ok(MexInvocationOutput {
        outputs,
        warnings: invocation
            .warnings
            .into_iter()
            .map(|warning| MexWireDiagnostic {
                identifier: warning.identifier,
                message: warning.message,
            })
            .collect(),
        console: invocation.console,
    })
}

async fn clear<W: Write + 'static>(
    lane: &NativeMexLane,
    values: &mut HashMap<PathBuf, Rc<MxValueContext>>,
    request_id: u64,
    path: &str,
    callback_ancestry_depth: u16,
    writer: Rc<RefCell<HostWriter<W>>>,
    callback_waiters: CallbackWaiters,
    snapshots: Rc<SharedSnapshotStore>,
) -> Result<MexLifecycleOutcome, MexWireError> {
    let ancestry = MexCallbackAncestry::from_wire(callback_ancestry_depth).ok_or_else(|| {
        wire_error(
            "RunMat:MEX:CallbackDepth",
            "callback ancestry exceeds the protocol limit",
            None,
        )
    })?;
    let path = canonical_module_path(path)?;
    let Some(value_context) = values.get(&path).cloned() else {
        return Ok(MexLifecycleOutcome::Cleared);
    };
    let metadata = lane
        .load_with_policy(&path, false)
        .await
        .map_err(native_load_error)?;
    let host = Rc::new(IsolatedMexHostServices::new(
        request_id,
        ancestry,
        writer,
        callback_waiters,
        snapshots,
    ));
    let codec = Rc::new(MxBoundaryCodec::new(
        value_context,
        metadata.mode,
        metadata.interface,
    ));
    let services = Rc::new(IsolatedOriginBoundaryAdapter::new(host, codec));
    match lane.clear(&path, services).await {
        Ok(true) => {
            values.remove(&path);
            Ok(MexLifecycleOutcome::Cleared)
        }
        Ok(false) => Ok(MexLifecycleOutcome::Retained),
        Err(error) => Err(wire_error("RunMat:MEX:Clear", error.to_string(), None)),
    }
}

struct ShutdownRetirement {
    outcome: Result<MexLifecycleOutcome, MexWireError>,
    complete: bool,
}

async fn shutdown<W: Write + 'static>(
    lane: &NativeMexLane,
    values: &mut HashMap<PathBuf, Rc<MxValueContext>>,
    request_id: u64,
    writer: Rc<RefCell<HostWriter<W>>>,
    callback_waiters: CallbackWaiters,
    snapshots: Rc<SharedSnapshotStore>,
) -> ShutdownRetirement {
    let loaded = values.keys().map(ToOwned::to_owned).collect::<Vec<_>>();
    let mut first_error = None;
    let mut retained = false;
    for path in loaded {
        let Some(value_context) = values.get(&path).cloned() else {
            continue;
        };
        let metadata = match lane.load_with_policy(&path, false).await {
            Ok(metadata) => metadata,
            Err(error) => {
                retained = true;
                first_error.get_or_insert_with(|| native_load_error(error));
                continue;
            }
        };
        let host = Rc::new(IsolatedMexHostServices::new(
            request_id,
            MexCallbackAncestry::ROOT,
            Rc::clone(&writer),
            Arc::clone(&callback_waiters),
            Rc::clone(&snapshots),
        ));
        let codec = Rc::new(MxBoundaryCodec::new(
            value_context,
            metadata.mode,
            metadata.interface,
        ));
        let services = Rc::new(IsolatedOriginBoundaryAdapter::new(host, codec));
        match lane.shutdown_module(&path, services).await {
            Ok(MexModuleRetirement::Retired(result)) => {
                values.remove(&path);
                if let Err(error) = result {
                    first_error.get_or_insert_with(|| {
                        wire_error("RunMat:MEX:Shutdown", error.to_string(), None)
                    });
                }
            }
            Ok(MexModuleRetirement::Retained(error)) | Err(error) => {
                retained = true;
                first_error.get_or_insert_with(|| {
                    wire_error("RunMat:MEX:Shutdown", error.to_string(), None)
                });
            }
        }
    }
    ShutdownRetirement {
        outcome: if retained {
            Ok(MexLifecycleOutcome::Retained)
        } else {
            Ok(MexLifecycleOutcome::Retired {
                diagnostic: first_error,
            })
        },
        complete: !retained,
    }
}

fn canonical_module_path(path: &str) -> Result<PathBuf, MexWireError> {
    let path = PathBuf::from(path);
    if !path.is_absolute() {
        return Err(wire_error(
            "RunMat:MEX:InvalidModulePath",
            "isolated MEX paths must be absolute",
            None,
        ));
    }
    std::fs::canonicalize(&path).map_err(|error| {
        wire_error(
            "RunMat:MEX:ModuleUnavailable",
            format!("could not resolve '{}': {error}", path.display()),
            Some(path.display().to_string()),
        )
    })
}

fn native_load_error(error: NativeModuleLoadError) -> MexWireError {
    let dependency = match &error {
        NativeModuleLoadError::Failed { dependency, .. } => dependency.clone(),
        NativeModuleLoadError::IsolatedHostRequired => None,
    };
    wire_error("RunMat:MEX:Load", error.to_string(), dependency)
}

fn protocol_error(error: impl std::fmt::Display) -> MexWireError {
    wire_error("RunMat:MEX:HostProtocol", error.to_string(), None)
}

fn wire_error(
    identifier: &str,
    message: impl Into<String>,
    dependency: Option<String>,
) -> MexWireError {
    MexWireError {
        identifier: identifier.into(),
        message: message.into(),
        dependency,
    }
}

type CallbackKey = (u64, u64);
type CallbackResponse = Result<MexCallbackResult, String>;
enum CallbackWaiter {
    Pending(oneshot::Sender<CallbackResponse>),
    Abandoned,
}
type CallbackWaiters = Arc<Mutex<HashMap<CallbackKey, CallbackWaiter>>>;

struct CallbackWaiterLease {
    waiters: CallbackWaiters,
    key: CallbackKey,
}

impl Drop for CallbackWaiterLease {
    fn drop(&mut self) {
        let retired = self
            .waiters
            .lock()
            .expect("callback waiter registry is not poisoned")
            .get_mut(&self.key)
            .map(|entry| std::mem::replace(entry, CallbackWaiter::Abandoned));
        drop(retired);
    }
}

struct HostWriter<W> {
    writer: W,
    limits: FrameLimits,
}

impl<W: Write> HostWriter<W> {
    fn write_host(&mut self, message: &HostMessage) -> Result<(), String> {
        message
            .validate()
            .map_err(|error| format!("invalid host record: {error}"))?;
        let payload = serde_json::to_vec(message)
            .map_err(|error| format!("could not encode host record: {error}"))?;
        write_payload_blocking(&mut self.writer, &payload, self.limits)
            .map_err(|error| error.to_string())
    }
}

fn spawn_driver_reader<R: Read + Send + 'static>(
    mut reader: R,
    limits: FrameLimits,
    commands: async_mpsc::UnboundedSender<DriverMessage>,
    callback_waiters: CallbackWaiters,
) -> Result<(), String> {
    std::thread::Builder::new()
        .name("runmat-extension-host-reader".into())
        .spawn(move || loop {
            let result = read_driver(&mut reader, limits);
            match result {
                Ok(DriverMessage::CallbackResult(response)) => {
                    let waiter = callback_waiters
                        .lock()
                        .expect("callback waiter registry is not poisoned")
                        .remove(&(response.request_id, response.callback_id));
                    match waiter {
                        Some(CallbackWaiter::Pending(waiter)) => {
                            let _ = waiter.send(Ok(response));
                        }
                        Some(CallbackWaiter::Abandoned) => {}
                        None => {
                            fail_callback_waiters(
                                &callback_waiters,
                                "driver returned an unknown callback identity".into(),
                            );
                            break;
                        }
                    }
                }
                Ok(message) => {
                    if commands.unbounded_send(message).is_err() {
                        break;
                    }
                }
                Err(error) => {
                    fail_callback_waiters(&callback_waiters, error);
                    break;
                }
            }
        })
        .map(|_| ())
        .map_err(|error| format!("could not start the extension-host reader: {error}"))
}

fn fail_callback_waiters(callback_waiters: &CallbackWaiters, error: String) {
    let waiters = std::mem::take(
        &mut *callback_waiters
            .lock()
            .expect("callback waiter registry is not poisoned"),
    );
    for (_, waiter) in waiters {
        if let CallbackWaiter::Pending(waiter) = waiter {
            let _ = waiter.send(Err(error.clone()));
        }
    }
}

fn read_driver(reader: &mut impl Read, limits: FrameLimits) -> Result<DriverMessage, String> {
    let payload = read_payload_blocking(reader, limits).map_err(|error| error.to_string())?;
    let message: DriverMessage = serde_json::from_slice(&payload)
        .map_err(|error| format!("invalid driver record: {error}"))?;
    message
        .validate()
        .map_err(|error| format!("invalid driver record: {error}"))?;
    Ok(message)
}

struct IsolatedMexHostServices<W: Write> {
    request_id: u64,
    next_callback_id: Cell<u64>,
    depth: Cell<MexCallbackAncestry>,
    writer: Rc<RefCell<HostWriter<W>>>,
    callback_waiters: CallbackWaiters,
    snapshots: Rc<SharedSnapshotStore>,
}

impl<W: Write> IsolatedMexHostServices<W> {
    fn new(
        request_id: u64,
        ancestry: MexCallbackAncestry,
        writer: Rc<RefCell<HostWriter<W>>>,
        callback_waiters: CallbackWaiters,
        snapshots: Rc<SharedSnapshotStore>,
    ) -> Self {
        Self {
            request_id,
            next_callback_id: Cell::new(1),
            depth: Cell::new(ancestry),
            writer,
            callback_waiters,
            snapshots,
        }
    }
}

impl<W: Write> Drop for IsolatedMexHostServices<W> {
    fn drop(&mut self) {
        let _ = self
            .writer
            .borrow_mut()
            .write_host(&HostMessage::OriginReleased {
                request_id: self.request_id,
            });
    }
}

impl<W: Write> IsolatedMexHostServices<W> {
    async fn callback(
        &self,
        operation: MexCallbackOperation,
        cancellation: &runmat_execution::cancellation::CancellationToken,
    ) -> Result<MexCallbackOutput, MexDiagnostic> {
        let parent = self.depth.get();
        let depth = parent.child().ok_or_else(|| {
            diagnostic("RunMat:MEX:CallbackDepth", "callback depth limit exceeded")
        })?;
        self.depth.set(depth);
        let callback_id = self.next_callback_id.get();
        let Some(next_callback_id) = callback_id.checked_add(1) else {
            self.depth.set(parent);
            return Err(diagnostic(
                "RunMat:MEX:CallbackProtocol",
                "isolated MEX callback identity space is exhausted",
            ));
        };
        self.next_callback_id.set(next_callback_id);
        struct CallbackDepth<'a>(&'a Cell<MexCallbackAncestry>, MexCallbackAncestry);
        impl Drop for CallbackDepth<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let _depth = CallbackDepth(&self.depth, parent);
        let result =
            async {
                let (response_tx, response_rx) = oneshot::channel();
                self.callback_waiters
                    .lock()
                    .expect("callback waiter registry is not poisoned")
                    .insert(
                        (self.request_id, callback_id),
                        CallbackWaiter::Pending(response_tx),
                    );
                let _waiter = CallbackWaiterLease {
                    waiters: Arc::clone(&self.callback_waiters),
                    key: (self.request_id, callback_id),
                };
                if let Err(error) = self.writer.borrow_mut().write_host(&HostMessage::Callback(
                    MexCallbackRequest {
                        request_id: self.request_id,
                        callback_id,
                        depth: depth.wire(),
                        operation,
                    },
                )) {
                    return Err(diagnostic("RunMat:MEX:CallbackTransport", error));
                }
                // This counter describes synchronous callback admission, not
                // the number of independently suspended async siblings.
                drop(_depth);
                let response = {
                    let reply = response_rx.fuse();
                    let cancelled = cancellation.cancelled().fuse();
                    futures::pin_mut!(reply, cancelled);
                    futures::select! {
                        result = reply => result,
                        _ = cancelled => {
                            self.writer.borrow_mut().write_host(&HostMessage::CallbackCancelled(
                                MexCallbackCancellation { request_id: self.request_id, callback_id }
                            )).map_err(|error| diagnostic("RunMat:MEX:CallbackTransport", error))?;
                            reply.await
                        }
                    }
                }
                .map_err(|_| {
                    diagnostic(
                        "RunMat:MEX:CallbackTransport",
                        "driver response channel closed",
                    )
                })?
                .map_err(|error| diagnostic("RunMat:MEX:CallbackTransport", error))?;
                if response.request_id != self.request_id || response.callback_id != callback_id {
                    return Err(diagnostic(
                        "RunMat:MEX:CallbackProtocol",
                        "callback result identity does not match the active callback",
                    ));
                }
                response.outcome.map_err(|error| MexDiagnostic {
                    identifier: Some(error.identifier),
                    message: error.message,
                })
            }
            .await;
        result
    }
}

fn diagnostic(identifier: &str, message: impl Into<String>) -> MexDiagnostic {
    MexDiagnostic {
        identifier: Some(identifier.into()),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
