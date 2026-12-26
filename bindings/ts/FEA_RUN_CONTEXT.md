# Browser FEA admission

Local FEA meshing and solving in the browser run offline. They need no sign-in,
no RunMat Server connection and no allowance. Ordinary local scripts, source
checks and planning make no admission request at all.

Deploy the SDK, core WASM and OCCT sidecar from the same package. Install the
admission hook before running FEA. The hook supervises the run's owned
numerical and OCCT workers on the page/UI thread.

## Install the hook

Create the hook on the page/UI thread with the local admission host, so that
its timers remain runnable while numerical workers are busy:

```ts
const hook = createFeaRunAdmissionHook(
  createLocalFeaRunAdmission({ stopOwnedWork }),
  () => session.cancelExecution(),
  (runId, lease) => session.renewFeaRunLease(runId, lease),
);
session.setFeaRunAdmission(hook);
```

`createLocalFeaRunAdmission` grants every run an unlimited local lease and
makes no network request. Its `stopOwnedWork(request, reason, delegationId)`
callback must await termination or normal retirement of the request's
numerical workers and return their retirement receipt.

A custom host implements `FeaRunAdmission`:

| Method | Responsibility |
| --- | --- |
| `start(request)` | Return the run's lease before any meshing or solving. |
| `heartbeat(leaseId, usage)` | Receive cumulative measured operations; return the renewed lease. |
| `requestGrant(leaseId, requiredOps, usage)` | Return a lease whose grant covers `requiredOps`. |
| `settle(leaseId, outcome, usage)` | Close the lease after owned work has retired. |
| `stopOwnedWork(request, reason, delegationId)` | Await termination or normal retirement of this request's numerical workers. |

If the runtime session lives in a coordinator worker, proxy these calls through
the application's existing RPC. Keep the hook and its lease cache on the UI
thread. Passing `null` to `setFeaRunAdmission` denies new FEA roots.

The supervisor enforces the current lease's grant and expiry independently of
heartbeat completion. The local lease never expires during a run and its grant
covers the whole operation range, so the supervisor never stops a local run for
want of a grant. The measured operation counts stay available to the page, for
example to show the work a run did.

## Owned numerical workers

The parent registers the exact serialized payload with
`hook.delegate(request, payloadSha256)`. Its `LocalFeaWorkerContext` carries
the original request, payload identity, lease, root start time and delegation
generation. The host binds that context to its active owned worker.

```ts
const workerAdmission = {
  validateWorker: (context, phase) => uiRpc.validateWorker(context, phase),
};
await executePreparedFeaStudy(
  request, memoryBytes, wasmModule, context, workerAdmission,
);
```

`request` and the returned result are JSON in UTF-8 bytes (`Uint8Array`). Pass
them between workers as bytes: a large study is longer than a browser string.

The worker validates `start` before computation and `finish` before returning
result bytes. Both calls consult the parent's authentic lease state. Workers
make no second lease request. Missing adapters, payload mismatches, replayed
delegations and concurrent claims are rejected.

The parent retains the serial allocation until the worker has returned its
bytes and physically retired. For normal completion,
`stopOwnedWork(request, { reason: "completed" })` preserves the returned payload
and successful root. Cancellation, expiry or failed renewal stops owned
work before settlement. The parent checks its current
admission again before publishing results.

A numerical worker that is terminated during a solve cannot send its final
usage report. After `stopOwnedWork` returns its retirement receipt, the hook
releases the root without calling `settle`, because the final usage is unknown,
and the next run can start. A host that meters runs keeps its hold until the
lease expires. The rejected settlement carries `workersRetired: true`.

Use the same supervised boundary for the OCCT worker. Geometry profile queries
do not mesh and need no FEA lease. Mesh generation uses the canonical imported
source and meshing settings; its result returns to the parent for validation
and publication.
