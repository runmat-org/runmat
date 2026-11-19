# Retain allocation authority across nested output construction

An operation that composes character, structure and rooted outputs can capture
one crate-private CapturedHostAllocation and pass it explicitly to each nested
constructor. Capture retains the local context identity, original cancellation
token and optional HostAllocationCheckpoint. It grants no bytes and installs no
ambient scope or replacement RuntimeContext.

Finite admission calls HostAllocationReceipt::admit_captured with the original
checkpoint. Current host-policy reads can refuse that authority; they cannot
select another ledger for issuance. Exact control/trace storage derives its
issuer from the same checkpoint. The unbounded variant remains explicit and
cannot adopt a later finite policy. Original cancellation and current token
generation are checked around host callbacks in both policies.

Explicit entry points cover character payload/shape, borrowed/generated
structures, and final RootedValue tracing/registration. Existing public wrapper
signatures remain unchanged and capture at their own entry. A larger composite
must pass its binding to the captured entry points throughout; independently
calling ordinary wrappers does not establish one composite owner. Historical
input payloads can retain their own physical claims. Every new backing created
by these nested constructors uses the composite's captured authority.

Root construction preserves the existing protected source, admitted trace
scratch and prepared managed root-plan behavior. It does not retry stale plans,
serialize tests or change the unbounded root publication algorithm. Partial
construction retires through the existing value, claim and root owners.

The owning captured_output_builders_keep_selected_owner_across_a_b_a fixture
uses two live selected ledgers. B's ordinary constructor succeeds, A-bound
nested constructors refuse while B is selected, and they succeed under restored
A without charging B. The fixture also checks actual GC handle retention and
claim retirement through the canonical isolated GC test owner. Cancellation
and composite profiler wiring have their separate owning fixtures.

```sh
cargo test -p runmat-runtime --lib captured_output_builders_keep_selected_owner_across_a_b_a
cargo test -p runmat-runtime --lib trace_scratch_growth_claims_exact_live_bytes_and_revokes_new_growth
```

This source lane runs no builds or tests. Integration must qualify ordinary and
captured constructor routes before adopting a composite consumer.
