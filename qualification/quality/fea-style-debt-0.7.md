# Reviewed FEA architecture and style debt

CI compares current FEA findings with two reviewed inventories under
[RM-1287](https://linear.app/dystr/issue/RM-1287). Compiler errors, numerical
failures and findings outside the recorded scope fail their respective gates.
Every other first-party crate retains strict all-target Clippy.

## Architecture inventory

`fea-architecture-debt-0.7.json` records 105 findings covering module
concentration, module size and existing suppression sites in the listed FEA
domains. The checker requires the exact diagnostic multiset, an ancestor review
commit, its Git input identity and the pinned compiler. The language-surface
ledger runs independently and covers 139 current members.

The 0.7.8 update adds ten findings from the 0.7.8 stalled-solve, load-balance,
pressure and thermal-domain work: two new `allow` suppressions (three
diagnostics), two language modules over the 600-line limits (four diagnostics)
and three runtime modules above their recorded ceilings. It also records new line
counts for eight existing findings: seven rose and
`results/observation/distributed_numeric.rs` fell. The register's
`conservation_updates` entry lists each added and replaced diagnostic.

## Clippy inventory

`fea-lint-debt-0.7.json` records 178 diagnostic source sites, grouped into 165
identities, with 263 emissions across the library and library-test targets.
An identity includes the lint, diagnostic message and all primary source-text
anchors. CI compares both identities and emission counts; line-number shifts
alone preserve an identity. A changed finding requires review.

The consolidated Rust 1.90.0 census at
`3d1c1b3b5ec5c57ccda7ecde19747004f8b93b56` removed four previously recorded
partial-order findings in `algebra/elastic_rigidity.rs`. Every retained identity
and emission count matches the prior inventory. No new exception was added.
The retained JSONL SHA-256 is
`152dc4f633b477b298d30de7361b9961fd68fd1dc1bf3b00ff682f97019c82d3`.

On the 0.7.2 candidate, `solve_policy` in
`planning/resource/preflight/solve_workspace.rs` gained a ninth parameter
(`preparation_bytes`, 69f99121ff). Its existing `too_many_arguments` finding
now reads 9/7 in place of 8/7. The ledger records that one identity with its
unchanged count of two emissions. Sites, identities and emissions stayed at
179, 166 and 265.

On the 0.7.9 candidate, e70bc78723 removed the `redundant_closure` finding in
`pipeline/thermal/physical.rs`. The ledger drops that identity and its two
emissions, which leaves 178 sites, 165 identities and 263 emissions. No
identity was added.

CI retains the separate FEA lint log and checks it against the ledger. The
expected Clippy failure under `-D warnings` is accepted only when that exact
comparison passes. Numerical test selection and assertions remain unchanged.

## Closure

RM-1287 owns repairs to these findings and removal of the exceptions. Each
repair needs semantic review and applicable numerical evidence. Partial-order
edits must preserve NaN behavior. RM-1297 separately covers extended
transient-rod qualification.
