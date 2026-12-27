---
description: "Which analysis types of each physics family have a reference check, how many reference checks and automated tests each family has, and when they last ran."
keywords: [validation status, reference checks, automated tests, verification, FEA accuracy]
doc_type: release-status
generated: node scripts/docs/generate-pages.mjs
---
# Status

<!-- Generated from docs/simulation/ledger.json by scripts/docs/generate-pages.mjs; do not edit by hand. -->

Validation for release 0.7.9, by physics family. Each family page lists its reference checks with the problem, reference, tolerance and result.

Reference checks are published benchmark problems compared against a known answer within a stated tolerance. Automated tests are the unit, regression and qualification tests in the source code for that family. Another <!-- tests -->3,011<!-- /tests --> tests cover meshing, the sparse solvers and study planning, which every family uses. Last run is the latest evidence-report run or receipt date among the family's reference checks.

| Family | Analysis types with a reference check | Reference checks | Automated tests | Last run |
| --- | --- | ---: | ---: | --- |
| [Structural mechanics](./structural.md) | Static, Modal, Harmonic, Transient, Buckling, Response spectrum, Nonlinear (plasticity), Impact | 19 | 805 | 2026-12-23 |
| [Heat transfer](./thermal.md) | Steady, Transient | 7 | 381 | 2026-11-08 |
| [Electromagnetics](./electromagnetic.md) | Electrostatics and steady current, Magnetostatics, Harmonic, Transmission-line parameters | 12 | 199 | 2026-11-19 |
| [Acoustics](./acoustic.md) | Modal, Harmonic | 13 | 126 | 2026-11-19 |
| [Fluid flow](./fluid.md) | Steady, Transient | 8 | 222 | 2026-12-20 |
| [Thermomechanical](./thermomechanical.md) | Static | 2 | 22 | 2026-11-08 |
| [Electrothermal](./electrothermal.md) | Steady | 2 | 14 | 2026-11-08 |
| [Conjugate heat transfer](./conjugate-heat-transfer.md) | None yet; planned: Heated pipe wall in fully developed laminar flow against the Nusselt numbers 3.66 (constant wall temperature) and 4.364 (constant heat flux) | 0 | 29 | none |
| [Fluid–structure interaction](./fluid-structure-interaction.md) | None yet; planned: Turek–Hron FSI1, FSI2 and FSI3 flap tip displacement and forces | 0 | 7 | none |

Which procedures each family runs in this release is in the [procedure reference](../language/reference/procedures.md#families-and-procedures).

## Read next

- [Structural mechanics validation](./structural.md)
- [Validation methodology](./methodology.md)
