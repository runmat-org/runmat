---
description: Reference for .fea field operations, spatial reductions, sampling, sweep operations and acceptance assessments, including imported assessments and saved-result reassessment.
keywords: [field operations, spatial reduction, output query, acceptance assessment, sampling, sweep operations, magnitude, recover]
doc_type: language-reference
---
# Operations and output queries

FEA expressions resolve through the runtime's canonical operation catalog. One public operation name
may have numeric `.m` overloads and FEA field overloads, but both use one identity, documentation
entry, completion item, and lowering registry.

## Field operations

`magnitude` converts a typed vector field to a scalar field on the same domain. Complex fields
require an explicit representation such as magnitude, phase, real component, or imaginary
component before an operation that assumes real ordering or sign.

`component` selects a typed component. `recover` performs an explicit supported element-to-node
recovery and records the recovery method. Neither operation changes the underlying physical
quantity.

## Spatial reductions

`min` and `max` over a region return attributed extrema. `sum`, `mean`, integral, resultant, norm,
and moment operations enforce field location, physical quantity, geometric measure, weighting, and
reference-position rules. A boundary integral and a nodal sum are different overloads with
different evidence.

Named argument `over` selects the typed reduction domain. Moment operations require an explicit
reference point. Vector and tensor extrema are rejected until reduced to an ordered scalar
representation.

### Mean, rms, integral and norm

For a limit, use `max` for the largest value, `mean` for the average, or `rms` for a typical size
that ignores the sign. `integral` and `norm` grow with the size of the region.

For a field $f$ over a body of volume $V$:

| Operation | Value | Unit for a displacement in m |
| --- | --- | --- |
| `mean(f, over = body)` | $\frac{1}{V}\int f\,dV$ | m |
| `rms(f, over = body)` | $\sqrt{\frac{1}{V}\int f^2\,dV}$ | m |
| `integral(f, over = body)` | $\int f\,dV$ | m⁴ |
| `norm(f, over = body)` | $\sqrt{\int \lvert f\rvert^2\,dV}$ | m^2.5 |

Over a face, the area takes the place of the volume, so the integral is in m³ and the norm in m².
`mean`, `rms` and `integral` of a vector work on each component. `norm` adds the squares of the
components and returns one number.

In a body of 0.01 m³ with a stress of 100 MPa everywhere, `mean` and `rms` give 100 MPa, and
`norm` gives $100\,\mathrm{MPa}\cdot\sqrt{0.01\,\mathrm{m^3}} = 10\,\mathrm{MPa\cdot m^{1.5}}$.

A limit in an assessment must have the unit of its output. The norm over a body has a unit such as
m^2.5, which a study can't express, so a limit on it is refused. A limit on `norm` over a face is
written in the unit of the face's norm, such as `m^2` for a displacement. The value of a norm over
a body is shown without a unit.

`mean`, `rms`, `integral`, `norm`, `resultant` and `moment` of a field don't accept an edge region.

Two port operations read a pair of face regions on one step. `pressure_drop(step, from =
inlet, to = outlet)` returns the area-weighted mean fluid pressure on `from` minus the mean on
`to`, in Pa; it requires a fluid step. `transmission_loss(step, incident = inlet, transmitted =
outlet)` returns $10\log_{10}(W_\mathrm{inc}/W_\mathrm{tr})$ in dB at each frequency of an
acoustic harmonic step, where $W_\mathrm{inc}$ is the incident power at the `incident` port and
$W_\mathrm{tr}$ the power leaving through the `transmitted` port. The `incident` region must carry
an incident wave and the `transmitted` region a radiation (anechoic) boundary; a run with no
positive power at either port fails with that reason. Both operations refuse a region that is not
a face region.

```fea source=fluid-plane-poiseuille.fea
    output pressure_drop = pressure_drop(analysis.flow, from = geometry.channel.region.inlet, to = geometry.channel.region.outlet)
```

Where flow enters at the same speed right up to a wall, the highest pressure in that corner rises
with every finer mesh. Use `pressure_drop` for the pressure loss instead of the highest pressure.

In this example the channel is 3 m long and its walls are 0.1 m apart (L/h = 30). The
fully developed drop is $12\mu U L/h^2 = 36$ Pa. The run reads within 5% of that value. The
uniform inlet adds an entrance loss of about 0.9 h of equivalent channel length, which is about
3% of the developed drop.

## Sampling and series

An output of a transient step that names no sample reads the state at the end time. This applies to
a field and to a spatial reduction of it, such as
`max(magnitude(analysis.response.field.node.displacement), over = geometry.bracket.region.body)`.
For the largest value during the run, sample the reduction over time and reduce the samples, as in
the [assessment example](#acceptance-assessments).

`sample` selects explicit positions on a field's independent domain. Interpolation requires one
point or a nonempty typed path. History and series reductions preserve sample coordinates,
weighting, event attribution, and source identity. Output policy blocks bound retained samples and
storage.

## Sweep operations

`collect(case.output.<name>)` retains compact case values. `retain_each` keeps each referenced
output object. Case `min` and `max` retain the governing case coordinates. Sweep operations accept
only outputs declared by the source study.

## Acceptance assessments

An `assessment` inside a study compares a declared real scalar output with a
dimensionally compatible bound. Use `maximum`, `minimum`, or both for an inclusive
range. The evidence policy is required.

```fea
output spatial_peak = max(
    magnitude(analysis.response.field.node.displacement),
    over = geometry.bracket.region.body,
)
output peak_history = sample(
    output.spatial_peak,
    over = time,
    at = [0 s, 0.05 s, 0.1 s],
)
output peak = max(output.peak_history, over = time)
assessment deflection {
    value = output.peak
    maximum = 1 mm
    evidence = authored_samples
}
```

This example checks the three declared times. Choose sampling coordinates that
cover the engineering requirement; three samples alone do not establish the peak
throughout a transient. Spatial reduction occurs before sampling, and the time
reduction preserves the governing sample and entity.

`authored_samples` compares the declared output when its numerical result is
acceptable. `certified_bound` additionally requires a certified absolute error
bound. Unavailable evidence or uncertainty crossing the limit produces an
indeterminate result. Acceptance status is separate from solver convergence.

Study setup should preserve a user's criterion while checking output coverage and
available execution evidence. A final-time output cannot answer a peak-over-time
requirement. Do not replace such a requirement with a final-time comparison or
claim continuous coverage from a sampled maximum.

### Assess a per-mode output

An assessment can also read a per-mode output: a real scalar field at the `mode`
location, such as the natural frequencies of a `modal` or `prestressed_modal` step.
Every mode must satisfy the bounds. Any mode outside them fails the assessment, and
the published evidence is the value of the governing mode with its mode number: the
mode furthest outside a bound when the assessment fails, or the mode closest to a
bound when it passes.

```fea fragment
output frequencies = analysis.modes.field.mode.modal_frequency
assessment flap_clearance {
    value = output.frequencies
    minimum = 442 Hz
    evidence = authored_samples
}
```

A modal step lists its modes in ascending frequency, so `minimum = 442 Hz` passes
when the first natural frequency is at least 442 Hz. The check covers only the modes
the step extracts: a `maximum` bound says nothing about modes above the last one
requested. A function assessment requires a scalar output, and the checker refuses
one whose value is a per-mode output.

### Imported assessment functions

Use an imported function when a comparison needs custom logic. The function receives
the scalar output first, followed by the declared parameters. Values are passed in
canonical SI units: `1 mm` is passed as `0.001`, for example. A function assessment
cannot also declare `minimum` or `maximum`.

```fea
import { within_limit } from "./within_limit.m"

// Inside a study, after declaring output.peak:
assessment deflection {
    value = output.peak
    function = within_limit
    parameters = [1 mm]
    evidence = authored_samples
}
```

```matlab
function result = within_limit(value, limit)
arguments
    value (1,1) double
    limit (1,1) double
end
result = struct('evaluated', true, 'accepted', value <= limit);
end
```

The checked function must have a complete signature with real scalar inputs and a
scalar record containing exactly two logical fields, `evaluated` and `accepted`.
It cannot capture workspace values or require ambient capabilities such as file
access or randomness. The executable must match the frozen imported source.

`evaluated = false` produces an indeterminate verdict. A thrown exception or an
invalid return also produces an indeterminate verdict, with an execution diagnostic.
A function that has not run is unavailable, not failed. The logical return does not
certify an error bound or establish coverage between authored samples. Checking the
source establishes its language contract; execution still requires a host that
admits the portable function and its bounded task resources.

### Reassessing saved results

To compare existing results against revised criteria, save the revised assessment
declarations and reassess the original result publication. This produces a separate
immutable assessment report. It does not solve again, replace the original report,
or apply revised geometry, materials or loads to the old numerical result.

```sh
runmat reassess bracket.fea --study bracket \
    --original-definition sha256:<original-definition-digest> \
    --result-manifest <saved-study-result-manifest> --json
```

Use the original definition digest and content-addressed manifest recorded by the
solve. Changed bounds or compatible custom assessment functions can reuse that
publication. Each referenced output must retain its original quantity, region,
sampling and producer. Changing an output while keeping its name requires new
numerical evidence. Imported functions still require checked frozen sources and
bounded executable admission. Missing evidence remains indeterminate.

## Diagnostics

Operation errors report the resolved argument types, physical dimensions, locations, available
overloads, and invalid named argument. There is no fallback to a string-dispatched solver helper.
An operation is not part of the language unless its catalog descriptor, type checker, lowering,
editor metadata, and documentation are all present.

## Examples

Field operations compose inside an output expression while preserving quantity and location:

```fea
output displacement = analysis.solve.field.node.displacement
output displacement_magnitude = magnitude(output.displacement)
output peak_displacement = max(
    output.displacement_magnitude,
    over = geometry.bracket.region.body,
)
```

Use a block when an output also needs retention policy:

```fea
output tip_history {
    value = sample(
        source = output.tip_displacement,
        over = time,
        at = [0 s, 0.5 s, 1 s],
    )
    precision = real64
    compression = lossless
    retention = explicit_samples
    maximum_samples = 2000
    partial_access = manifest_and_chunks
    purpose = publication
}
```

Sweep expressions consume outputs declared by the source study:

```fea
sweep thickness_study over study.static_check {
    axis wall_thickness {
        thin = 2 mm
        nominal = 3 mm
        thick = 4 mm
    }
    output peak_by_case = collect case.output.peak_stress.value
    output governing_case = max(case.output.peak_stress.value, over = cases)
    output stress_fields = retain_each case.output.stress
}
```

## Read next

- [Operation reference](../../operation-reference.md)
- [Geometry features and AP242](./geometry-features-and-ap242.md)
