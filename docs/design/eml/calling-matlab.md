---
description: A value in an Engineering Model Language (EML) file can call a MATLAB function in the same folder. Resolution, arguments and units across the boundary, determinism, volatile values and caching, with a disc cam whose profile comes from its motion law, and the signals, spectra and geometry a .fea study generates from a .m function.
keywords: [MATLAB, .m functions, generated signals, generated spectra, generated geometry, complex frequency input, design values, parametric CAD, cam profile, motion law, code-driven design, volatile, cache, determinism]
---
# Calling MATLAB from EML

A value in an Engineering Model Language (EML) file can be the result of a MATLAB function. The function lives in a `.m` file in the same folder as the EML file, and the EML file calls it by name with named arguments. When an input changes, the function runs again and what depends on it regenerates. The function is ordinary MATLAB code: it can call other functions in its folder, use `private/` helpers, and be tested on its own. To call Python, C, C++, Java or Fortran, wrap the library in a `.m` function; [Using interop from EML](/docs/interop/from-eml) shows how.

## A cam from its motion law

This disc cam's profile comes from a dwell-rise-dwell-return motion law. `camBaseRadius.m` sizes the base circle so the pressure angle stays under its limit, and `camRadius.m` gives the pitch radius at each 30° station. The part sketches a closed spline through the stations.

```matlab file=camBaseRadius.m
function rb = camBaseRadius(lift, rise, max_pressure)
% Smallest base-circle radius that keeps a cycloidal rise under the pressure-angle limit.
% A cycloidal rise of `lift` over `rise` radians peaks at ds/dtheta = 2*lift/rise, at
% mid-rise (s = lift/2). Inputs and result are SI (m, rad).
rb = (2 * lift / rise) / tan(max_pressure) - lift / 2;
end
```

```matlab file=camRadius.m
function r = camRadius(theta, base, lift, rise, dwell)
% Pitch radius of a dwell-rise-dwell-return disc cam at cam angle theta (SI: m, rad).
% Cycloidal rise over `rise`, a dwell of `dwell` at full lift, a cycloidal return over
% `rise`, then a dwell at the base circle.
s = 0;
if theta < rise
    s = cycloidal(theta / rise) * lift;
elseif theta < rise + dwell
    s = lift;
elseif theta < 2 * rise + dwell
    s = (1 - cycloidal((theta - rise - dwell) / rise)) * lift;
end
r = base + s;
end
```

```matlab file=cycloidal.m
function y = cycloidal(u)
% Normalized cycloidal motion law: 0 at u = 0, 1 at u = 1, zero velocity and acceleration at both ends.
y = u - sin(2 * pi * u) / (2 * pi);
end
```

```part m file=disc_cam.part
// A disc cam whose profile comes from its motion law, computed in MATLAB code: camBaseRadius.m
// sizes the base circle for the pressure-angle limit, and camRadius.m gives the pitch radius at
// each 30 deg station (cycloidal rise, dwell, cycloidal return). Change an input and the
// profile regenerates from the functions.
part disc_cam {
    input lift : length = 8 mm
    input rise : angle = 150 deg
    input dwell : angle = 30 deg
    input max_pressure : angle = 30 deg
    input thickness : length = 10 mm

    let base = camBaseRadius(lift = input.lift, rise = input.rise, max_pressure = input.max_pressure) as m
    let r0 = camRadius(theta = 0 deg, base = base, lift = input.lift, rise = input.rise, dwell = input.dwell) as m
    let r30 = camRadius(theta = 30 deg, base = base, lift = input.lift, rise = input.rise, dwell = input.dwell) as m
    let r60 = camRadius(theta = 60 deg, base = base, lift = input.lift, rise = input.rise, dwell = input.dwell) as m
    let r90 = camRadius(theta = 90 deg, base = base, lift = input.lift, rise = input.rise, dwell = input.dwell) as m
    let r120 = camRadius(theta = 120 deg, base = base, lift = input.lift, rise = input.rise, dwell = input.dwell) as m
    let r150 = camRadius(theta = 150 deg, base = base, lift = input.lift, rise = input.rise, dwell = input.dwell) as m
    let r180 = camRadius(theta = 180 deg, base = base, lift = input.lift, rise = input.rise, dwell = input.dwell) as m
    let r210 = camRadius(theta = 210 deg, base = base, lift = input.lift, rise = input.rise, dwell = input.dwell) as m
    let r240 = camRadius(theta = 240 deg, base = base, lift = input.lift, rise = input.rise, dwell = input.dwell) as m
    let r270 = camRadius(theta = 270 deg, base = base, lift = input.lift, rise = input.rise, dwell = input.dwell) as m
    let r300 = camRadius(theta = 300 deg, base = base, lift = input.lift, rise = input.rise, dwell = input.dwell) as m
    let r330 = camRadius(theta = 330 deg, base = base, lift = input.lift, rise = input.rise, dwell = input.dwell) as m

    sketch profile on origin.xy {
        // Station points at r(theta) * [cos theta, sin theta].
        lobe = spline(points = [[r0, 0 mm], [r30 * 0.866025, r30 * 0.5], [r60 * 0.5, r60 * 0.866025], [0 mm, r90], [r120 * -0.5, r120 * 0.866025], [r150 * -0.866025, r150 * 0.5], [-r180, 0 mm], [r210 * -0.866025, r210 * -0.5], [r240 * -0.5, r240 * -0.866025], [0 mm, -r270], [r300 * 0.5, r300 * -0.866025], [r330 * 0.866025, r330 * -0.5]], closed = true)
    }
    feature disc = extrude(profile = sketch.profile, distance = input.thickness)
}
```

Change `lift` from 8 mm to 10 mm and the base circle grows to keep the pressure angle at 30°, and every station radius follows.

## Calling a function

| Form | Meaning |
|---|---|
| `camBaseRadius(lift = input.lift, rise = 150 deg, max_pressure = 30 deg) as m` | a same-folder function with named arguments |
| `camRadius(0 deg, base, input.lift, input.rise, input.dwell) as m` | positional arguments, in the order of the `function` line |
| `cams.lift(2 mm) as m` | `+cams/lift.m` in this folder or a folder above it |
| `lib.offset(input.width) as m` | a function of a folder brought in with `import * as lib from "./lib"` |
| `volatile liveWind() as m` | a function whose result can change from run to run, marked at the call |

- **Resolution.** A bare name is a function in the calling file's folder (its `private/` folder included), then a function on the project's MATLAB path. `pkg.fn` is `+pkg/fn.m`, found in the referring folder or the nearest folder above it, as in MATLAB. A name the folder does not define is an error at the call.
- **Files.** Paths in the function start at the project's folder, e.g. `readmatrix("tables/data.csv")`.
- **Arguments.** Named arguments map to the names on the `function` line; positional arguments fill the remaining parameters in order. An unknown name is an error that lists what the function takes: *takes (lift, rise, max_pressure), not `pitch`*.
- **Units.** Arguments cross into MATLAB as SI numbers: `8 mm` arrives as `0.008`, `150 deg` as `2.618`. The function returns a plain number, so the call states the unit of the result with `as <unit>`. The unit is then written in the design file, where review and search see it. A result with no `as` is dimensionless, and using it as a length is an error.
- **One result.** A value takes one number. A function that returns a vector or matrix is an error at the call (*returned 2 numbers*).

## Determinism

A design must regenerate the same way every time, so a value function must be deterministic.

- **Results that can change need `volatile`.** A function whose code reads the clock (`tic`, `toc`, `clock`, `now`, `datetime`), reads files (`load`, `readtable`, `readmatrix`), runs a shell command (`system`) or draws unseeded random numbers (`rand`, `randn`, `randi`, `randperm`) is an error at the call unless the call is marked `volatile`. Functions it calls in its folder are checked the same way. `volatile` changes when a function runs. What it may use stays the same: see [What a value function can use](#what-a-value-function-can-use).
- **The audit.** On first use, the compiler evaluates each deterministic call twice. Results that differ bit for bit fail as `design.value.nondeterministic`.
- **Interop wrappers.** A value function can call a library through interop: a MEX function, Python (`py.*`), a native library or Java. The compiler can't see inside those calls, so it treats the wrapper as a function of its arguments and relies on the audit: the library must return the same result for the same arguments. A library that reads the clock, files or the network belongs behind a `volatile` call. These calls run after you [allow them for the project](#python-and-external-programs). The cache key includes the digests of the library files beside the wrapper (the MEX binary, the `py.<module>` files, the libraries named in `loadlibrary` and `calllib`), so rebuilding one recomputes every value that reaches it.
- **Folder files.** Only function files in the function's folder and its `private/` folder join the call. A script beside them, such as a `try.m` that tests the wrapper, is left out.
- **Volatile values** are evaluated each time the part or assembly regenerates, and a release records the value it used in `runmat.lock`, so the released part or assembly reproduces bit for bit [not yet in the current release](pending:design.language.volatile-lock).

## What a value function can use

Each value is computed in a session of its own, which starts empty and ends with the result. It doesn't see the variables, search path or settings of your Command Window, and it can't change them.

- **Calculations.** All functions that only calculate work as they do in a script.
- **Files.** A function can read the files of its project. Relative paths start at the project's root folder, wherever the function is and whichever app computes the value. A design file outside any project uses its own folder as the project, so the function can read everything in that folder and the folders inside it. Files elsewhere are refused. When a file that a function read changes, or one it looked for appears, the open designs that use the value are computed again.
- **Refused.** Writing files, the network (`webread`), environment variables (`getenv`), saved secrets, questions to the person, new windows and plots are refused, also in a `volatile` call. The error names the function, the file and the line. To use such data in a design, save it to a file in the project from a script you run, and read that file.
- **Limits.** A value may run for 60 seconds, and calls may be 200 deep. On the command line, `RUNMAT_DESIGN_VALUE_TIME_LIMIT` sets another time limit in seconds.
- **Python, Java, MEX files and other programs** need your permission, as the next section describes.

## Python and external programs

A value function that uses Python, Java, a compiled MEX file, a native library or another program runs only after you allow it for the project. Such a program can do anything you can on your computer, including reading saved passwords and deleting files, so allow it only if you trust everyone who can edit the project.

**In the desktop app**, the app asks the first time a value needs one of these. Until you allow it, the value stays unresolved with a message in the editor, and the rest of the design keeps working. After *Don't allow*, the button on that message asks again. To change your answer later, open *Project settings* and use *Allow running Python and external programs*. Turning it off also stops the values that are running. A program that has detached itself from the app can keep running.

The permission is yours, for this project folder on this computer. It isn't stored in the project, so a copy, a moved folder or another person's computer asks again. A folder without a project file, such as `runmat.toml`, is allowed until you close the app.

**On the command line**, the command asks when it runs in a terminal. In a script or a CI job, name the project folder on the command:

```sh
runmat check cam/disc_cam.part --allow-programs cam
```

The option allows that one project for that one command and saves nothing. `runmat design` and `runmat test` take it too.

**The Agent and MCP clients** can't give this permission. They get the same message, and the value waits for your answer in the app.

**In a browser**, these programs can't run, and the value says so.

The function finds Python modules and MEX files that are in its own folder. A `system` call also needs `volatile`, as [Determinism](#determinism) describes.

Allowing programs doesn't change what `.m` code itself may do in a value function: it still can't read saved secrets, change files or use the network. A program it starts has no such limits.

## Caching

Each result is cached under a key made of the function file's digest, the digests of every folder function it reaches, the SI arguments bit for bit and the runtime version. Editing `cycloidal.m` re-runs every call that reaches it and nothing else. A failed function blocks only the values and features that depend on it; the rest of the file still regenerates.

## Quantities across the boundary

A function can also take and return values with units: an `arguments` block that declares `lift (1,1) quantity.Length` receives `8 mm` as a length, and a function that returns `quantity(0.012, "m")` needs no `as` at the call [not yet in the current release](pending:design.language.m-quantities).

## Circuit values

A `.circuit` component value or `param` can call a function the same way, with the same resolution through the circuit's folder, `private/` and `+package` folders, the same SI arguments and `as` unit, and the same refusal of functions with side effects. This filter's resistor comes from its corner frequency and its capacitor:

```matlab file=rcResistor.m
function r = rcResistor(fc, c)
% The resistor that puts an RC low-pass corner at fc (SI: Hz, F, ohm).
r = 1 / (2 * pi * fc * c);
end
```

```circuit m file=lowpass.circuit
circuit lowpass {
    root = main
    sheet main {
        port IN : in
        port OUT : out
        component R1 : "R0402-10K" = { value = rcResistor(fc = 160 Hz, c = 100 nF) as ohm }
        component C1 : "C0402-1U" = { value = 100 nF }
        net GND = { global = true, power_flag = true }
        connect [port.IN, net.IN, R1."1"]
        connect [port.OUT, net.OUT, R1."2", C1."1"]
        connect [net.GND, C1."2"]
    }
}
```

R1 is $1/(2\pi \cdot 160\ \text{Hz} \cdot 100\ \text{nF}) \approx 9.95\ \text{k}\Omega$. The circuit keeps the call, so the schematic, the BOM and the simulation read the computed value, and changing the corner recomputes it. While the runtime hasn't answered a call yet, the check reports the value as pending, with no error on what depends on it.

## In a .fea file

A `.fea` study uses a `.m` function when an input requires bounded computation that does not belong in the declarative study: a load signal, a spectrum or a geometry. The import lists the function name and its file:

```fea
import { impactPulse } from "./impactPulse.m"
```

The study then names the function by its bare name, `impactPulse`. A `.m` import can list several functions or rename one with `as`, as a `.fea` import does. Writing `function.impactPulse` is an error that names the bare form. [A MATLAB function in a study](/docs/eml/imports-and-modules#a-matlab-function-in-a-study) covers the import rules.

The imported file must define the named function entrypoint. It is found beside the study, as
MATLAB finds functions in the current folder: a study in a `runmat.toml` project reads it through
the project, and a study outside a project reads it from the study's folder. The compiler checks its
arguments, result, effects, capabilities, source digest, and executable revision. Scripts, ambient workspace reads, unapproved effects, ambiguous definitions,
or an incompatible result fail before materialization. Numerical signal generators may
suspend only when the compiler proves deterministic data-local work, including cooperative
CPU turns or completion of their owned numerical provider operations. Arbitrary asynchronous
calls, unknown targets and opaque receiver overrides do not inherit this permission.

### Generated signals

```fea
model impact_test {
    signal pulse : force over time {
        generated by impactPulse {
            arguments {
                peak = 1 kN
                duration = 6 ms
            }
            sample from 0 s to 50 ms at 100 kHz
            interpolation = linear
            extrapolation = reject
            tolerance = 1e-5 N
        }
    }
}
```

The corresponding `impactPulse.m` receives the requested sample coordinates as its first argument.
Quantity-bearing `.fea` arguments cross this boundary as canonical SI numeric values: newtons for
`peak`, seconds for `duration`, and seconds for `time`. The result must have one value per requested
sample:

```matlab
function force = impactPulse(time, peak, duration)
  arguments
      time (:,1) double
      peak (1,1) double
      duration (1,1) double
  end

  insidePulse = time <= duration;
  phase = min(time ./ duration, 1);
  force = peak .* sin(pi .* phase) .* insidePulse;
end
```

The signal declaration owns physical quantity, domain, sample range, interpolation, extrapolation,
and tolerance. The `.m` function computes values for admitted samples; it does not mutate the
model, select geometry, or run inside a solver kernel.

Sampling is deterministic. The planner may divide the sample domain into portable chunks and place
those chunks locally or on cluster workers. The materialized signal records the function source,
arguments, sample contract, result digest, and execution evidence so local and remote paths can be
compared exactly.

#### Generators that call interop code

A generator can be a `.m` wrapper that calls a MEX function, Python, a native library or Java.
The analysis can't see inside those calls, so it treats the wrapper as an opaque function of
its arguments:

- **Admitted:** a wrapper whose only effects beyond computation are interop calls. The
  interop call may suspend the wrapper while the library runs (a MEX call waits for the MEX
  thread), and that wait is admitted with the call. The check passes, and the signal records
  the audited policy.
- **Audited:** each sampling evaluates every chunk twice with the same arguments. Results that
  differ bit for bit fail with `fea.signal.generator_nondeterministic`, so a cached or remote
  realization always equals a fresh one.
- **Refused:** a wrapper whose code reads the clock, draws unseeded random numbers, reads or
  writes files, uses the network, or reads the environment or workspace. These effects make the
  samples depend on more than the arguments, and the check reports `signal generator must be
  pure` with the effects it found.

The realization is identified, and cached, by the wrapper's source digest, the digest of the
interop files it reaches, the program revision, the arguments and the sample contract. The
interop files are found beside the wrapper: the MEX binary of each function it calls
(`times_two.mexa64`), the Python module files of each `py.<module>` path (`<module>.py`,
`<package>/__init__.py`), and the libraries and headers named in `loadlibrary` and `calllib`.
Rebuilding the MEX function or editing the Python module starts a new realization. A library
loaded under a computed name (`loadlibrary(name)`) is not found; name it in the wrapper as a
quoted string. Generated spectra and geometry admit pure functions only.

A signal like this runs only in a project where you allow
[Python and external programs](#python-and-external-programs). RunMat checks this before it
prepares the geometry or the mesh. A function that the signal picks while it runs, such as one
from a list of names, is checked when the signal calls it. In the desktop app, the run stops with the name of the
signal, and the app asks; after you allow the project, run the study again. On the command
line, name the project folder:

```sh
runmat run shaker/test.fea --allow-programs shaker
```

The permission belongs to the run on your computer. A study sent to a cluster doesn't carry
it, so a study with such a signal is refused before it is sent. To solve one on a cluster,
sample the wrapper on your computer and write the values in the signal's `samples`. A study whose
functions are plain `.m` code needs no permission anywhere.

This shaker force comes from `times_two`, a Fortran MEX function:

```matlab
function force = shakerForce(time, peak)
% Shaker force at each sample time (SI: s, N). The shape comes from a Fortran MEX function.
  arguments
      time (:,1) double
      peak (1,1) double
  end
  force = peak .* times_two(sin(2 * pi * 5 .* time)) ./ 2;
end
```

```fea
import { shakerForce } from "./shakerForce.m"

model shaker_test {
    signal shaker : force over time {
        generated by shakerForce {
            arguments {
                peak = 2 kN
            }
            sample from 0 s to 1 s at 1 kHz
            interpolation = linear
            extrapolation = reject
            tolerance = 1e-3 N
        }
    }
}
```

#### Explicit physical axes and complex frequency inputs

Use `sample_points` instead of the uniform time declaration when the requested coordinates
are explicit. Every point must have the signal domain's units; points must be finite and
strictly increasing, with at least two entries. Frequency points must be nonnegative.
Do not combine `sample_points` with `sample from ...` in one generator.

```fea
import { harmonicDrive } from "./harmonicDrive.m"
model vibration_test {
    signal actuator : force over frequency {
        generated by harmonicDrive {
            arguments {}
            sample_points = [10 Hz, 17 Hz, 20 Hz]
            precision = complex128
            interpolation = linear
            extrapolation = reject
        }
    }
}
```

The function receives the frequency coordinates in hertz and returns one complex phasor
per coordinate. For example:

```matlab
function force = harmonicDrive(frequency)
  arguments
      frequency (:,1) double
  end
  force = (1 + 0.4i) * frequency;
end
```

The numeric argument declaration supplies the static callable contract; an untyped
parameter is not automatically assumed to be a numeric sample axis.

`precision` defaults to `real64`; declare `complex128` to retain complex samples. A complex
result cannot silently realize a real-only declaration. Explicit time axes use seconds,
for example `sample_points = [0 s, 6 ms, 50 ms]`. This is the shared generated-signal
contract, not a thermal-specific path. Declaring an input does not qualify a solver or
execution placement: each consuming formulation still has its own admission and evidence
gates. Generated values are materialized before numerical execution, not called from a
solver kernel.

### Generated spectra

Response spectra and random-excitation spectra use the same import boundary. Their declarations
still own frequency or period axes, ordinate quantity, damping, response measure, channels,
spectral convention, interpolation, extrapolation, and evidence. A function returns samples; it
does not define those FEA semantics implicitly.

### Generated geometry

A geometry declaration may materialize a typed function result:

```fea
import { makeBracket } from "./makeBracket.m"

geometry bracket {
    input width : length = 80 mm

    generated by makeBracket {
        arguments {
            width = input.width
        }
    }

    region body : solid {
        select output.region.body
        expect exactly_one
    }
}
```

`makeBracket.m` returns the typed geometry value expected by that declaration. Geometry operations
are the same immutable operations available to ordinary `.m` code; `geometry.withRegion` gives
the returned body the `output.region.body` name used by the `.fea` selector:

```matlab
function part = makeBracket(width)
  arguments
      width (1,1) double
  end

  depth = 0.05;
  height = 0.008;
  holeRadius = 0.005;

  stock = geometry.box(width, depth, height);
  hole = geometry.cylinder(holeRadius, height, [0 0 1], ...
      [width / 2, depth / 2, 0]);
  body = geometry.subtract(stock, hole);

  part = geometry.finish(body);
  part = geometry.withRegion(part, "body", geometry.solid(body));
end
```

Lengths arrive in meters because `length` inputs normalize to SI before portable function
execution. The function does not read the `.fea` geometry declaration or invent selector names at
runtime; its checked return value explicitly publishes the named region.

The function result must satisfy the declared geometry-output contract. The compiler admits the result
through the same canonical geometry validation, persistent-topology, region, meshing, caching, and
evidence path as imported or declaratively constructed geometry.

### Editor navigation

Go to definition on `impactPulse` opens the imported `.m` function. Signature help and
completion use its checked type. Editing the function invalidates dependent diagnostics and frozen
materializations; an old executable revision cannot silently satisfy the new source import.

## Libraries in other languages

An EML file calls MATLAB functions only. To use a library written in Python, C or C++, Java or Fortran, write a `.m` wrapper function that calls the library through interop, and call the wrapper from the EML file: a part value or a `.fea` generated signal. [Using interop from EML](/docs/interop/from-eml) shows a part and a study that do this.

## Read next

- [Checks and diagnostics](/docs/eml/checks-and-diagnostics)
- [Interop](/docs/interop)
