# Changelog

_See [GitHub Releases](https://github.com/runmat-org/runmat/releases) for runtime release binaries._

## v0.7.9

The notes for this version will be added before its release.

## v0.7.8 - December 2026

### Simulation

#### Added

* While a study solves, Desktop shows the residual against its target, how fast it is falling, an estimate of the time left and whether the solve is converging, stalled or diverging. Agents get the same figures over MCP.
* A static structural study reports a load balance: the net force from each load beside the support reactions.

#### Changed

* A thermal study must declare the model's `thermal` block with its `reference_temperature`. `runmat check` now reports a missing block. In earlier versions the check passed and the run failed after meshing.
* A static study fails if a nonzero load adds up to zero over the faces it acts on, or if nothing loads the model. The message names the load and its region.

#### Fixed

* Maximum and minimum principal stress, and forces computed from stress over a face, are now correct where a part carries shear. In 0.7.2 through 0.7.7 the shear components were read in the wrong order, so these values could be wrong. Rerun any study that relies on them. Von Mises stress, displacement and support reactions were not affected.
* Maximum and minimum principal strain now treat the published shear strain as engineering shear. Earlier versions counted it twice, which overstated principal strain wherever a part carries shear. Strain components themselves were correct.
* Reading a strain or plastic strain value at a point now returns the standard equivalent strain by default. Earlier versions returned a value 1.5 times too large, and more where shear is present.
* Figures for an acoustic frequency run no longer report that the run was not found.
* A `load` block that sets `structural.pressure` now applies the pressure. In earlier versions the solver ignored it, so a study with no other load reported zero displacement and could pass its checks. Before you rerun a static study that sets pressure this way, check the sign of its value: see the pressure direction issue under Known issues, which also applies to the `pressure on <region> = <value>` form.
* An iterative solve that stops making progress now ends early and switches to the direct solver, where it could previously run to its 100,000-iteration limit.
* The first local run of a frequency study in a cloud project opens its results. It could previously report that the run was not found.
* A study can import parts from other folders of a project that has no `runmat.toml`.
* When a run stops, the message gives the reason, such as a time limit or a memory limit. It previously always said the user had cancelled it.

#### Known issues

* A structural pressure on a solid acts along the outward normal of the loaded face, so a positive value pulls on the face. A positive internal pressure on a bore makes the bore smaller. To push into a surface, enter a negative value. On a shell, the direction follows the winding of the shell elements, so check the sign of `net_force_n` in the load balance. Both `pressure on <region> = <value>` and the `structural.pressure` block are affected, as is follower pressure in a nonlinear analysis. Fluid-structure coupling applies fluid pressure in the correct direction and is not affected. The solid pressure code is the same in releases 0.7.1 through 0.7.7. In a study where pressure is the only load, displacement has the right size but the opposite direction, von Mises stress is unchanged, and signed stresses such as hoop stress have the opposite sign. Where pressure is combined with other loads, the results are wrong in size as well as direction. The simulation docs and the built-in reference for `pressure` describe the opposite sign.
* On Windows, a study on an assembly fails its check with a message that the assembly places no part. Studies on a single part work. 0.7.7 has the same defect.
* A static study on a thin or slender solid can fail to solve. Examples are a steel strip of 150 × 20 × 1 mm and a steel beam of 400 × 8 × 8 mm, each fixed at one end and loaded in bending. 0.7.8 reports `did not converge` or `stagnated`; 0.7.7 also fails on both examples, after a longer run. More parts are affected on Windows, where the solver cannot switch to the direct method when the iterative one stops making progress. A 300 × 10 × 10 mm steel rod solves on macOS and fails on Windows.

### MCAD

#### Added

* Scripts that import a part or an assembly can read its surfaces, their areas and the position of each component.
* A drawing view can show an exploded state defined in the assembly it imports, with balloons on the moved parts.
* A sketch warns when a corner arc has its ends swapped.

#### Fixed

* Orbiting a model over its top or bottom no longer makes the view jump.
* CAD previews for agents render while a study is solving. They previously timed out.
* Mass properties at a density you supply count every part of an assembly. They previously came back as zero.

#### Known issues

* A script that imports an assembly cannot read its geometry on Windows. On every platform, the import fails if the assembly holds exactly one component.

### ECAD

#### Changed

* A pin declared more than once in a component is one pin with several pads.

#### Fixed

* Updating a board from its schematic accepts the row IDs shown in the preview, and the preview returns the command that applies them.

### Agents

#### Added

* `design.audit` returns an assembly's parts, sizes, positions, mass and check results in one call.
* An agent can return a project to its live workspace after viewing an earlier run.
* Study results are marked out of date when a file they depend on changes.

#### Changed

* Edits you make in Desktop count as project revisions. An agent working from an older revision is told which files changed.

#### Fixed

* **Stop** always ends an agent's turn, and an interrupted reply offers **Retry**.
* `run_file` stops at the time limit the agent sets and reports that it timed out.
* Plans with unlimited MCP calls show as unlimited. They previously showed 0 calls left.

### Desktop

#### Fixed

* Links to project files in a Markdown notebook open the file.
* The editor resolves imports of `.part` and `.assembly` files in scripts and no longer underlines them as errors.
* The notice to convert older design files no longer lists files that are already current.

#### Known issues

* On Windows, a saved simulation in a cloud project does not open when this computer has no local copy of it, for example on a second computer. The run is listed, but its results fail to load. The results are stored in the cloud project, and they open on the computer that ran the simulation while its local copy is there.

### Command Line

#### Fixed

* `runmat check --json` and `runmat run --json` print only JSON to standard output. Messages from the CAD kernel and the GPU go to standard error.

## v0.7.7 - December 2026

### Simulation

#### Fixed

* When you run a study from a cloud project on your computer, RunMat now publishes the results to the project. In 0.7.6, the solve finished but publication failed with "workspace publication journal is reserved".

## v0.7.6 - December 2026

### Simulation

#### Changed

* Desktop now bases a study's memory budget on installed memory. If the study fits that budget but other programs leave too little memory free, Desktop warns that the run may slow down and lets it proceed. If the estimate exceeds the budget, Desktop stops before meshing and suggests a coarser mesh or a run in the cloud.
* A steady flow study can now converge when fluid flows back through part of a pressure outlet. The solver treats the specified pressure as total pressure where fluid enters and static pressure where it leaves. The run log shows convergence at each step, how many outlet faces have backflow and what share of the outlet flux flows back.

#### Fixed

* In nearly stagnant cells, such as those at the closed end of a manifold, the steady flow solver now checks mass balance against the cell's share of the inlet flow by volume. Round-off in a tiny local flow could previously keep the study from converging.

### Meshing

#### Fixed

* `cells_across_gap` now counts only gaps through material, such as the thickness of a tube wall. An empty slot or the space between parts no longer triggers extra refinement. In a row of pins or fins, the mesher skips pairs separated by another edge.
* The mesher now checks the angles between a tetrahedron's faces in physical space. This catches nearly flat elements that could pass the shape check in a mesh stretched along one direction and cause a flow solve to diverge.

### MCAD

#### Added

* Set `basic = true` on a drawing dimension to put a box around its value. A basic dimension gives the theoretically exact value that locates a tolerance zone.

#### Fixed

* You can select edges in a section view to dimension them. **Smart dimension** on a single straight edge now shows its length on the sheet. An angular dimension draws its arc through the point you picked.
* In perspective view, zooming in could make a click select a face behind the visible one. A click now selects the visible face.
* Motion plots track the center of the box around a subassembly's parts. A hinged subassembly with its origin on the hinge axis could show zero speed as it swung.
* **Auto-explode** now moves components whose connectors use axis-angle or Euler rotations.

### ECAD

#### Fixed

* KiCad imports keep symbol pin names when each name is unique and doesn't match another pin's number. This fixes LEDs drawn backwards in the schematic. Connections still use pin numbers.

### Licensing

#### Changed

* The [Free Use Grant](https://github.com/runmat-org/runmat/blob/v0.7.6/FREE-USE.md) now lists CAD models among the things you can build and share and includes them in the definition of a competing offering. It no longer has separate terms for simulation.

### Documentation

* The fluid and meshing guides describe k–ω SST turbulence, graded wall layers and a limit on face non-orthogonality. All three are marked as planned.

## v0.7.5 - December 2026

### Products and documentation

#### Changed

* Math and design now have their own product names, descriptions and pages: [RunMat](https://runmat.com) for math and code, and [CompileCAD](https://compilecad.com) for mechanical and electrical CAD and simulation. Both share one runtime: the same matrix and GPU math layer, the same parallel and distributed execution, and the same sign-in, so a model, a script and a study work together in one project. The documentation is organized by product to match.
* RunMat Model Language (RML) is now called Engineering Model Language (EML) in the documentation and the product. The files, the syntax and the diagnostic codes are unchanged. `.m` files stay MATLAB syntax and are not EML files.
* Every published crate now has a README and crates.io metadata, and crates.io publication resumes with this release.

### STEP import

#### Fixed

* A STEP file that stores `NONE` as a placeholder name no longer shows faces, edges or bodies called "NONE". They are treated as unnamed: bodies are listed as Body 1, Body 2 and so on, in place of "Solid".
* Picking a body selects that one body, not every body in the file.
* Importing some STEP assemblies into a part no longer crashes the app. An imported body now keeps exactly the faces its file gives it; same-surface faces are no longer merged, so face numbers in such imports can change.
* A part finds its STEP file whatever the extension's letter case (`.STEP`, `.stp`) and from another folder (`../geometry/part.STEP`).
* Importing a STEP file into a part names the part after the file, capitals included: importing into `Housing.part` writes `part Housing`. Before, the part name was lower-cased and the new part failed its own name check.

### Simulation

#### Changed

* Local simulation runs offline. Meshing and solving on your computer, in the command line, Desktop, the browser and compiled programs, no longer ask RunMat Server for a lease, need no sign-in or organization, and are not metered. Only cluster runs, which spread one study across several machines, connect to RunMat Server.
* `runmat run` and `runmat mesh` accept `--org` for local runs but ignore it with a warning; local simulation needs no organization.
* `RM.FEA.SignInRequired`, `RM.FEA.AllowanceUsed`, `RM.FEA.LeaseInvalid`, `RM.FEA.OrganizationForbidden` and `RM.FEA.ServerUnreachable` now come only from cluster runs.
* The browser SDK adds `createLocalFeaRunAdmission`, an admission host that grants local runs without a network request.

### MCAD

#### Added

* **Preview:** `fluid_volume` turns the cavity that solids enclose into a solid body for a flow study. Cap each opening with a `surface.planar` or `surface.fill` body; the feature keeps the space inside the caps and outside the solids, names each cap's face as a port (`port_A`, `port_B`, …) and the rest as the wetted walls. A leak names the uncapped opening, several cavities ask for a seed point, and a cap that misses its opening or cuts through a solid says where. **Simulate › Fluid volume** writes the feature, an output for the fluid body and the port and wall regions, and reports the volume. See [Fluid volumes](https://compilecad.com/docs/mcad/part/features#fluid-volumes). Steady flow studies on large assemblies are not ready in this release; they land in a following 0.7.x release.

#### Fixed

* A part with one output exports its body under the output's name, or its `label`, as [Regions and publish](https://compilecad.com/docs/mcad/part/regions-and-publish) describes. A study selects the body by that name. Before, the body took the part's name.

### Documentation

* A new guide, [Run a study on a STEP file](https://compilecad.com/docs/simulation/guides/run-a-study-on-a-step-file), takes a STEP file from import to results: import it into a part (**Edit as part** in the STEP viewer, the agent's `design_import`, or an `import` feature), name the faces the study loads and supports, write the materials into your own `.module` with their source cited, then mesh, pick the physics, run and read the results. Its worked example builds the fluid volume for an internal flow study (**Preview:** steady flow studies on large assemblies land in a following 0.7.x release). Temperature-dependent property tables are planned.
* A face that a STEP file leaves unnamed is named in a RunMat part that imports the file; the geometry pages no longer send you to another CAD program to name it.
* The language docs moved from `/docs/rml` to [`/docs/eml`](https://runmat.com/docs/eml), and "Using interop from RML" moved from `/docs/interop/from-rml` to `/docs/interop/from-eml`. The old addresses redirect to the new pages.

## v0.7.4 - December 2026

_December 11, 2026_

RunMat 0.7.4 fixes a problem found in 0.7.3: quadratic meshes that failed after an earlier study in the same session. It also fixes studies that couldn't find parts imported from a sibling or parent folder, a buckling study that ran for over half an hour, and CLI runs that blamed sign-in when the selected organization was the problem. Desktop and the command line on every platform now ship the same OpenCASCADE build.

### Simulation

#### Fixed

* Quadratic meshes work again. In 0.7.3, once one study in a session ran short of its simulation allowance, every later study in that session using quadratic elements (`order = quadratic`) failed to mesh with `QualityTargetUnreachable`. Meshing no longer depends on the allowance.
* When a quadratic mesh runs out of simulation allowance part-way, the run now says the allowance ran out, instead of reporting thousands of invalid elements.
* Studies run from outside their project find their imported parts again. `runmat run simulation/arm_landing.fea` placed no parts when the assembly imported them from a sibling folder (`../parts/arm.part`).
* Desktop runs studies in a project subfolder that import from the project root (`../materials.module`). 0.7.3 refused them with "source path escapes the declared source root". Imports that reach outside the project folder are still refused.
* Linear buckling studies are much faster. The column-buckling example finishes in under two minutes, down from more than 30 in 0.7.3, with the same result.

### Command Line

#### Fixed

* `runmat login` without `--org` now drops a saved organization you no longer belong to, and tells you. `runmat org list` shows your organizations, and `runmat login --org <id>` picks one.
* When a simulation run is refused because you aren't a member of the selected organization, the error now says so (`RM.FEA.OrganizationForbidden`) and how to pick another organization, instead of "authorization needs refreshing".
* The Windows command line now uses OpenCASCADE 7.8.1, the same version as macOS and Linux and the one simulation results are validated on.

### Desktop

#### Fixed

* When a study's check fails, the run panel shows the first error instead of "no runnable roots".
* When the agent writes a materials module and then the part that uses it, the editor now opens the part.
* Desktop now uses OpenCASCADE 7.8.1, the same version as the command line. 0.7.3 used a newer version that simulation hadn't been validated on.

### Documentation

* Five examples in the Mechanical CAD and model-language docs that didn't parse when copied on their own now do.

## v0.7.3 - December 2026

_December 7, 2026_

RunMat 0.7.3 lets you write parts, assemblies, drawings, circuits, board layouts and simulation studies as code in [RunMat Model Language (RML)](https://runmat.com/docs/rml), with the math in MATLAB syntax. A model file can import parts, materials and studies from other files, call MATLAB functions for computed values, and [reach Python, C and C++, Java and Fortran libraries](https://runmat.com/runtime/interop) through a MATLAB wrapper. This release also adds or completes about 100 MATLAB functions across data and file I/O, app UI and dialogs, developer tools, [parallel computing](https://runmat.com/runtime/parallel), numerics and deep learning, and matches MATLAB more closely in how names resolve and values display. `.part`, `.assembly`, `.drawing`, `.circuit`, `.circuit.layout` and `.fea` files written for 0.7.2 need one pass of the converter; see Breaking Changes below.

### RunMat Model Language (RML)

#### Added

* Parts, assemblies, drawings, circuits, boards, simulation studies and shared modules are now written in one language, RunMat Model Language (RML). Every file kind shares the same values, units, names, imports, comments and statement forms, so a rule learned in a `.part` file applies in a `.circuit` or `.fea` file. Math stays in `.m` files in MATLAB syntax.
* Added the `.module` file kind for shared declarations that other files import: materials, inputs and constants, feature definitions, weldment profiles, gauge and bend tables, design rules and circuit library entries. Entries written `private` stay in the module.
* Imports use one form in every file kind: `import { arm } from "./parts/arm.part"`, `import * as lib from "./lib"`, `import { buck as reg } from "./power"`. A study imports its geometry, materials and MATLAB functions the same way.
* The project's `runmat.toml` states the RunMat version once, in `[package] runmat-version`. Files no longer carry a `runmat 0.7` / `std 1` header.
* Any RML file can call a MATLAB function in its folder for a computed value, with named arguments and units across the boundary. When an input changes, RunMat calls the function again and regenerates what depends on it. The function can call other functions in its folder and `private/` helpers.
* RML files reach Python, C and C++, Java and Fortran libraries through a short `.m` wrapper function. A study's signal generator may call interop code: RunMat evaluates each sampled chunk twice and fails the run with `fea.signal.generator_nondeterministic` when the two results differ bit for bit. Rebuilding a MEX binary, shared library or Python module that a wrapper uses recomputes the values that depend on it.
* A `.fea` study outside a project can import MATLAB functions from its own folder.

#### Fixed

* Fixed `runmat check` hanging on a design value that calls a MATLAB function.
* Fixed a design value failing when its folder held a MATLAB script or class file next to the functions it calls. Only function files are loaded for design values.

### New and Completed MATLAB Functions

#### Data, Text and File I/O

* Tables and text: `clip`, `count`, `extract`, `summary`, `istabular`, `tail`, `struct2array`, `grouptransform`, `paddata`, `nominal`, `formattedDisplayText`, `corpusLanguage`, `ratioSentimentScores` and `regexptranslate` (`escape`, `wildcard` and `flexible`).
* Dates and releases: `date`, `calendar`, `nweekdate`, `matlabRelease` and `isMATLABReleaseOlderThan`; `uminus` and `uplus` on durations and calendar durations.
* Files: `parquetwrite` and `writestruct`. Table writers (`parquetwrite`, `writetable`, `writematrix`, `writecell`, `dlmwrite`) now work in the browser.
* `save -v7.3` writes an HDF5-based MAT-file.
* File functions read and write remote locations natively and in the browser: `s3://`, `gs://`, `wasbs://`, `hdfs://`, `runmat-server://` and read-only `http(s)://` URLs. In the browser, `s3://` and `gs://` requests are signed by the RunMat server with a storage connection that an organization admin adds in Settings ▸ Organization ▸ Storage; the page never holds the key.
* Secrets: `getSecret`, `setSecret`, `isSecret`, `listSecrets` and `getSecretMetadata`. A run on cluster workers reads secrets from the run owner's vault through its driver.
* `clipboard` copies and pastes text in Desktop, the command line and the browser.

#### App UI, Graphics and Dialogs

* [App components](https://runmat.com/docs/runtime/plotting/apps): `uifigure`, `uiaxes`, `uibutton`, `uicheckbox`, `uieditfield`, `uilabel`, `uicontrol`, `uigridlayout`, `uitabgroup`, `uitab`, `uimenu`, `uicontextmenu` and `uistyle` (with `addStyle`). An app can open several `uifigure` windows.
* Dialogs and window placement: `questdlg`, `inputdlg` and `movegui`.
* `waitfor` pauses a script until a figure or component closes or a property reaches a value, including while the user clicks and types in the app. A `waitfor` inside a callback pauses that callback while later clicks run.
* `theme` reads and sets a figure's light or dark theme, and `ThemeChangedFcn` runs when the theme changes, including in a browser session with no canvas attached.
* `inspect` opens the Property Inspector for graphics and app objects (see Desktop below).
* `getappdata` and `setappdata`.
* `slice` draws volume slices on planes and surfaces.
* `web` opens a page or a local HTML document. On Linux, the command line serves the document and its same-folder stylesheets and images from a private loopback address with an unguessable per-document token; no scripts are served.
* `set(t, 'Data', v)` and `t.Data = v` replace the data of an app table.
* `delete(h)` deletes a graphics object given its numeric handle, as returned by `plot` or `line`.

#### Developer Tools and Build Tool

* Build tool: `buildplan`, `buildtool` and `runmat buildtool`, with task groups (including nested groups written as `plan("g1:g2:t")`), the built-in task classes (`CleanTask`, `CodeIssuesTask`, `TestTask`, `PcodeTask` and `MexTask`), incremental builds from task inputs and outputs, `plot(plan)`, and `-parallel` runs on worker processes. `TestTask` writes JUnit, HTML and MAT test results and Cobertura coverage reports; `CodeIssuesTask` writes SARIF and MAT results.
* Testing: `testrunner`; the `matlab.unittest.selectors` classes (`HasName`, `HasProcedureName`, `HasBaseFolder`, `HasTag`, combined with `&`, `|` and `~`) with the `ContainsSubstring`, `StartsWithSubstring`, `EndsWithSubstring`, `Matches` and `IsSubsetOf` constraints; `runtests` options `Strict` and `ReportCoverageFor`; `table(results)` on test results. A saved test result loads in a new session.
* Code analysis and navigation: `checkcode`, `codeIssues`, `mtree` and `details`.
* Profiling and debugging: `profile`, `profsave`, `dbstop` and `bench`.
* `settings`, `demo`, `builddocsearchdb`, `libfunctionsview` and `perl`.

#### Parallel Computing and GPU

* Jobs: `batch`, `parcluster` (with saved and default profiles), `createJob`, `createTask` and `submit`, `getCurrentCluster`, `getAttachedFilesFolder`, `pctconfig`, `batchStartupOptionUsed`, and the `taskStartup` and `taskFinish` hooks.
* Scheduler messages: `dctSchedulerMessage` and `setSchedulerMessageHandler`.
* `maxNumCompThreads`, `canUseGPU`, `gpuDeviceCount` and `gpuDeviceTable`.
* `parfeval` and `fetchOutputs` run in the browser.

#### Numerics, Statistics and Finance

* `mle`, `dist`, `hess`, `isapprox`, `nearest`, `half`, `tstat`, `lime` and `Portfolio`.

#### Deep Learning

* Layers and data: `inputLayer`, `dropoutLayer`, `gruLayer`, `softmax` and `minibatchqueue` (including custom datastores).
* Importers: `importONNXNetwork`, `importONNXLayers`, `importKerasNetwork`, `importKerasLayers`, `importCaffeNetwork`, `importCaffeLayers` and `importTensorFlowNetwork`. An ONNX output that cannot be converted becomes a placeholder layer, and `findPlaceholderLayers` lists them.
* `exportONNXNetwork` exports image and DAG networks. SqueezeNet exported and imported again gives the same scores.
* `squeezenet` returns a pretrained SqueezeNet v1.1 ImageNet classifier after `runmat models install squeezenet`.
* `bert` returns a pretrained BERT network after `runmat models install bert`, including `Head="document-classifier"`. `bertTokenizer` with its `encode`, `decode`, `encodeTokens`, `subwordTokenize` and `wordTokenize` methods.
* `runmat models install` and `runmat models list` download and list pretrained models, each checked against a pinned SHA-256 digest.
* `imresize` with nearest, bilinear and bicubic methods. `augmentedImageDatastore` uses the same resampler.

### Language and Runtime

#### Changed

* Names are resolved when the code runs. A script that calls a function after `cd` or `addpath` finds it, as in MATLAB. An unknown name raises "Unrecognized function or variable 'x'." with the identifier `MATLAB:UndefinedFunction`.
* `.p` files run by bare name, and a `.p` file takes precedence over a `.m` file with the same name in the same folder.
* `class`, `underlyingType` and `evalc` return character vectors, as in MATLAB. Earlier versions returned strings, so `[class(x) '|']` built a string array.
* A scalar string displays with double quotes, and a character vector displays on its own line below `name =`.
* A function called as a statement runs with `nargout` 0.
* `strjoin` joins a string column vector into one string.
* Function definitions and anonymous functions accept ignored inputs, such as `function f(~, y)` and `@(~, y) y + 1`.

#### Fixed

* `arrayfun` applies the function to each element of an object array and returns one array per requested output.
* Assigning an object to an element of an undefined variable or `[]`, such as `p(1) = obj` or `q(4:5) = obj`, creates an object array of that class. Unassigned elements are filled by calling the class constructor with no arguments.
* A comma-separated list from a chained member of a built-in class, such as `{p.Tasks.Name}`, returns every value.
* `sort`, `unique` and `issorted` accept cell arrays of character vectors.
* `meshgrid(x)` with three outputs returns 3-D grids.
* An axes' `Children` lists its charts, not its label text.
* `save` and `load` now store the fields of struct arrays and object arrays in Level-5 MAT-files (`-v7`, `-v6`) element by element, as the MAT-file format specifies: every field of element 1, then every field of element 2. RunMat 0.7.1 and 0.7.2 stored them field by field. Their files load in other tools with values on the wrong elements, and other tools' files loaded in those releases the same way.

  **Affected files:** Level-5 MAT-files that RunMat 0.7.1 or 0.7.2 saved and that hold a struct array with more than one element and more than one field, at the top level or nested in a field or cell. Scalar structs, one-field struct arrays, `-v7.3` files and files written by other tools are not affected. RunMat 0.7.3 does not read the old order. RunMat 0.7.1 and 0.7.2 cannot build object arrays (concatenating objects and assigning an object to an indexed element both fail), so their files hold object arrays only when an object array loaded from another tool's file was saved again. Load the original file in RunMat 0.7.3 instead.

  **To repair a struct array**, load the affected file in RunMat 0.7.3, regroup the values, and save it again:

  ```matlab
  load('results.mat', 's')
  names = fieldnames(s);
  c = struct2cell(s);
  m = reshape(c(:), numel(s), numel(names));
  s = reshape(cell2struct(m, names, 2), size(s));
  save('results.mat', 's')
  ```

  The loaded array has the right size and field names; only the values sit on the wrong elements, and the regrouping moves each one back. A struct array nested in a field or cell has the same fault: repair the array that holds it first, then repair the nested array with the same steps, for example `t(1).inner` after `t`.
* On Windows, piping `runmat run` output to another program (for example `runmat run job.m | more`) no longer waits forever: the background execution helper no longer keeps the command's output pipe open.
* Studies whose inputs have default values now run in the browser, the same as on the desktop.

### Desktop

#### Added

* Added the Property Inspector. `inspect(h)` opens it in Desktop and in the browser; it shows the properties of one or more graphics or app objects, marks mixed and read-only values, and applies edits to every inspected object.

#### Changed

* An `inputdlg` dialog resizes horizontally only.
* When the runtime worker exits unexpectedly, Desktop starts a new one.
* When the agent fails to start, Desktop shows the download problem and a Retry button.

### Mechanical and Electronic Design

#### Fixed

* In drawings, Edit reopens GD&T frames, datums, datum targets, surface finishes and toleranced dimensions from the part's annotations, and ordinate, baseline and chain dimensions. Confirm updates the part and the drawing in one change.
* Delete removes a drawing sheet. Model edges can be selected on a sheet before a command starts.
* In part and assembly commands, a preselected item fills a selection field that appears only after you choose an option. Commands that need several picks say how many.
* `runmat fmt` changes only layout in design files: imports, aliases, field order and quoted text are kept exactly as written.
* `//` paths resolve from the project root (the outermost folder holding `runmat.toml`) in the command line, in design `use` and in `.fea` imports.

### Documentation

* Added a shared Get started section: install RunMat, choose a first file (a math script, a part, a circuit or a simulation), and run the same files from Desktop, the command line and the agent. Projects and `runmat.toml` are documented once for every file kind.
* Added the RML section: what RML is, Learn RML (values and units, names and selectors, imports and modules, calling MATLAB, checks and diagnostics, tools), one page per file kind, a reference with the grammar, keywords and diagnostic codes, and Converting from 0.7.2.
* Added a top-level Interop section for Python, C and C++, MEX, Java and Fortran, with a page on using interop from RML files.
* Most pages end with Read next links along their path.

### Breaking Changes in 0.7.3

* **RML replaces the 0.7.2 design and study syntax.** RunMat 0.7.3 reads only RML. `runmat check` reports each 0.7.2-format statement with the form to write instead. Convert a project once from a checkout of the RunMat repository, check it, and review the diff before you commit:

  ```sh
  node scripts/design/convert.mjs path/to/project
  node scripts/fea/convert.mjs path/to/project
  node scripts/design/convert.mjs --only=material_table path/to/project
  runmat check path/to/project
  ```

  The third command is needed once for projects that name materials without declaring them; it writes them to the project's `materials.module` with the values 0.7.2 used. Conversion keeps what each file describes and computes. One form is left for you to write by hand: an override that replaces a part at a pinned revision. [Converting from 0.7.2](/docs/rml/converting-from-072) lists every change.
* **Update Desktop to keep running cloud projects.** RunMat 0.7.3 retires the server route that Desktop 0.7.2 and earlier use to run cloud projects. Update Desktop to 0.7.3 to keep running them. From 0.7.3, Desktop shows an "Update RunMat" message when the server needs a newer version.
* **Undefined-name errors use the MATLAB identifier.** Code that catches `RunMat:UndefinedVariable` should catch `MATLAB:UndefinedFunction`.
* **`class`, `underlyingType` and `evalc` return character vectors.** Code that relied on the string result, for example with `==` or string functions, may need `string(...)`.
* **Struct-array MAT-files saved by 0.7.1 and 0.7.2** need the repair shown under Language and Runtime.

### Known Gaps (Planned for 0.7.4)

* `waitfor`: a callback that deletes its own source component stops with an error at the next `drawnow`; MATLAB keeps running it. An anonymous callback that calls a method with no outputs can fail with `RunMat:TooManyOutputs` inside a nested wait.
* Build tool: the `TaskGroup` constructor does not accept groups (nest groups with colon names instead); `addCodeCoverage` reports statement coverage only; loading a different build file from inside a running task raises `RunMat:BuildTool:ActiveInterpreter`.
* `batch` script and expression jobs do not run in the browser.
* Customizing a UI axes toolbar and its interactions is not supported yet.
* ONNX import covers the operators the documented examples use. Others, such as ConvTranspose, GRU, LRN and InstanceNormalization, raise an unsupported-operator error.

RunMat FEA, mechanical design, and electrical design are currently in beta. We will mark them as production-ready when development and validation are complete. Many capabilities are available; see the documentation for supported workflows and current limitations.

## v0.7.2 - November 2026

_November 18, 2026_

### Runtime and Native Packaging

#### Added

* Added a separate compile-time runtime pack for `runmat compile`. Each release publishes one pack per platform beside the CLI archive. Install it with `runmat aot install`, or pass `--install-aot-runtime` to let a noninteractive compile install it. On an offline machine, install a downloaded pack with `runmat aot install --offline --from PATH`. The CLI accepts only the pack whose digest matches its embedded manifest. Running scripts does not need the pack.
* The install scripts can install the compile-time pack with the CLI: `--with-aot-runtime` on Linux and macOS, `-WithAotRuntime` on Windows.

#### Changed

* Static analysis follows array shapes through function calls, multiple return values, indexed writes, slices, concatenation, dimension arithmetic and bounded indexed loops. Diagnostics in a calling script use the shapes a called function returns.
* Reduced interpreter overhead per call by passing execution state without copying it.

#### Fixed

* Fixed subplots that span several grid cells and axes placed with `Position`, in live figures and in exported images. A flat line now autoscales to a padded range, and the x-axis label stays below the tick labels.
* Fixed browser projects resolving the same relative path differently in memory and in IndexedDB storage.
* Markdown reports escape literal table cells and restrict image links.
* STEP files whose names contain non-ASCII characters import with their names intact.

### Desktop, SDK, and Editor

#### Added

* Added language-server support for `.part`, `.assembly`, `.drawing` and `.circuit` files: hovers and completion for keywords, operations, arguments, allowed values, units, materials, parts and packages, generated from the same registries the design tools read.
* Measure draws its dimension in the model and reports distance, ΔX, ΔY, ΔZ and angle in every design editor. A normal distance is drawn along the normal, with extension lines to the face it stands off.
* The Trace's Steps view shows each FEA study phase. The Trace follows the Log level and keeps a run's spans at every level.
* Long FEA phases report live progress: the stage's elapsed time, the run's elapsed time, and counts when the stage reports them. A percentage appears only when the runtime measured one.
* Added `RunMatSession.previewFeaStudyGeometry` to the SDK. `createFeaFieldScene` accepts legend terms from the study display and run assessments, and geometry summaries report `coordinateUnits`. `setLogFilter` works in browser builds.

#### Changed

* Design editors show notices and errors in a strip below the view.
* A trackpad pinch zooms the model or sheet under the fingers in every design view.
* The Results pane and circuit simulation results use one table and toolbar. Variables lists the script workspace only.
* The language server resolves `.fea` studies within the project root and keeps its session across project switches. An open study on a `.part` file is checked once, not every few seconds.
* Unit quick fixes apply to vectors, for example `[0, 0, -10] mm` where a force is expected.

#### Fixed

* Fixed program worker transfers stopping at a fixed 128 MiB limit; the runtime admits requests and results against the run budget.
* Fixed dialogs and menus appearing behind native MCAD and ECAD viewports.
* On Windows, opening a project or running a study no longer flashes console windows. The Desktop app and its workers start helper programs without a console window.

### Mechanical Design

#### Added

* Added assembly sketches on an origin plane or a component face, with every part sketch tool. Sketch points, lines and circles can serve as layout geometry for mates. Use edges brings component edges into a sketch, and the converted curves follow the component when it changes.
* Added assembly features: cuts, holes through several parts and weld beads, made from an assembly sketch.
* Added assembly commands for mate connectors and publishing, configurations and display states, options and effectivity, copy with mates, contact regions, envelopes, skeleton parts, release pins with Update pins, and document units. Components can draw as full, envelope, defeatured, midsurface or beam representations, and Visualization colors components by mass, volume, cost or count.
* Added assembly checks: Interface check, Hole alignment and Hole/fastener check.
* Added motion studies: kinematic animation with collision detection, a mate controller with named positions, dragging through a mate's free directions, and Basic motion for rigid-body dynamics. Results to .fea passes one part's mate loads and inertia to an FEA study. A motion study's plot is a RunMat figure with a playhead and click-to-scrub.
* Added part commands: Use edges (project, intersection, silhouette, offset on surface), Edit sketch plane, Instant 3D, Replace reference, Recognize features on an imported body, a weldment profile library (EN 10365 IPE, HEA and HEB sections and ASME B36.10M pipe), library features, and document settings for units, decimals, ISO or ASME standard and ISO 2768-1 tolerance class. Sheet-metal parts accept gauge tables and bend tables (DIN 6935 or a project CSV).
* Added sketch ellipses and elliptical arcs, regular polygons, splines through picked points, and single-line text that can be cut or extruded. Delete removes picked sketch curves and points in parts and assemblies.
* Added Evaluate commands for parts and assemblies: Check geometry, Section properties, Thickness, Curvature, Zebra, Deviation, DFM checks against a company rule pack, Cost from entered shop rates, and Check sketch.
* Added 3D annotations on parts: datums, GD&T, dimensions, surface finish, coatings, weld symbols, notes, auto-dimension and annotation views.
* Added Simulate commands on parts: named regions, defeatured representations, and full, defeatured, midsurface or beam representations. New study on a part or assembly opens the Simulation setup guide.
* Added drawing commands: Edit view, Check drawing (references, model, ISO 7200 title block and overlap) and Auto-explode. Drawings support imperial units, plan and cross sections, view titles, callouts with leaders, section lining by material, plan grids, level marks and occurrence-qualified dimensions on assembly views.

#### Changed

* Mass properties never assume a density. A part without a material shows its density as Unknown, with the reason.
* Values read in the units they display in, including `g`, `mm²` and `°`. Where a mass is expected, `g` is the gram.
* Renaming an input or region updates the assemblies and studies that use it.
* `.part`, `.circuit.layout` and `.fea` files report a wrong unit with one shared diagnostic at the value.
* Move face moves along a plane's normal, an edge or an axis. Offset face moves faces with rounds along them, including on imported STEP parts. Delete face removes a hole whose wall has several faces, and reports when it can't.
* Sweep and loft options that are not supported yet (guides, twist, tangency, centerline, close and thin) are refused by name. Earlier versions ignored them.
* Drawing notes wrap within their width and form a numbered list of general notes. Dimension figures keep clear of model lines, and each view draws its own tangent edges.

#### Fixed

* Fixed an extruded cut from a sketch on a face cutting away from the body.
* Fixed sketch point fields (a circle's or polygon's center, a text anchor, a split point) not taking a click on the sketch plane, the origin, or a model vertex.
* Fixed Offset of a model edge in a part sketch being refused.
* Measure draws the axis distance between two circles on one plane instead of their zero normal distance.
* An assembly component whose part does not compile is placed without its model, and the assembly says which part failed.
* Section views of imported STEP parts draw solid caps.

### Electronic Design

#### Added

* Added schematic and board commands: Rules, Net class, Change part, Footprint, Fitted (variant overrides), Swap pins or gates, Place, Align and Net length.
* View ▸ Grid draws the plane grid on the schematic and board tabs. Opening the Outline on a circuit without a board writes its first `.circuit.layout`.

#### Changed

* Design review identifies I²C lines by the parts' I²C pins. USB D+ and D− on a power-only port can be waived with `no_erc`.

### Finite-Element Analysis

#### Added

* Studies read RunMat MCAD `.part` and `.assembly` files as geometry. Region names come from the CAD file and are qualified by occurrence path in assemblies. A `select name` that matches no region is refused, and the message lists the names the file contains.
* Added a study `display` statement for field outputs, with unit, fixed range and precision. A fixed range clips values and marks the overflow. Each published assessment carries one summary line with the peak value and its location, and the Results rows show it.
* `runmat check` estimates the mesh size and its memory before a run and refuses a study that cannot fit. A run plan estimates its operations and refuses a run that the simulation allowance cannot cover.
* Added a shared material library with nominal properties and their sources. The siemens is a supported unit.
* The FEA source check reports each study's parameterized signals evaluated at the study's own inputs (`FeaSemanticProgram.evaluatedSignals` in the SDK), so a load can be labeled with its value before a run.

#### Changed

* FEA assembly reads declared material properties only. A study whose material declares no elastic properties fails with an error that names the material.
* Browser FEA derives its memory budget from the platform and the measured WebAssembly memory. The browser geometry host can grow to 4 GB. Meshing charges volume construction to its memory ceiling and refuses an oversized mesh with `MemoryBudgetExceeded`.
* Thermal result publication and factorization solves are admitted against the run's memory budget.
* Results name the run field they read, publish fields in a fixed order and omit empty fields. Stored run records carry a format version that changes with their shape.
* Results no longer report thermomechanical or electrothermal summary values that no solve computed. Thermomechanical fields come only from solved thermal or eigenstrain paths.
* Mode shapes (modal, buckling and acoustic) and the other per-mode fields of a modal run are published as relative values (unit `1`).
* Thin plates mesh with the gap between adjacent faces sized from the cell diagonal, about half the elements of before on a thin plate.

#### Fixed

* Fixed browser FEA checks on MCAD parts that never finished; they now fail promptly with the reason.
* Fixed the source check hiding file read errors; it reports the error at the file it names.
* Fixed a completed run without saved render topology failing to redraw its view.
* Fixed a run that resumes on another worker after its driver is replaced failing its resource accounting check.
* FEA studies in Desktop and the web sandbox save their results again. Saving a study's mesh and evidence no longer fails with `RM.FEA.RUN_STUDY.MESH_ARTIFACT_STORE_FAILED` in projects that run from a captured snapshot of their inputs.
* In projects that run from a captured snapshot of their inputs, `mesh.save`, `unzip`, `movefile`, `data.move` and `rmdir` work on the files and folders the run created. Inputs and files created outside the run stay read-only, and a folder that holds any of them is refused before anything changes.
* The multigrid coarse solve factors in place and no longer allocates a scratch buffer sized from the CPU cache, so its memory stays within the run plan.

RunMat FEA, mechanical design, and electrical design are currently in beta. We will mark them as production-ready when development and validation are complete. Many capabilities are available; see the documentation for supported workflows and current limitations.

## v0.7.1 - November 2026

_November 10, 2026_

### Runtime and Native Packaging

#### Fixed

* Fixed Windows standalone packaging to include Cargo-owned MSVC import archives and retain unversioned native imports.
* Fixed remote execution output ordering so original console records remain ordered with terminal observations. Fixed CRLF diagnostic excerpts to omit carriage returns.
* Bounded result replay reads by the caller's budget and the publication's closed object inventory.

### Desktop, SDK, and Editor

#### Added

* Added an Outline tab with docked Properties, script sections and typed symbols, and a checked FEA study tree. Added command search, configurable keymaps, a shortcut command box, and shared command menus with unavailable-action explanations.

#### Changed

* Updated file, Outline, and Properties controls for compact rows, clearer selection, collapsible panels, and narrow editor layouts. Quantity fields retain typed expressions when their forms refresh.
* Expanded the example catalog with captured runs that can open directly on their saved results, including FEA studies and multi-drone SLAM playback.
* Added CAD canvas context menus, command forms populated from the current selection, and shared navigation controls with mouse presets, cursor-centered zoom, orbit, and pan.
* Added a Settings menu with theme switching and links to account, usage, members, agent, navigation, and runtime settings. The agent panel shows thread and turn credit usage, and warns when less than 20% of the weekly allowance remains.
* New agent threads open on the Guide tab. Available guides reflect the project's files; examples open their entry document, including assemblies, parts, and circuits.
* Editor tabs that do not fit move into an overflow menu. Context chips stay on one line, with additional chips grouped under a count.
* Project ▸ Export lists the open document's supported formats. Properties applies values on Enter or blur, reverts them on Escape, and preserves authored units.
* Circuit simulation results show measurement limits, plot tabs and saved figure titles. Selecting a measurement opens its plot; overflowing figure tabs use the editor's overflow menu.

#### Fixed

* Fixed test setup failures disappearing without an explanation; the Run menu now shows why tests did not start. Fixed browser test coverage reports reading zero when execution returned site coverage.
* Fixed notebook scrolling unexpectedly zooming figures and detached notebook anchors leaving plots blank. Past-run figure tabs retain their recorded titles.
* Fixed context menus accidentally executing the item under the mouse when the opening right-click was released.
* Fixed simulation-usage reporting and settlement abandoning transient network or server errors; retries are bounded by the lease and retry limit. Fixed native and browser execution admission, including native test-worker attribution.
* Fixed guide answers settling unrelated questions. Typed answers bind to the displayed card and revision, explanation requests leave the card open, and quantity questions derive their dimensions from the declared quantity kind. Rejected replies identify the field that needs correction.
* Fixed saving during file loading overwriting content with empty text. Shared-file saves use the loaded collaborative document, and design checks read current unsaved edits through the save path.
* Circuit recordings appear only when their source hashes match the current files. Signed-out runs request sign-in, and failed or refused runs clear earlier results.

### Mechanical Design

#### Added

* Added text-based `.part`, `.assembly`, and `.drawing` documents with unit-aware inputs, configurations, cross-file references, and regeneration through the OCCT geometry kernel.
* Added part modeling, direct face edits, sheet-metal operations, assemblies with mates and patterns, and drawings with views, dimensions, notes, and parts lists. Supported design exports include STEP, meshes, and drawing sheets.
* Added design commands for mate connectors, reference curves, sheet-metal conversion, material and appearance changes, body promotion, file splitting, and component configurations.
* Added `sweep(..., follow_path)` so pipe and cable profiles stay perpendicular to their path through turns.
* Added a two-story house example with foundation, framing, envelope, interior, routed services, an electrical service one-line, and branch circuits.

#### Fixed

* Improved hidden-line processing for general-arrangement drawings of large assemblies. Drawing parts lists use the indented bill of materials, and balloons can identify subassemblies.
* Fixed radius and diameter arrows to end on the arc, and added a finding for notes placed outside the sheet. Mold Scale, Parting line, Undercut, and Scale body commands execute their modeling operations.
* Fixed the Sketch command on selected planes and faces so it creates the sketch feature for the editor to open.

#### Changed

* Drawing standards, several surface-analysis tools, direct `.fea` part/assembly references, the MATLAB-language CAD API, and general `runmat check` support for mechanical design files remain pending. Threads created through the canvas are cosmetic.

### Electronic Design

#### Added

* Added text-based `.circuit` schematics and `.circuit.layout` boards with hierarchical sheets, component variants, stackups, routing, copper pours, and electrical and design-rule checks.
* Added reusable footprint, symbol, and part declarations in library `.circuit` files, imported with `use`. Standard package strings generate their land patterns; custom footprints can be declared once and referenced by name.
* Added circuit simulation sections with analyses, waveform probes, and measures checked against declared limits. Supported analyses include operating point, DC, AC, transient, noise, temperature, and seeded Monte Carlo runs.
* Added fabrication exports including Gerber X2, Excellon drills, IPC-D-356A netlists, BOMs, pick-and-place files, IPC-2581C, and ODB++. Fabrication settings can be saved in the board.
* Added STEP export for board assemblies and their placed components.
* Added design inspection, rendering, checks, import/export, and staged source-edit tools for design documents, plus `runmat-design` commands for supported checks and exports.

#### Changed

* KiCad imports report content that does not carry over; the general KiCad round-trip qualification gate remains open. Board enclosure clearance checks, board-driven thermal/vibration studies, assembly-drawing polarity marks, and board-integrated field-solved impedance remain pending.

#### Fixed

* Fixed spurious transient current and voltage from floating-point cancellation when differentiating unchanged charge and flux histories.
* Reduced repeated via-contact searches during PCB stub and delay analysis by sharing one spatial index across each batch, while preserving exact contact checks across board layers.

### Finite-Element Analysis

#### Added

* Added result snapshots with saved view descriptions, verification, section cuts, translucent context geometry, and light or dark presentation. Supported snapshots include transient instants and acoustic frequency responses.
* Added `pressure_drop` outputs between fluid face regions and acoustic `transmission_loss` outputs between ports, with reference checks recorded in the simulation ledger.
* Added residual vectors and static correction for supported modal-reduced response studies, and published a modal truncation measure.
* Added CPU lossless quasi-static cross-section studies for trace impedance, effective permittivity, propagation delay, per-length capacitance and inductance, and supported differential-pair parameters.
* Added step-progress reporting for fluid, fluid–structure, and electrothermal execution. Local workers can append logs to `RUNMAT_WORKER_LOG_FILE` when no OpenTelemetry collector is configured.

#### Changed

* Unified study commands under `runmat check`, `runmat plan`, `runmat run`, and `runmat snapshot`; the `runmat fea` command group has been removed.
* Added a factor-free preconditioned LOBPCG modal solve path, budget-sized search subspaces, and inertia-based eigenvalue completeness checks. Modal resource planning accounts for the selected solver working set.
* Modal studies can select automatic, factorization, or iterative solving and choose their algebraic accuracy measure. Results publish normwise backward error alongside relative residuals, and eigenpair qualification uses the selected measure.
* Extended steady thermal conduction with a multigrid solve path and resource planning derived from the admitted run budget. Thermal placement limits remain separate from the authored study identity.
* Improved tetrahedral boundary recovery, geometry-tolerance handling, and local sizing around opposed faces and narrow gaps. Tet10 curved-node repair tracks the geometry that changes.
* Added saved histories for sampled study outputs, including acoustic frequency histories.
* Improved convergence for convection-dominated fluid solves and reused the preceding fluid solution during fluid–structure coupling iterations.
* Replaced fixed size limits on model-scaled numerical arrays and run data with limits derived from the admitted budget or platform. Memory-admission errors report required and available memory and scratch space.
* Fixed planned CPU and accelerator time overflowing during resource reconciliation for studies without a wall-time ceiling. Facet recovery polls cancellation between facets while retaining per-facet search limits.
* Improved snapshot cameras, legend readability, and millimeter-scale clipping. Saved views record their study output and, for modal and buckling views, their mode number.
* Linear-static structural solves currently require CPU execution. Authored frequency fan-out, cooperative partitioning, and resilience settings remain checked contracts where scheduler wiring and qualification are incomplete.

RunMat FEA, mechanical design, and electrical design are currently in beta. We will mark them as production-ready when development and validation are complete. Many capabilities are available; see the documentation for supported workflows and current limitations.

## v0.7.0 - November 2026

_November 9, 2026_

### Runtime

#### Added

* Added native Python interoperability through `py.*`, `pyrun`, and `pyrunfile`, with Python objects, keyword arguments, supported array conversions, and RunMat callbacks. Projects can select an interpreter and choose in-process or separate-process execution. Compatible in-process NumPy arrays can share read-only host storage; conversions and process boundaries use copies where required.
* Added native Java interoperability with object construction, method calls, classpaths, reflected overload selection, and callbacks. Declared JARs travel with the project, and Java exceptions retain their class and cause information in RunMat errors.
* Added C shared-library interfaces through `loadlibrary`/`calllib` and `clib.*`, including header-based interface preparation, typed pointers and structures, and supported callbacks. Added source-compatible MEX extensions built with RunMat for C, C++, Fortran, and supported GPU gateways. Prepared manifests bind extensions to their exact libraries and target ABI. Declared wheels, JARs, interfaces, and extension artifacts can be packaged for standalone programs and remote jobs; execution requires the corresponding host capabilities.

#### Changed

* Expanded canonical builtin entries with calling forms, argument/output reference documentation, type/shape inference, and editor help. Static analysis uses these contracts to infer result classes and dimensions for supported calls; catalog-backed reference pages and contextual signature help draw from the same catalog descriptions.
* Expanded deep-learning execution with network planning for supported convolutional and recurrent layers, dimension-label handling, forward execution, and `trainNetwork`/`trainnet` supervised training. Automatic differentiation tracks executed network operations and supported GPU-resident values; gradient calculation, parameter-tree updates, and Adam updates can retain device storage where the provider supports the required operations. Supervised training publishes complete parameter updates to a new network object, and unsupported layer or device routes return explicit errors.
* Extended cooperative execution and resource admission across numerical routines, foreign calls, native execution, and parallel work. Cancellation, suspended callbacks, output capture, and artifact publication retain the originating invocation's ownership and error cause. Managed-memory limits cover admitted RunMat allocations; graphics drivers, compiler internals, and documented plot-property temporaries remain outside that limit.
* Expanded numerical compatibility across sparse and dense linear algebra, ODE integration, optimization, strings, and array operations. Typed ODE options and continuous Runge–Kutta output support evaluating a solution between accepted steps. Optimization and shared numerical routines can yield to the host and respond to cancellation without restarting completed effects. Sparse factorization, solve, and reduction paths retain explicit input classes and output shapes across host and provider execution.

#### Fixed

* Fixed matrix parsing around signed imaginary values and dot operators adjacent to numeric literals, and preserved typed syntax errors inside nested constructs.
* Fixed empty triangular solves, GPU covariance edge cases, string addition, and missing-string handling.
* Fixed native continuation and statement-output handling so resumed execution preserves the selected program, requested outputs, and completed side effects. Fixed GPU shutdown ordering so device resources retire before process finalizers.

### GPU Acceleration

#### Added

* Added portable binary64 shader math for eligible native Vulkan devices, including logarithmic, exponential, power, trigonometric, and hyperbolic operations. The shader path uses shared numerical helpers and controlled SPIR-V generation so supported double-precision operations can execute on the device. Admission requires native F64, INT64, SPIR-V support, and the required Vulkan floating-point controls on supported Linux or Windows hosts. This path is unavailable on WebGPU and does not add double-precision support to every GPU backend.

#### Changed

* Refined GPU execution and fallback around exact value representation, allocation ownership, and invocation settings. Disabling new GPU computation still permits explicit reads of existing device values through their original owner; forbidding automatic CPU fallback now preserves the provider's unsupported-operation error.

### Desktop, SDK, and Editor

#### Added

* Added a dedicated Settings window with grouped application, project, runtime, and organization controls. Runtime settings expose effective values and their sources, support individual override resets, and keep user defaults separate from project policy. Execution, memory, acceleration, language, simulation storage, and foreign-runtime controls use the same typed configuration authority as the CLI and SDK; unsupported host options return capability errors.
* Added SDK APIs for runtime-setting resolution and editing, structured source checking, named script/function/study entrypoints, and cluster-program preparation. Hosts can inspect a named target's local and cluster availability before running it. Node hosts can initialize the packaged WASM runtime with supplied bytes and isolated in-memory application settings; reset preserves those session preferences until disposal.
* Added a Home screen with recent and shared projects, project filters, Git import, and examples organized by topic and the user's field. New-project selection includes example previews and a blank-project option; the native app also offers Open folder.
* Added a Run menu for named project entrypoints, the current and recently run files, selected or all tests, and local or available cluster targets. Added searchable quick actions for project and application tasks.
* Added guided FEA setup with editable study fields, named-region selection, readiness checks, scope review, and explicit confirmation before execution. Study previews and results show geometry, solver mesh, field colors, and supported deformation, with live run progress and logs.
* Added native coding-agent connection setup for installed Claude Code and Codex clients, with connection status and a browser sign-in handoff.

#### Changed

* Expanded shared editing with project presence, editor and figure pointers, draft recovery, and reconnect handling. Runs capture their input files before execution, and native cloud synchronization retries captured-run uploads after interruption.
* Improved file and folder import with destination previews, explicit conflict choices, cancellation, and per-file failure reporting. Native file-open handling routes supported files into their owning workspace.
* Changed the Command Window and output panes to keep their terminal mounted during output and semantic-highlighting updates, reducing transcript replay and preserving terminal selection and input handling.

#### Fixed

* Improved contextual signature help and compact builtin hovers, and bounded semantic tokens to UTF-16 physical lines. Fixed browser filesystem and artifact operations to retain their captured owners across asynchronous work and project changes.
* Fixed project changes and repeated startup so the runtime binds to the selected workspace. Fixed rejected study requests leaving the Agent panel busy, and saved Agent sessions in local and browser-backed projects as well as cloud projects. Session-storage failures now report the storage failure.
* Fixed newly created shared files failing to join collaborative editing while the server catches up, and made native event cleanup safe when called more than once.
* Fixed sign-in destinations, email-code modal resets, and account-profile recovery. Added email-code sign-in and durable first-party sessions.
* Fixed native FEA result redraws and deformation-toggle refreshes, reduced geometry-preview churn, and kept saved and embedded run figures interactive when their scene data is available.
* Fixed test-worker output without a test attribution being omitted from Desktop results.

### Server and Remote Execution

#### Added

* Added script submission with `runmat analysis.m --cluster engineering` and machine registration with `runmat cluster join engineering`, using an authorized login or API key. The CLI resolves the cluster name, verifies its signed execution identity, encrypts the workload, and returns captured console output when the run completes.

#### Changed

* Remote programs now carry authenticated project runtime policy without inheriting the submitter's or worker's personal settings, collector credentials, or ambient environment. Worker capabilities and scheduler assignments constrain execution; project preferences cannot enlarge resource allocations.
* Improved recovery and terminal reporting to preserve cancellation causes, original execution authority, output evidence, and process-retirement status across driver or worker replacement.

### Settings and Observability

#### Added

* Added opt-in OpenTelemetry trace and log export to user-owned collectors, with bounded queues, correlated records, and collector-acknowledged connection tests. Native hosts support HTTP/protobuf and gRPC; browser hosts support HTTP/protobuf. Collector export and product-telemetry consent are separate controls. Collector failures do not fail numerical runs.

### Finite-Element Analysis

#### Added

* Added native whole-study planning, local and cluster execution, recovery, and content-addressed result publication. Structural procedures include static, modal, transient, harmonic, spectrum, random-response, and buckling workflows. Each structural, electromagnetic, fluid, and coupled formulation has documented execution and validation limits.
* Added typed result, step, field, and mesh access with selective history reads and field rendering, connecting study execution to published outputs and their evidence.

#### Changed

* Replaced YAML `.fea` studies with a typed study language supporting physical units, modules, imported `.m` functions, reusable geometry and model declarations, load cases, sweeps, observations, and reductions. Use `runmat fea check`, `plan`, and `run` to inspect and execute a study, with explicit study or sweep selection when needed.
* FEA has breaking APIs and formulation-specific validation limits. Browser SDK hosts can check studies and execute supported local study forms through exact-geometry and numerical workers. Browser preparation of FEA cluster jobs remains unavailable; use the native OCCT-enabled CLI for that route. Unsupported execution requests fail closed.

### Licensing and Simulation Usage

#### Changed

* Changed RunMat's license to Business Source License 1.1 with the versioned free-use grant in `FREE-USE.md` and conversion to Apache 2.0 three years after each version's first public distribution. The grant covers specified individual, academic, open-source, and size-limited organizational production use, subject to its conditions and competing-offering exclusion.
* Added authenticated simulation admission and exact reference-operation accounting for new FEA meshing and solving, including local execution. Allowances use quantities of work displayed in GFLOP or TFLOP. Viewing and reusing computed outputs are unmetered; the accounting specification states numerical-library and OCCT exclusions. Ordinary local `.m` scripts and compiled programs remain offline and unmetered unless they execute FEA.
* Eligible academic institutions may receive a simulation-usage charge waiver after RunMat verifies and approves eligibility. The free-use grant links to the eligibility-verification request; approval is required.

RunMat FEA, mechanical design, and electrical design are currently in beta. We will mark them as production-ready when development and validation are complete. Many capabilities are available; see the documentation for supported workflows and current limitations.

## v0.6.3 - September 2026

_September 4, 2026_

### Desktop

#### Changed
* Expanded the Free plan to include Desktop local-folder projects, unlimited cloud projects, private sharing, and real-time collaboration without a subscription.
* Free now includes 30 days of project-version and run history, 2 GB of shared cloud storage, and 50 personal Agent credits per active member each month.
* Additional Agent credits and cloud storage can be purchased without changing plans. Enterprise remains available for extended history, organizational controls, private deployments, and dedicated support.
* Improved [history comparisons](https://runmat.com/docs/desktop/history-and-replay) with clearer diff highlighting, collapsed unchanged sections, and an explicit message for identical versions.

#### Fixed
* Fixed [Sandbox saving](https://runmat.com/docs/desktop/projects) to preserve unsaved editor changes when converting a Sandbox into a saved project.

### Runtime

No runtime changes or new runtime binaries in this release.

## [v0.6.2](https://github.com/runmat-org/runmat/compare/v0.6.1...v0.6.2) - August 2026

_August 26, 2026_

### Runtime

#### Added
* Added `runmat compile` for producing standalone host-native executables. RunMat now carries its matching AOT runtime in the main CLI, compiles through verified Native IR and relocatable objects, links only the required runtime surface, rejects incompatible targets and runtime catalogs, and supports explicit optimization, linker, temporary-file, replacement, and fallback policies.
* Added deterministic whole-program reachability and link planning for native compilation, including `runmat compile --explain-link` and `--link-plan-json` output with the retained functions, runtime families, capabilities, targets, symbols, and reasons behind each link decision.
* Added deterministic [package composition](https://runmat.com/docs/runtime/packages) for path, Git, RunMat Server snapshot, and public or encrypted private registry dependencies, with exact locks, frozen project handoffs, provenance, transactional native and browser caches, WASM-safe validation, read-only mounts, explicit update/offline/frozen behavior, and origin-scoped authentication.
* Added [MATLAB-compatible testing](https://runmat.com/docs/desktop/packages-and-tests) across the CLI, Core, LSP, WASM/npm, browser Web Workers, and Desktop, including semantic script/function/class discovery, immutable test plans, process/worker isolation, cancellation, retries, reports, artifacts, plugins, and backend-independent interpreter/JIT/WASM coverage.
* Added encrypted remote jobs and distributed tests across local processes, browser workers, customer-managed nodes, and hosted nodes, with exact frozen package closure, portable scheduling, resource pools, quota and billing enforcement, recovery and retention controls, and workload-content-safe relay and observability.
* Added cluster enrollment and node-service operations to the main `runmat` executable under `runmat cluster join`, with stable JSON automation output, inventory and credential rotation, and install, status, update, and removal support for systemd, launchd, and native Windows services.
* Added native storage and execution semantics for [all eight MATLAB integer classes](https://runmat.com/blog/adding-and-extending-integer-support-for-matlab-code-in-runmat) across scalars, dense and sparse arrays, complex values, containers, indexing, arithmetic, providers, serialization, distributed payloads, and WASM, preserving exact 64-bit values without a binary64 mirror and applying explicit compatibility gates at RunMat-only builtin boundaries.
* Added one shared static model for value, type, shape, callable, effect, capability, and requested-output facts across the compiler, LSP, `runmat check`, JIT, AOT, placement, testing, packages, and browser products, with stable identities and conservative diagnostics at dynamic boundaries.

#### Changed
* Changed adaptive native execution to compile canonical MIR through verified Native IR with guarded specialization, exact on-stack replacement, dependency-aware invalidation, bounded code lifetime, transactional workspace publication, and shared runtime and placement semantics without replaying completed effects.
* Unified Desktop project and runtime configuration under the canonical Rust `runmat-config` parser, validator, migration, and comment-preserving patch authority across CLI/runtime loading, Tauri, Server migration, and WASM/browser hosts; added nested artifact, run-history, script, notebook, acceleration, and figure-scene settings; made configured artifact roots authoritative throughout Desktop persistence; separated account, device, and project-local preferences; and removed the legacy TypeScript TOML parser/writer and obsolete prototype settings.
* Changed automatic CPU/GPU placement and VM fusion to evaluate provider capability, value representation, residency, transfer and synchronization cost, preparation state, future consumers, memory pressure, queues, cancellation, and CPU budgets before execution. Placement decisions now use bounded graph planning, structured diagnostics, transactional fallback, exact invalidation, and privacy-bounded adaptive feedback.

#### Fixed
* Fixed `try`/`catch` protection across nested control flow and native execution, preserving exact catch bindings, nested-handler and `rethrow` behavior, normal exits, and canonical exception identifiers without replaying completed work.
* Fixed native `spawn`/`await` execution so spawned work no longer blocks the awaiting runtime thread, and native suspension resumes at the exact post-`await` site without replaying completed effects.
* Fixed Windows WGPU initialization to default to Direct3D 12 while preserving explicit backend overrides, allowing compute and native plot presentation to share the same provider-owned GPU device.
* Fixed native OpenCascade geometry builds on Windows by using portable CXX bridge include paths instead of relying on Unix-style generated-header symlink layouts.

### Desktop

#### Added
* Students and instructors can now request complimentary RunMat Academic licenses directly from the product. Approved instructors can set up courses, add instructional staff, and invite students using their granted licenses.
* Connect RunMat projects to OpenAI ChatGPT and Codex, Anthropic Claude Code and Cowork, or any other MCP-compatible assistant. Connected assistants can synchronize project files, execute RunMat code, and return generated artifacts.
* Added a native Windows application frame with RunMat-styled drag, minimize, maximize/restore, and close controls, replacing duplicate Windows system chrome without affecting the browser, macOS, or Linux interfaces.
* Added interactive native Windows plot surfaces backed by the runtime's shared Direct3D 12/WGPU device, keeping presentation GPU-resident and avoiding CPU image readback and IPC transport for rendered frames.

#### Changed
* Changed [organizations](https://runmat.com/docs/desktop/collaboration) to use dedicated project pages with simpler switching and administration, configurable profiles and visibility, and readable organization and project URLs.
* Expanded file and folder workflows with renaming, duplication, version history, path copying, downloads, and deletion. Cloud and Temporary Sandbox projects can also be exported as ZIP archives, including generated artifacts.

#### Fixed
* Improved language-server startup, semantic-highlighting recovery, runtime loading, failure handling, and observability so projects recover more reliably when browser workers or background services restart.
* Fixed Windows native plots so they appear immediately, remain aligned through layout and DPI changes, and receive pointer, wheel, drag, and overlay interaction correctly.

## [v0.6.1](https://github.com/runmat-org/runmat/compare/v0.6.0...v0.6.1) - August 2026

_August 5, 2026_

### Runtime

#### Added
* Added consistent TTY-aware ANSI styling throughout human-facing CLI diagnostics, help, logs, headings, progress, and summaries, with per-stream detection, `--color=auto|always|never`, `NO_COLOR`, `CLICOLOR`, `CLICOLOR_FORCE`, `FORCE_COLOR`, and `TERM=dumb` support while keeping structured, raw, and program-owned output plain.

#### Fixed
* Fixed [`addpath`](https://runmat.com/docs/reference/builtins/addpath) and `addpath(genpath(...))` so `.m` functions on the session search path are callable immediately and across later REPL inputs through direct calls, `feval`, function handles, and callbacks, with `which`, path precedence, `rmpath`, packages, and private functions using the same runtime resolution behavior.

## [v0.6.0](https://github.com/runmat-org/runmat/compare/v0.5.6...v0.6.0) - July 2026

_July 28, 2026_

### Desktop

#### Added
* Added [restart + download RunMat Desktop](https://runmat.com/docs/desktop/troubleshooting) options for if runtime is terminated due to memory pressure by Chrome / Safari / browser runtimes

#### Fixed
* Fixed logout / auth token refresh. Previously, when your authentication token expired (2h after log in), you'd need to log in again.
* Fixed browser runtime worker recovery so lost/failed workers are fully reinitialized before commands run, instead of permanently failing with “RunMat session has not been initialised yet”
* Fixed intermittent syntax highlighting: the web LSP no longer acknowledges document open/change before the WASM document entry exists, and now publishes revision-safe lexical/semantic tokens (including `%` comments) as analysis runs

### Agent

#### Added
* Agent now supports image attachments
* Agent now supports dragged files as context attachments from file sidebar
* Attached context items show up as chips above the prompt input box, and are clear what's attached, and when
* Added geometry / fea study setup tools (we'll share more details on this soon — for now this is hidden)
* Added RCA background agent, which does a quick, low cost (>$0.001), multi-step, read-only root cause analysis using gpt-5.6-luna on every error. While we test this, RCA background agent runs are free. You can turn the RCA background agent off in settings if you'd like

#### Fixed
* Fixed agent project-persistence race: the agent could bind a stale memory store before the workspace filesystem provider was ready, so project sessions failed with “storage unavailable” (often after idle / restart)
* Fixed bug where undo plan would be binary serialized into agent context, causing wasted use / binary blob in context

### Runtime

#### Added
* Added argument-validation compatibility helpers, including `mustBe*` predicates and supporting identifier/validation utilities.
* Added table and timetable compatibility as a structured module instead of a single large file: constructors, conversions, indexing, selectors, predicates, IO, timetable handling, containers, metadata, registry, parsing, display, and object-backed table behavior.
* Added missing-value compatibility and filled out datetime/duration compatibility paths.
* Added broad numeric/array compatibility: `full`, `nchoosek`, `ndgrid`, `perms`, sparse descriptors, grouping utilities, row/column predicates, `blkdiag`, `toeplitz`, `ismembertol`, `issortedrows`, `setxor`, `bsxfun`, `erf`, `erfcinv`, `gammaln`, `realsqrt`, numeric limit helpers, `uint32`, `pol2cart`, `sinpi`, `cospi`, `lcm`, `primes`, `bounds`, moving-window reductions, and top-k reductions.
* Added linalg helpers including `decomposition`, `eigs`, `pagemtimes`, `pagetranspose`, `vecnorm`, and diagonal/triangular structure predicates.
* Added optimization/control builtins including [`lsqnonlin`](https://runmat.com/docs/reference/builtins/lsqnonlin), `coneprog`, `lqr`, and `pzmap`.
* Added signal/order-selection compatibility including `cheb2ord`, shared order-selection logic, and sample-rate/filter/resample improvements.
* Added statistics and ML compatibility: descriptive stats, distribution helpers, random sampling, covariance/correlation helpers, outlier cleanup, ECDF, hypothesis tests, clustering, nearest-neighbor/distance helpers, regression/classification helpers, `fitlm`, `predict`, `ridge`, `lasso`, `lassoglm`, `mnrfit`, `fitdist`, `fitctree`, `fitclinear`, `cvpartition`, `crossvalind`, `bayesopt`, and related option/encoding support.
* Added deep-learning compatibility primitives: `dlarray`, `dlfeval`, `dlgradient`, `dlnetwork`, `dlupdate`, `adamupdate`, `crossentropy`, layer descriptors, training options, supervised training helpers, sequence helpers, and ONNX export metadata.
* Added text analytics compatibility: tokenized documents, bags of words/ngrams, stop words, normalization, text transforms, HTML/file text extraction, word embeddings, word encoding, sentiment scores, dependency/entity/lemma/POS/sentence/type detail helpers, token details, and pattern utilities.
* Added plotting/UI compatibility builtins and broadened existing plotting argument parsing: axes/groot/gobjects, tick labels/formats/angles, axis scales, colororder/colormaps, `line`, `plotyy`, `plotmatrix`, `animatedline`, `addpoints`, `copyobj`, `findobj`, `ancestor`, `linkaxes`, `daspect`, `datacursormode`, `dataTipTextRow`, `fcontour`, `fsurf`, `triplot`, `sphere`, `quiver3`, `polarhistogram`, `polarscatter`, `histogram2`, `ribbon`, `stackedplot`, `textscatter`, `wordcloud`, `waitbar`, zoom/pan/openGL, figure persistence, and close/figure property fixes.
* Added file/structured IO compatibility: `matfile`, HDF5/H5 helpers, parquet info/read helpers, xlswrite, read/write lines, XML helpers, file datastore descriptors, `uigetdir`, `open`, `opentoline`, `pcode`, diary/display/evalc, HTTP/REPL filesystem helpers, and MAT-file load/save improvements.
* Added graph/geometry compatibility: graph/digraph helpers, traversal/connectivity docs, and Delaunay triangulation support.
* Added finance helpers including Black-Scholes and MACD.
* Added object/introspection compatibility: dynamic properties, metaclass hierarchy, object save/load hooks, `onCleanup`, `memoize`, `numArgumentsFromSubscript`, `underlyingType`, identifier queries, debugger/runtests/timer compatibility, and related runtime metadata helpers.

#### Changed
* Moved [`runmat check`](https://runmat.com/docs/runtime/getting-started/cli) off bytecode-only validation onto the shared static-analysis frontend (with the LSP), so it reports Rust-style / JSON diagnostics for unresolved and runtime-dependent calls instead of treating successful bytecode compilation as `valid`
* Removed the unused startup-snapshot system as a pre-1.0 breaking cleanup: the `runmat-snapshot` crate and CLI, session loading APIs, `runtime.snapshot_path`, TypeScript snapshot initialization options, and packaged `stdlib.snapshot` artifact no longer exist. Workspace replay and remote filesystem snapshots are unchanged.

#### Fixed
* Fixed `@Class` folder constructor resolution so `Report(...)` from `src/@Report/Report.m` resolves correctly in manifest projects

### Math on Geometry / FEA System

* Re-wrote the `runmat-meshing` crate and solid meshing path originally written as a placeholder during the construction of the balance of the FEA pipeline was built in the wrong order for engineering-grade CAD-solid FEA. It forms candidate volume tetrahedra too early and then tries to recover CAD/source topology, boundary provenance, and element quality after the fact. That is backwards for trimmed CAD solids, holes, thin features, protected edges, load/constraint faces, material regions, and adaptive refinement. The solid meshing has been rewritten topology-first:

1. CAD topology is authoritative.
2. Curve meshes recover vertices and source edges first.
3. Surface meshes recover source faces and loops next.
4. A watertight oriented PLC/shell is validated before volume meshing.
5. Tetrahedron generation consumes that recovered PLC/shell.
6. Boundary/source constraints are recovered before quality optimization.
7. Sliver removal and smoothing run after constraints are present.
8. Solver readiness gates FEA assembly.
9. Mesh topology and quality is measurable and traceable

We are finishing wiring up the geometry loading, meshing, study preparation, execution and result visualization pieces of the system together. Stay tuned for more details on running math (specifically, solving physics ODEs) on meshed geometry in RunMat in the coming weeks!

## [v0.5.6](https://github.com/runmat-org/runmat/compare/v0.5.5...v0.5.6) - June 2026

_June 28, 2026_

### Desktop

#### Added
- Add a [Command Window (REPL)](https://runmat.com/docs/desktop/run-code) for interactive RunMat execution, with terminal-style editing, command history, multiline input, selection/copy, LSP-backed syntax highlighting, persisted session transcripts, runtime variables, and figure integration
- Add richer default sandbox content from file-backed fixtures, including a CAD STEP file, vibration dataset, 2D and 3D examples, signal filtering, flow-field, thermal diffusion, and a markdown welcome document
- Add Mermaid diagram rendering and editing support in markdown documents alongside existing math and code rendering

#### Changed
- Improve runtime panel behavior so script and REPL runs keep variables, figures, and selected sessions aligned without unnecessary figure-output placeholder flicker
- Improve plot, terminal, variable-table, and inspector layouts across narrow panels, resized workspaces, Safari, and Tauri
- Load default sandbox files from a dedicated fixture directory instead of inlining them in code

#### Fixed
- Fix Monaco semantic-token timing so files receive highlighting on initial load
- Fix REPL workspace probes so inspecting variables after a script run does not clear or hide existing figures
- Fix markdown editor Mermaid blocks so diagrams render consistently with the markdown renderer

### Runtime

#### Changed
- Preserve comments in detailed lexer and LSP token streams while filtering them from parser-facing tokenization, enabling comment-aware semantic highlighting without changing parser behavior
- Suppress final-expression output for command-form calls so commands such as `clc` do not emit `ans`
- Improve MIR read-before-assignment analysis through lowered temporary statements so diagnostics better reflect real initialization state

#### Fixed
- Fix `contour`, [`contourf`](https://runmat.com/docs/reference/builtins/contourf), and `contour3` validation for MATLAB-style vector and meshgrid coordinate inputs
- Fix CPU rendering and export of textured and image-mode surfaces so heatmap-like plots render through textured quads with correct colormap data

---

## [v0.5.5](https://github.com/runmat-org/runmat/compare/v0.5.3...v0.5.5) - June 2026

_June 26, 2026_

### Runtime

#### Added
- Add broader MATLAB compatibility across I/O, signal processing, optimization, symbolic math, plotting, control systems, and array construction, including `xlsread`, `writecell`, `textscan`, `importdata`, `uiputfile`, `unzip`, `imwrite`, `audioread`, `audioinfo`, [`pwelch`](https://runmat.com/docs/reference/builtins/pwelch), `periodogram`, `spectrogram`, `freqz`, `filtfilt`, `fir1`, `buttord`, `envelope`, `zplane`, `pskmod`, `lsqcurvefit`, `fminunc`, `quad`, `digits`, `vpa`, `int`, `nan`, `inf`, `zero`, `damp`, and `polarplot`
- Add MAT-file save/load coverage, including append workflows, and expand spreadsheet/text import/export paths through provider-backed filesystems
- Add resident GPU execution paths for complex math, signal, communication, modulation, Hilbert, gradient, reshape, meshgrid, polynomial integration, gamma, sinc, sign, and trigonometric workflows
- Add generalized eigenvalue support through [`eig(A, B)`](https://runmat.com/docs/reference/builtins/eig)
- Added geometry loading, meshing, and FEA solver support (early alpha). See [PR #399](https://github.com/runmat-org/runmat/pull/399) and [FEA docs](https://runmat.com/docs/simulation) for details. We will share more details as this work matures.

#### Changed
- Expand GPU acceleration plumbing with dedicated WGPU shader modules for signal and communications workloads, complex tensor residency, and shared provider APIs
- Improve plotting and scene export behavior, including async replay/export handling, image export ownership, geometry renderer grid toggles, colormap command syntax, and portable rendering metadata
- Harden runtime filesystem and diagnostic-path behavior so source paths, CWD-sensitive workflows, remote writes, create-new semantics, and WASM provider paths stay consistent across native, browser, and Windows environments

#### Fixed
- Fix GC safety by replacing dereference-oriented pointer APIs with opaque handles, explicit root guards, guarded borrow access, thread-local rooting, and Miri-backed soundness coverage
- Fix Windows CI and runtime compatibility issues involving path handling, OpenBLAS/LAPACK linking, CWD behavior, file dialog tests, and release build tooling
- Fix GPU/runtime regressions in image normalization, lazy-transpose reshape, WGPU complex trigonometry overflow handling, communications modulation fallback, constellation portability, envelope input layout, and complex unary metadata handling
- Fix `clear` inside active VM execution frames so hidden loop slots are preserved and browser/desktop workers do not trap or close response channels
- Fix interactive `input()` evaluation on native by removing nested executor blocking from the input hook path
- Fix MAT-file load robustness for compressed Level-5 payloads, endian variants, broader numeric storage classes, UTF char encodings, sparse matrices, and clearer unsupported-format diagnostics

### Agent

#### Added
- Added “Fix with RunMat Agent” to execution errors for easy agent-assisted fixes

#### Changed
- Improve browser Agent transport so turn submission, approvals, and resumes are scheduled work instead of long-running worker RPCs, allowing progress views and parallel/new Agent sessions to respond promptly
- Gate FEA/geometry Agent tools and model-visible guidance behind the same product feature flags as the desktop UI

#### Fixed
- Fix Agent prompt stickiness so only the active/current running turn is treated as sticky context
- Fix usage-cap and insufficient-credit flows so desktop shows upgrade interruptions instead of generic failures

### Development

#### Changed
- Document OCCT/CMake build requirements, add no-OCCT build support, align Linux and Windows runner bootstrap scripts, and move runtime WASM helper scripts into the runtime script namespace

---

## [v0.5.3](https://github.com/runmat-org/runmat/compare/v0.5.2...v0.5.3) - June 2026

_June 17, 2026_

### Runtime

#### Added
- Add broader symbolic math coverage — [`syms`](https://runmat.com/docs/reference/builtins/syms), `sym`, symbolic function declarations such as `syms y(x)`, symbolic powers, and scalar `limit` workflows now execute through parser, HIR, runtime, VM, and WASM paths
- Add signal, linear-algebra, and math builtins — [`hilbert`](https://runmat.com/docs/reference/builtins/hilbert), `unwrap`, `pulstran`, `rectpuls`, `tripuls`, `gauspuls`, `upsample`, `downsample`, `null`, and `heaviside` now cover common signal-processing, numeric, and symbolic scripts
- Add spreadsheet and file-selection workflows — `spreadsheetImportOptions`, `uigetfile`, expanded path commands, and provider-aware `cd` behavior now work across local, sandboxed, remote, and WASM filesystem providers
- Add root-locus plotting and output forms for transfer-function models

#### Changed
- Expand MATLAB command and call syntax support, including command-form path arguments, `grid minor`, `axis image`, and name-value call arguments written as `Name=value`
- Improve plotting property compatibility for `figure`, `gca`, axes `FontSize`, figure `Name`, `NumberTitle`, `Visible`, `Color`, `BackgroundColor`, and get/set/dot-property access paths

#### Fixed
- Fix browser/WASM runtime traps in plotting and timing paths, including WebGPU plotting presentation, tic/toc handle encoding, and symptom-regression coverage for node and Chrome execution
- Fix zero-output semantic function statement calls so direct, nested, persisted, and dynamic-eval functions do not request an output when MATLAB statement semantics require none
- Fix [`fzero`](https://runmat.com/docs/reference/builtins/fzero) optional outputs so `[x,fval]`, `[x,fval,exitflag]`, and `[x,fval,exitflag,output]` return ordered MATLAB-compatible results
- Fix byte-oriented `csvread` range reads so non-UTF-8 or nonnumeric content outside the selected numeric rectangle does not fail selected CSV imports
- Fix production name-resolution regressions for common builtins such as `rand`, `randn`, `tic`, `toc`, `gca`, `whos`, `tf`, and `null`

### Sandbox

#### Changed
- Keep filesystem and path operations provider-aware across native, sandboxed, remote, and WASM backends while preserving native process-cwd behavior where appropriate

---

## [v0.5.2](https://github.com/runmat-org/runmat/compare/v0.5.0...v0.5.2) - June 2026

_June 13, 2026_

### Runtime

#### Added
- Add sparse matrix support — [`sparse`](https://runmat.com/docs/reference/builtins/sparse) now introduces a sparse runtime value with display, metadata, `class`, `whos`, indexing, element-wise arithmetic, reductions, transposes, `find`, `nnz`, JSON/string conversion, WASM wire previews, and GPU fallback/residency integration
- Add optimization and linear-algebra builtins — `linprog` and `rref` now execute through runtime, VM, docs metadata, and generated builtin registration paths
- Add table and import workflows — [`readtable`](https://runmat.com/docs/reference/builtins/readtable), table objects, table `Properties`, dot/paren/brace table access and assignment, variable renaming, `height`, `width`, `groupsummary`, table-aware `sortrows`, datetime import support, and spreadsheet/text import plumbing cover common MATLAB tabular scripts
- Add image and signal builtins — `imhist` and `butter` now cover histogram and Butterworth-filter workflows with runtime, VM, docs metadata, and WebAssembly registry integration
- Add SISO transfer-function control workflows — [`tf('s')`](https://runmat.com/docs/reference/builtins/tf), `tf('z', Ts)`, transfer-function algebra, `feedback`, `dcgain`, `pole`, `isstable`, `stepinfo`, and multi-system `step` plotting/output forms now cover common control scripts
- Add MATLAB script execution support through `run`, including script side effects, plotting hooks, warnings, console output, and workspace updates across runtime and VM paths

#### Changed
- Generate and validate the WASM builtin registry from source-backed metadata, preserving proc-macro metadata so browser/runtime builds fail early when builtin coverage drifts
- Refresh builtin documentation and reference metadata for the new sparse, optimization, table, image, signal, control, and script-execution builtins
- Improve runtime dispatch, workspace, callable identity, and name-resolution plumbing needed by newly added builtins and workspace-visible zero-argument builtin calls

#### Fixed
- Fix workspace-first bare builtin reads so unshadowed builtins resolve correctly while assigned or loaded workspace variables still shadow builtin names
- Harden sparse allocation and conversion paths, including extreme dimension checks, sparse triplet validation, sparse logical conversion, sparse preview truncation reporting, and sparse-to-dense guardrails before large tensors are materialized
- Bound WASM wire payload previews so large values cannot exceed preview limits
- Guard snapshot header bounds during snapshot loading
- Fix a Windows CSV release issue in bytecode compilation paths

---

## [v0.5.0 ](https://github.com/runmat-org/runmat/compare/v0.4.9...v0.5.0) - June 2026

_June 3, 2026_

A major compiler and runtime revision. RunMat now resolves MATLAB language semantics through a staged, Rust-like compiler pipeline before bytecode is generated, and adds manifest-backed multi-file projects. See the [0.5 release post](https://runmat.com/blog/runmat-runtime-0-5-release) and the [compiler pipeline deep dive](https://runmat.com/blog/inside-runmat-runtime-compiler-pipeline).

### Runtime

#### Added
- Add [project composition](https://runmat.com/docs/get-started/projects) — `runmat.toml` and `runmat.json` manifests declare the package, source roots, local dependencies, and named entrypoints runnable through `runmat run <name>`, with source-root, package-folder (`+pkg`), class-folder (`@Class`), and private-helper discovery
- Add source [`classdef`](https://runmat.com/docs/runtime/classes) objects — class source now produces real runtime objects with constructors, properties, methods, inheritance, access rules, value vs handle behavior, static members, super calls, and custom indexing hooks (`subsref`/`subsasgn`) instead of a struct-like fallback
- Expand [function](https://runmat.com/docs/runtime/functions) semantics — requested-output-aware calls observable through `nargin`/`nargout`, `varargin`/`varargout`, local functions, nested functions that share parent scope, anonymous functions, captures, recursion, function handles, `feval`, and a supported `arguments` validation subset
- Add explicit indexing context — reads, assignment targets, deletions, `end`, comma-list reads, function-argument expansion, and overloaded object indexing are resolved as distinct operations before bytecode
- Add typed builtin descriptors — signatures, output behavior, completion policy, documentation, and stable error identifiers are shared across runtime execution, the [language server](https://runmat.com/docs/runtime/lsp/features), and generated reference docs
- Add structured [execution outcomes](https://runmat.com/docs/runtime/session/execution-requests) — workspace deltas, display events, streamed output, diagnostics, observed workspace/environment effects, figures touched, profiling data, suspension state, and fusion-plan metadata for REPLs, notebooks, Desktop, WebAssembly, and embedded hosts
- Add control-system builtins — `ss` now constructs state-space model objects from validated `A`/`B`/`C`/`D` matrices with continuous and discrete sample-time support, and `nyquist` now computes or plots SISO `tf` frequency responses with default or explicit frequency grids
- Add communications builtins — `qammod` now maps integer symbols to QAM constellations with Gray, binary, and custom ordering plus `UnitAveragePower` and `OutputDataType` options, and `scatterplot` now visualizes complex samples with decimation, offset, marker styling, and target-axes forms
- Add plotting and export builtins — `contour3` now creates 3-D contour line plots with contour levels rendered at their scalar heights, and `print` now exports figures through MATLAB-style figure-handle, filename, device, and resolution arguments
- Add optimization option support — `optimoptions` now builds solver-specific option structs, validates name-value overrides, and copies or updates existing options structs for supported optimization solvers

#### Changed
- Migrate the compiler and runtime to a staged semantic [pipeline](https://runmat.com/docs/runtime/compiler) — `source -> AST -> semantic HIR -> MIR -> MIR analysis -> VM layout + bytecode -> runtime/providers` — so names, functions, classes, output counts, indexing context, and workspace layout are resolved once and shared by the interpreter, language server, JIT, and acceleration planner
- Remove the legacy AST-to-bytecode execution paths in favor of the semantic pipeline
- Compile calls from typed callable identities and fallback policies — bound functions, builtins, dynamic names, external qualified names, methods, super calls, and `feval` targets share one [dispatch](https://runmat.com/docs/runtime/vm/dispatch) model, preserving function-handle identity
- Make workspace-visible bindings explicit — script exports, function locals, `ans`, and dynamic workspace operations route through VM workspace context
- Drive acceleration and [fusion](https://runmat.com/docs/runtime/gpu/fusion) planning from semantic facts — the compiler identifies fusion candidates, operation kinds, and effects, while the runtime and provider own GPU residency and concrete execution
- Split the WGPU provider out of a monolithic implementation into state, initialization, helper, trait, and operation modules
- Give the [JIT](https://runmat.com/docs/runtime/jit) a tagged value ABI boundary — semantic function identity, requested output counts, expanded arguments, and non-scalar runtime values now cross host calls, with the interpreter remaining the correctness fallback

### Desktop

#### Added
- Add [RunMat Desktop](https://runmat.com/blog/introducing-runmat-desktop) — a local, GPU-accelerated workspace for MATLAB-syntax code with an editor, plots, variables, notebooks, run history, local file access, optional cloud projects, and a project-aware Agent

### Agent

#### Added
- Add runnable Agent code blocks — RunMat/MATLAB-style snippets in Agent answers now render with editor controls, can be copied, and can be sent directly to runtime execution
- Add project-scoped Agent persistence so projects can restore Agent state automatically
- Add local-to-cloud project conversion support for Agent and history flows that need a cloud project

#### Changed
- Make Agent activity easier to follow by grouping long activity runs and replacing “Thinking” labels with clearer “Working” language
- Improve Agent execution and project synchronization across Desktop, browser, local, and cloud runtimes

---

## [v0.4.9](https://github.com/runmat-org/runmat/compare/v0.4.8...v0.4.9) - May 2026

_May 22, 2026_

### Runtime

#### Added
- Add control-system response builtins — [`step`](https://runmat.com/docs/reference/builtins/step) and `impulse` now compute or plot SISO `tf` responses, support automatic, scalar-final-time, and explicit time-vector sampling, return response/time column vectors, and validate unsupported model forms with clear diagnostics
- Add polygon plotting builtins — `patch` and `fill3` now create filled 2-D and 3-D polygon graphics handles with `Faces`/`Vertices`, coordinate, color, axes-handle, and common patch property support, backed by shared triangulation and GPU plotting render paths
- Add numerical analysis builtins — [`integral`](https://runmat.com/docs/reference/builtins/integral) now performs finite scalar adaptive quadrature for function handles, and `fminbnd` now performs bounded scalar minimization with Brent-style search, `optimset` options, multi-output diagnostics, and shared Brent helpers with `fzero`
- Add array, statistics, and signal-processing builtins — `repelem`, `mode`, `sinc`, `sawtooth`, and `square` now cover element replication, MATLAB-compatible modal reductions, normalized sinc evaluation, and periodic waveform generation
- Add numeric helper builtins — `complex`, `sind`, `cosd`, `tand`, `db`, and `fgetl` now support complex construction, degree-based trigonometry, decibel conversion, and line-oriented text-file reads

#### Fixed
- Fix [`errorbar`](https://runmat.com/docs/reference/builtins/errorbar) parsing for line specs before name-value pairs, y-only calls, explicit `x`/`y`/error inputs, and trailing line specs
- Fix MATLAB complex-constructor semantics, including unary complex storage, scalar expansion, and two-argument real-input validation

---

## [v0.4.8](https://github.com/runmat-org/runmat/compare/v0.4.6...v0.4.8) - May 2026

_May 15, 2026_

### Runtime

#### Added
- Add [`tf`](https://runmat.com/docs/reference/builtins/tf) — scalar-input scalar-output transfer-function objects now support numeric, logical, integer, complex, row-vector, and column-vector coefficient inputs, continuous and discrete sample-time defaults, `Variable`, `Ts`/`SampleTime`, `Numerator`, `Denominator`, `InputDelay`, and `OutputDelay` properties, and `class(H) == "tf"`
- Add angle conversion builtins — `deg2rad` and `rad2deg` now operate element-wise on scalars, vectors, matrices, N-D tensors, complex values, integer/logical inputs, and GPU-resident inputs, with fusion support for compatible element-wise expressions
- Add reference-line plotting — [`xline`](https://runmat.com/docs/reference/builtins/xline) and `yline` now draw vertical and horizontal reference lines with scalar or vector coordinates, line-style strings, labels, `LineWidth`, `Color`, `LabelOrientation`, `Visible`, returned graphics handles, and `get`/`set`/dot-property integration

#### Changed
- Track workspace assignments through the VM and Turbine JIT so interpreter fallback, compiled stores, `clear`, and `clearvars` publish only the variables assigned or removed by the current execution
- Route browser-backed file handles through async open and flush paths so `fopen`, `fclose`, `fread`, `fwrite`, `feof`, `fgets`, `fprintf`, and `frewind` share consistent registry and provider behavior across native and WASM hosts
- Expand plotting metadata and property handling for reference-line handles, including reference-line render data, legend labels, `Value`, style properties, and preservation of existing axis labels when reference lines are appended

#### Fixed
- Fix native session result handling for repeated multi-statement execution so final assignment values and workspace previews stay numeric after JIT compilation and fallback
- Fix parser diagnostic locations for malformed calls, expected identifiers, and member access after `.`, reporting the offending token instead of a stale source position
- Fix WGPU fused-kernel preflight checks to reject storage-buffer, bind-group, and arithmetic binding-count overflows before creating invalid WebGPU layouts
- Fix browser/WASM file close behavior so async flush failures keep the file registered, concurrent `fclose` calls close a file only once, and dirty buffers are restored if async write-back fails
- Fix `plot(x, y)` compatibility for matching row-vector and column-vector pairs with the same number of elements
- Fix [`fft`](https://runmat.com/docs/reference/builtins/fft) default-dimension output for row vectors so row orientation is preserved
- Fix single-point `hann`, `hamming`, and `blackman` windows by using the host path instead of provider paths that expect longer window lengths

### Sandbox

#### Changed
- Move the browser filesystem provider to async JavaScript filesystem operations for open, read, write, metadata, directory, rename, removal, and permission updates
- Avoid unnecessary initial file reads for write-create-truncate opens while preserving `create_new`, read, and append semantics

---

## [v0.4.6](https://github.com/runmat-org/runmat/compare/v0.4.5...v0.4.6) - May 2026

_May 8, 2026_

### Runtime

#### Added
- Add ODE solvers — `ode23`, [`ode45`](https://runmat.com/docs/reference/builtins/ode45), and `ode15s` now solve scalar, vector, and matrix-valued initial-value problems with adaptive stepping, requested `tspan` output points, and `RelTol`, `AbsTol`, `InitialStep`, and `MaxStep` options
- Add random distribution builtins — `exprnd`, `normrnd`, and `unifrnd`, including scalar and shaped outputs, deterministic host RNG behavior, parameter validation, and WGPU-backed generation when the active provider supports it
- Add image color and class conversion builtins — [`rgb2gray`](https://runmat.com/docs/reference/builtins/rgb2gray), `gray2rgb`, `ind2rgb`, `im2double`, `im2uint8`, `im2uint16`, `rgb2hsv`, `hsv2rgb`, `rgb2lab`, and `lab2rgb`
- Add [`heatmap`](https://runmat.com/docs/reference/builtins/heatmap) plot support with matrix CData input, optional row and column labels, returned graphics handles, colorbar support, and `get`/`set`/dot-property integration
- Add `clearvars` with explicit variable clearing and `-except` exclusions

#### Changed
- Split WGPU random distribution execution into dedicated provider code and add parameterized kernels for exponential, normal, and uniform distributions
- Reuse the shared value-to-string conversion path for graphics labels and property handling

---

## [v0.4.5](https://github.com/runmat-org/runmat/compare/v0.4.4...v0.4.5) - May 2026

_May 1, 2026_

### Runtime

#### Added
- Add image I/O and display support — [`imread`](https://runmat.com/docs/reference/builtins/imread) reads raster images into MATLAB-compatible grayscale, truecolor, and alpha arrays, and `imshow` displays numeric, logical, truecolor, and file-backed images with MATLAB-style display ranges
- Add interpolation builtins — [`interp1`](https://runmat.com/docs/reference/builtins/interp1), `interp2`, `spline`, `pchip`, and `ppval`, including piecewise-polynomial structs and linear, nearest, spline, and shape-preserving cubic paths
- Add optimization builtins — `fzero`, [`fsolve`](https://runmat.com/docs/reference/builtins/fsolve), and `optimset`, with bracket expansion, Brent refinement, finite-difference Levenberg-Marquardt solving, display/tolerance options, and output shape preservation
- Add `format` — session-persistent numeric display modes for `short`, `long`, `shortE`, `longE`, `shortG`, `longG`, `rat`, and `hex`
- Add `strsplit` with simple and regular-expression delimiters, `CollapseDelimiters`, `DelimiterType`, and optional delimiter-match output

#### Changed
- Extend tensor dtype metadata for `uint8` and `uint16` so `class`, WASM value previews, image operations, `diag`, reductions, and `zeros`/`ones(..., "like", value)` report and preserve integer image-style arrays correctly
- Share common tensor dtype coercion and clamping helpers across image, reduction, and array creation builtins
- Route numeric-to-string conversion through the active `format` mode so display output, string conversion, and complex formatting stay consistent

#### Fixed
- Fix command-form parsing so bare newlines terminate commands, while `...` continuations still work after multiple blank lines
- Fix `whos` and value metadata size reporting for tensors stored in the runtime's f64 backing representation

### Sandbox

#### Changed
- Share the default browser filesystem provider and IndexedDB backing across session instances, with ref-counted cleanup and consistent flush behavior
- Reject incompatible IndexedDB backing options instead of silently mixing providers with different timing hooks or flush policies

---

## [v0.4.4](https://github.com/runmat-org/runmat/compare/v0.4.1...v0.4.4) - April 2026

_April 24, 2026_

### Runtime

#### Added
- Add `cross` — MATLAB-compatible vector cross products across row vectors, column vectors, matrices, and higher-rank tensors, with GPU-resident execution for real-valued inputs when the active provider supports it
- Add [`gradient`](https://runmat.com/docs/reference/builtins/gradient) — numerical gradients with MATLAB-compatible matrix output ordering, scalar spacing support, complex host support, and WGPU-backed GPU residency for scalar-spacing gradients
- Add [`trapz`](https://runmat.com/docs/reference/builtins/trapz) and `cumtrapz` — trapezoidal and cumulative trapezoidal integration with scalar spacing, coordinate-vector spacing, explicit dimension selection, complex inputs, and GPU input fallback that re-uploads real-valued outputs for downstream GPU work
- Add [`sgtitle`](https://runmat.com/docs/reference/builtins/sgtitle) — figure-level titles for subplot layouts with text styling, explicit figure-handle targeting, `get`/`set` support, scene replay, and vector/native export support
- Add CLI artifact capture for script runs — `--artifacts-dir`, `--artifacts-manifest`, `--capture-figures`, `--figure-size`, and `--max-figures`

#### Changed
- Rename `runmat-ignition` to `runmat-vm` and split the VM, compiler, interpreter dispatch, indexing, runtime state, and acceleration paths into smaller modules
- Refactor the lexer, parser, HIR, core session, WASM runtime, and CLI layers for maintainability without changing their public behavior
- Expand TypeScript/WASM figure metadata to include `sgTitle` and `sgTitleStyle`, matching the new figure-level title support

#### Fixed
- Fix WGPU provider cleanup for intermediate GPU tensor handles so error paths release temporary device resources correctly
- Fix `gradient` shape handling for empty tensors and align WGPU gradient parameters for the backend layout
- Fix SVG/vector-export text positioning so subplot titles and figure-level titles scale correctly with font size
- Fix `sgtitle` serialization and child enumeration, and allow numeric values to be used as title text

### Sandbox

#### Changed
- Reorganize the browser/WASM runtime into dedicated API, plotting, session, stream, filesystem, GPU, snapshot, state, and wire-format modules
- Improve replay smoke coverage and GPU gradient coverage for the WASM target

### App

#### Changed
- Update remote-project CLI documentation around authentication, project selection, filesystem history, snapshots, git sync, retention policies, and `remote run`

---

## [v0.4.1](https://github.com/runmat-org/runmat/compare/v0.4.0...v0.4.1) - April 2026

_April 15, 2026_

### Runtime

#### Added
- Expand [`input()`](https://runmat.com/docs/reference/builtins/input) compatibility — numeric prompts now accept logical values, named constants (`pi`, `inf`, `nan`), and matrix/vector literals with MATLAB-compatible output types. Complex expressions such as `sqrt(2)` and `ones(3)` now evaluate through the full MATLAB pipeline when an eval hook is available
- Add configurable CLI credential storage for `runmat login` — `auto`, `secure`, `file`, and `memory`

#### Changed
- Improve CLI auth persistence — `auto` mode now prefers secure keyring storage and falls back to file-backed credentials with restricted permissions when secure storage is unavailable
- Extract remote auth and public API client logic into a dedicated `runmat-server-client` crate

#### Fixed
- Fix native `input()` evaluation stack overflow by isolating nested prompt evaluation from the outer interpreter call stack
- Fix GPU-backed selector indexing — GPU-resident index tensors now materialize correctly before linear and dimensional indexing

### Sandbox

#### Fixed
- Fix workspace/variable display after `clear()` — variables assigned later in the same execution block now reappear correctly in workspace snapshots
- Fix browser `input()` handling after session resets — reinitializing the WASM session now preserves the installed async input handler

### App

#### Added
- Expand the public API with project git import, project import status, usage notices, upgrade requests, chunk upload targets, data manifest access, run indexes, storage summaries, storage-category deletion, telemetry ingest, and web intake submission endpoints

---

## [v0.4.0](https://github.com/runmat-org/runmat/compare/v0.3.2...v0.4.0) - April 2026

_April 13, 2026_

### Runtime

#### Added

New [plot types](https://runmat.com/docs/reference/builtins#plotting):
- Add `stem` with GPU-accelerated rendering
- Add `errorbar` visualization
- Add `area` filled area plots
- Add `contour` / `contourf` with GPU-resident path rendering
- Add `plot3` 3D line plots
- Add `imagesc` scaled image display
- Add `pie` charts
- Add `histogram` plotting
- Add `semilogx`, `semilogy`, `loglog` log-scale axes
- Add `plot(y)` shorthand — single-argument plot

Plotting infrastructure:
- Add graphics handles and per-axes subplot state
- Add axes helpers: `xlim`, `ylim`, `zlim`, `caxis`/`clim`
- Add common signature forms: `bar(x,y)`, `surf(Z)`, `mesh(Z)`, `surfc(Z)`, `meshc(Z)`, `stairs(y)`
- Add `get`/`set` for plot handles with shared property access
- Add annotation and legend builtins: `title`, `xlabel`, `ylabel`, `zlabel`, `legend`
- Add 3D view controls: `view(az, el)`
- Add world-space text annotations

Numerical computing:
- Implement correct matrix division semantics — `\`, `/`, `.\`, `./` now have distinct, correct semantics through parser, HIR, bytecode, VM, and GPU paths. `mldivide` and `mrdivide` support triangular solves, dense square solves, tall least-squares, wide minimum-norm solves, transpose variants, and Cholesky-backed solves with GPU-resident F32 execution
- Implement full [FFT/IFFT family](https://runmat.com/blog/matlab-fft-guide) — `fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn` now fully implemented with underlying RustFFT for CPU paths and high-performance staged GPU shaders supporting power-of-two, radix-3, radix-5, mixed compositions, and Bluestein fallback for non-smooth/prime lengths. Complex array indexing now works throughout (`Y = fft(x); Y = Y(1:N/2)`)
- Add signal processing helpers — `hann`, `hamming`, `blackman` windowing functions and `nextpow2`, all with GPU acceleration. Supports `symmetric`/`periodic` modes and output type selection

Other:
- Add `clear`, `clc`, `close all` — session management commands now work in browser and native
- Add `datetime` — MATLAB-compatible construction, formatting, string conversion, and subtraction
- Add `duration` — display, arithmetic, and datetime interop
- Add [`peaks`](https://runmat.com/docs/reference/builtins/peaks) builtin — GPU-accelerated with mixed-residency tensor support and type inference

#### Changed
- Expand GPU fusion coverage — `sign`, `fix`, `hypot`, `pow2`, `asinh`, `acosh`, `atanh`, `mod`, `rem` now fuse into single GPU kernels automatically

#### Fixed
- Fix struct field indexing — `s.arr(k)` and `s.arr(1:n)` now work with MATLAB-compatible semantics
- Fix implicit struct creation — assigning to `r.x = 10` on an uninitialized variable now materializes a struct
- Fix `fprintf` compatibility for literal dollar signs and casted numeric inputs
- Fix `atan2` stack underflow that crashed scripts calling `atan2` with compound expressions
- Fix leading-dot floats — `.5` parsed as `0.5`
- Fix GPU tensor to f64 conversion for iterative solve workflows
- Fix range-indexing type errors
- Fix GPU memory cleanup on QR and `mrdivide` errors
- Fix `matmul` parameter caching
- Fix histogram and bar charts not displaying
- Fix right bar chart persisting after generating new charts
- Fix `contourf` Z dimension mismatch
- Fix `area` X/Y length mismatch
- Fix `image` surface data handling
- Fix `stairs` 1-argument form
- Fix Z-axis label styling
- Fix `plot` 3-argument overload
- Fix stem shader offset when baseline is hidden

### Sandbox

#### Added
- Add notebook editor infrastructure — markdown cells alongside code cells (not yet user-facing)
- Add RunMat Agent infrastructure — typed protocol, config, ops, and event model (not yet user-facing)

#### Fixed
- Fix artifact loading to return newest entry when an ID is reused
- Fix browser terminal `clear`/`clc` handling
- Fix runtime state leaking between notebook run sessions

#### Changed
- Improve path handling with safe segment escaping for dot components
- Improve auth flow — email verification now redirects directly to the sandbox with an auth modal
- Improve Auth0 email login flow
- Improve stdout deduplication and clear event handling

### App

#### Added
- Add [durable persistence and replay](https://runmat.com/blog/restoring-historical-run-state-scientific-numerical-calculations) for run artifacts

---

## [v0.3.2](https://github.com/runmat-org/runmat/compare/v0.3.0...v0.3.2) - March 2026

_March 24, 2026_

Deployment and infrastructure improvements for macOS, Windows, and Linux — no runtime or engine changes. Covers v0.3.1 through v0.3.2.

---

## [v0.3.0](https://github.com/runmat-org/runmat/compare/v0.2.8...v0.3.0) - March 2026

_March 24, 2026_

### Runtime

#### Added
- WebAssembly (WASM) compile target — RunMat now runs entirely in the [browser](https://runmat.com/docs/desktop) with WebGPU acceleration, published as the `runmat` npm package
- Add fused GPU rendering pipeline for 2D and 3D plots with zero-copy surface data path
- Add 3D depth camera with reversed-Z and dynamic clip planes
- Add type inference — context-aware shape resolvers track tensor shapes through the compiler
- Add builtins: `int32`, `uint16`, `isgpuarray`, `magic`, `empty`, `frewind`, `rand(m,n,p)`, `uint8` elementwise ops, `isequal`, `logical`, `cellfun` handle support, `fullfile`, `erase`, `atanh`, `tempname`
- Add full call stack in error diagnostics with stack depth limit and source location tracking
- Add [MATLAB compatibility mode](https://runmat.com/docs/runtime/matlab-compatibility)

#### Changed
- Migrate the entire VM, all builtins, and the GPU provider to async
- Change default error namespace to `RunMat` (from `MATLAB`)

#### Fixed
- Fix slice indexing shape preservation, `conv2` kernel flip, `chol` multi-output control flow, `load` auto-assignment, `dlmread`/`csvread` header parsing, `cummax`/`cummin` alignment, `fgets` character limit, native auto-init race condition, and GPU compute dispatch stack layout

### Sandbox

#### Added
- Launch browser sandbox at [runmat.com/sandbox](https://runmat.com/sandbox)

#### Fixed
- Fix save file behavior
- Fix figure state reset on re-run
- Fix variable inspector pagination — large vectors now paginate correctly
- Fix variable inspector caching — stale values no longer shown after re-runs
- Fix data file viewer error handling
#### Changed
- Show struct values before tensor values in the output panel
- Improve variable inspector layout

### App

#### Added
- Add [organizations, projects, and team memberships](https://runmat.com/docs/desktop/collaboration)

---

## [v0.2.8](https://github.com/runmat-org/runmat/compare/v0.2.7...v0.2.8) - December 2025

_December 22, 2025_

#### Added
- Add complex number support — complex arithmetic works throughout the runtime
- Add non-conjugate transpose (`.'`) — apostrophe handling now distinguishes from conjugate transpose
- Add Homebrew installation — `brew install runmat` (see [CLI docs](https://runmat.com/docs/runtime/getting-started/cli))

#### Changed
- Replace manual REPL input with `rustyline` for line editing, command history, and formatting
- Persist `ans` variable across expressions
- Display struct content in the REPL
- Improve multi-line formatting for `ls` and matrices
- Suppress output for assignments ending in `;`

#### Fixed
- Fix `save()` stack overflow bug

---

## [v0.2.7](https://github.com/runmat-org/runmat/compare/v0.2.6...v0.2.7) - December 2025

_December 2, 2025_

#### Added
- Add anonymous telemetry to help improve RunMat. No code is ever captured — only internal error codes. See [Telemetry](https://runmat.com/docs/runtime/development/telemetry) for details

#### Fixed
- Fix CLI version display

---

## [v0.2.6](https://github.com/runmat-org/runmat/compare/v0.0.4...v0.2.6) - November 2025

_November 21 – 24, 2025_

Covers [v0.2.0](https://github.com/runmat-org/runmat/compare/v0.0.4...v0.2.0) through v0.2.6.

#### Added

_[Accelerate](https://runmat.com/docs/runtime/gpu) (GPU backend):_
- Add [wgpu-based GPU backend](https://runmat.com/blog/runmat-accelerate-fastest-runtime-for-your-math) — Metal (macOS), DirectX 12 (Windows), Vulkan (Linux)
- Add cost model — runtime profiling routes work to CPU or GPU based on data size and transfer cost
- Add f32/f64 compute shaders for a broad set of builtins — `ones`, `zeros`, `rand`, reductions, and many more now dispatch to the GPU automatically

_[Fusion engine](https://runmat.com/docs/runtime/gpu/fusion):_
- Add computation graph pattern scanning — the runtime analyzes your code's computation graph, matches sequences against a library of fusible patterns, and replaces them with optimized GPU kernels automatically
- Add 5–6 initial fusion operations including elementwise math chains, where multiple operations collapse into a single GPU kernel eliminating intermediate memory traffic

---

## [v0.0.3](https://github.com/runmat-org/runmat/compare/v0.0.2...v0.0.3) - August 2025

_August 25, 2025_

#### Added
- Add [PowerShell installer](https://runmat.com/docs/get-started/install) for Windows

---

## [v0.0.2](https://github.com/runmat-org/runmat/compare/v0.0.1...v0.0.2) - August 2025

_August 19, 2025_

#### Added
- Implement interpretation for the core MATLAB language grammar and semantic surface, across the parser, HIR, and VM. See [Language Coverage](https://runmat.com/docs/runtime/matlab-compatibility) for the full matrix of implemented coverage

---

## [v0.0.1](https://github.com/runmat-org/runmat/releases/tag/v0.0.1) - August 2025

_August 10, 2025_

#### Added
- Initial release — lexer, architecture plan, project scaffolding
- Add release workflow with macOS signing, cross-compilation, crates.io publishing
