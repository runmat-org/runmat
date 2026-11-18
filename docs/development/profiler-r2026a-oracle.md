# Capture the remaining R2026a profiler contracts

Run these observations in an independent MATLAB R2026a release-stage, update-0
installation. Record the actual build and platform. An archived documentation
example or a RunMat result does not substitute for this receipt. Do not execute
these instructions in a session already collecting another user's profile.

The pinned [profile reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/profile.html)
describes function/name/type fields, entry/exit history and ExecutedLines. Its
local-function example prints `myFunction>square`. It does not settle every
nested, script-local, package, class, anonymous or line-count formatting case.
RunMat currently retains real typed labels/roles and rejects full report
publication; the observations below decide formatting, not executable authority.

## Preserve the environment and source

Use a new temporary MATLAB project folder owned by the operator. Retain the
exact source files and line endings. Capture:

```matlab
version_text = version;
release_id = version('-release');
release_text = evalc('disp(matlabRelease)');
platform = computer;
```

Confirm update 0 from the actual installation. Do not substitute an update-5
build or an announcement date. Keep the release/build text even when a build
date remains unknown. Record the operating system separately.

For each case, start with `profile off`, `profile clear`, then
`profile on -timestamp -historysize 128`. Perform only the selected call(s),
then immediately capture `p = profile('info')`. Emit diagnostics and save data
after info has stopped collection. Keep the entire report, including unexpected
driver, native and internal rows; do not select rows by guessed name spelling.

Save raw reports and environment values with `save(...,'-v7')` in that temporary
folder. Do not convert missing/NaN/zero clock values, trim names, transpose arrays,
sort rows, or normalize paths. Capture `fieldnames(p)`, `size(p.FunctionTable)`,
`fieldnames(p.FunctionTable)`, and the classes/sizes of its individual fields.
Preserve nested Parents/Children and empty arrays in the MAT file.

## Observe declaration labels and owners

Create `prof_owner_main.m` with these exact lines:

```matlab
function y = prof_owner_main(n)
y = prof_owner_local(n) + child(n);
    function r = child(x)
        r = grandchild(x);
        function q = grandchild(z)
            q = z + 1;
        end
    end
end
function r = prof_owner_local(x)
r = x * 2;
end
```

Capture a call with `prof_owner_main(3)`. Record all name, path and Type fields
without assuming that nested names use the local-function separator. Also
capture the function invoked twice in one collection to establish row reuse.

Create `prof_owner_script.m`:

```matlab
script_result = script_local(3);
function r = script_local(x)
r = x + 1;
end
```

Capture one script invocation, then a separate collection containing two
invocations of that same file. Record whether script and local function rows
exist, their ordering, names, types, counters and history indices. This decides
the remaining script row/name policy; a file display name is not assumed to be
FunctionName.

Create `+prof_pkg/entry.m`:

```matlab
function y = entry(x)
y = package_local(x);
end
function y = package_local(x)
y = x + 1;
end
```

Capture `prof_pkg.entry(3)` and retain the exact package/local qualification.

Create `+prof_pkg/Owner.m`:

```matlab
classdef Owner
    methods
        function obj = Owner()
        end
        function y = step(obj,x)
            y = x + 1;
        end
    end
    methods (Static)
        function y = twice(x)
            y = 2 * x;
        end
    end
end
```

Capture constructor, instance method and static method in separate collections.
Use `o = prof_pkg.Owner`, `o.step(3)`, and `prof_pkg.Owner.twice(3)` as appropriate;
create the instance before starting the instance-method collection. Record
exact class/method separators and Type spellings. Do not manufacture a name
from `declaring_class`, `method`, `is_static` or constructor role flags.

Create and call `h = @(x) x+1` in its own collection, retaining the source line
and whether the handle was created before collection. Anonymous naming/type
formatting remains a separate decision.

## Observe line-count boundaries

Create `prof_lines.m` with these exact lines:

```matlab
function y = prof_lines(n)
a = 0; b = 0;
for k = 1:n
    a = a + k; b = b + 1;
end
if a > 0
    a = a + 1;
end
y = a + b;
end
```

Capture separate collections for `n = 0`, `1`, and `3`. Keep exact ExecutedLines
rows and ordering. Decide semicolon-separated statements, loop/control headers,
empty-loop boundaries and repeated same-line visits from these receipts; do not
derive MATLAB NumExecutions by counting VM instructions or source statements.

Create `prof_lines_error.m`:

```matlab
function y = prof_lines_error()
a = 1;
error('profile_fixture:Expected','expected fixture error');
y = a;
end
```

Start collection, call it inside a caller's try/catch, retain the caught
identifier, then capture info. Create `prof_lines_wait.m`:

```matlab
function y = prof_lines_wait()
a = 1; pause(0.01);
y = a + 1;
end
```

Capture a call to that function in a separate collection. Record which lines
and counts appear for completed versus exceptional/waiting work. True asynchronous
future/callback behavior needs a separate pinned call recipe for the available
MATLAB toolbox; do not substitute a RunMat await syntax as a MATLAB oracle.
Times are observations, not deterministic golden numbers; retain overlap with
child calls and avoid requiring line-time sums to equal total time.

## Observe shapes, retirement and timing metadata

Capture fresh info, off/info, clear/info, and zero-history/no-history cases,
including empty FunctionTable, FunctionHistory, Parents, Children and
ExecutedLines shapes/classes. Capture sequence mode separately from timestamp
mode; retain seconds/microseconds values to decide fractional microsecond
policy. Observe the smallest accepted history sizes without inferring them
from the documented default.

Capture a directly recursive function, then a mutually recursive pair. Keep
call counts, recursive flags, times, parent/child arrays and history. The
reference warns about indirect-recursion timing; a platform-specific number
does not establish a more precise guarantee than that limitation.

Finally, observe source replacement/clear while collection is off and while
active, using operator-owned fixture files. Record exact errors and PartialData
behavior. Do not map generic missing instrumentation coverage to PartialData.
Capture ClockPrecision, ClockSpeed, Name and Overhead exactly as returned. These
values do not authorize RunMat to invent a hardware frequency or clock precision.

## Apply the receipt narrowly

Attach the source files, raw MAT reports, environment text and the exact call
sequence. Match raw labels against selected declaration owners. Add only the
formatter/count/shape rule established by a case, retaining unsupported domains
and platform differences. Full report registration remains closed until these
rules, real clock capabilities and execution-route coverage are qualified.
