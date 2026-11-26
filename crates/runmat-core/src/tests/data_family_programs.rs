// MATLAB programs for the data family's documented forms, shared by the
// native executor tests (`data_family_forms.rs`) and the browser suite
// (`runmat-wasm/tests/data_family_browser.rs`, through `include!`), so both
// targets run the same assertions. `@DIR@` stands for a writable folder.

pub(crate) const PADDATA_ARRAYS: &str = r#"assert(isequal(paddata([1; 3; 5; 7], 6), [1; 3; 5; 7; 0; 0]));
assert(isequal(paddata([2 4 6 8], 6), [2 4 6 8 0 0]));
A = [1 3 5; 2 4 6; 7 8 10];
assert(isequal(paddata(A, [4 6]), [A zeros(3, 3); zeros(1, 6)]));
assert(isequal(paddata(A, 5), [A; zeros(2, 3)]));
B = paddata(A, 2, Dimension=3);
assert(isequal(size(B), [3 3 2]) && isequal(B(:, :, 1), A) && all(B(:, :, 2) == 0, 'all'));
assert(isequal(paddata(A, [2 4], Dimension=[2 1]), [A; zeros(1, 3)]));
assert(isequal(paddata([1 2 3], 2), [1 2 3]));
assert(isequal(paddata(A, [1 1]), A));
x = [1 2 3];
assert(isequal(paddata(x, 5, FillValue=9), [1 2 3 9 9]));
assert(isequal(paddata(x, [2 4]), [1 2 3 0; 0 0 0 0]));
assert(isa(paddata(int8([1 2]), 3), 'int8') && isa(paddata(single(1), [1 2]), 'single'));
assert(isequal(paddata(true, 3), [true; false; false]));"#;

pub(crate) const PADDATA_PATTERNS: &str = r#"assert(isequal(paddata([1; 3; 5; 7], 7, Pattern="edge", Side="leading"), [1; 1; 1; 1; 3; 5; 7]));
x = [1 2 3];
assert(isequal(paddata(x, 8, Pattern="circular"), [1 2 3 1 2 3 1 2]));
assert(isequal(paddata(x, 8, Pattern="flip"), [1 2 3 3 2 1 1 2]));
assert(isequal(paddata(x, 8, Pattern="reflect"), [1 2 3 2 1 2 3 2]));
assert(isequal(paddata(x, 5, Pattern="edge"), [1 2 3 3 3]));
assert(isequal(paddata(x, 5, Pattern="constant"), [1 2 3 0 0]));
assert(isequal(paddata(x, 5, Pattern="circular", Side="leading"), [2 3 1 2 3]));
assert(isequal(paddata(x, 5, Pattern="flip", Side="leading"), [2 1 1 2 3]));
assert(isequal(paddata(x, 5, Pattern="reflect", Side="leading"), [3 2 1 2 3]));
assert(isequal(paddata(x, 6, Side="both"), [0 1 2 3 0 0]));
assert(isequal(paddata(x, 7, Side="both", FillValue=-1), [-1 -1 1 2 3 -1 -1]));
assert(isequal(paddata(x, 6, Side="both", Pattern="edge"), [1 1 2 3 3 3]));
assert(isequal(paddata([1 2; 3 4], [3 3], Pattern="edge"), [1 2 2; 3 4 4; 3 4 4]));
try
    paddata(x, 5, FillValue=1, Pattern="edge");
    error('expected FillValue and Pattern to conflict');
catch err
    assert(startsWith(err.identifier, 'RunMat:paddata:'), err.identifier);
end"#;

pub(crate) const PADDATA_CONTAINERS: &str = r#"s = paddata(["a" "b"], 3);
assert(isequal(size(s), [1 3]) && s(1) == "a" && ismissing(s(3)));
c = paddata({1, 'a'}, 3);
assert(isequal(c, {1, 'a', []}));
assert(isequal(paddata({1, 2}, 4, Pattern="circular"), {1, 2, 1, 2}));
st = struct('a', {1, 2});
t = paddata(st, 3);
assert(numel(t) == 3 && isempty(t(3).a) && t(2).a == 2);
t2 = paddata(st, 4, FillValue=struct('a', 7));
assert(numel(t2) == 4 && t2(3).a == 7 && t2(4).a == 7);
ch = paddata('ab', 4);
assert(ischar(ch) && isequal(double(ch), [97 98 0 0]));"#;

pub(crate) const PADDATA_TABLES: &str = r#"num = [10; 20; 30]; log = logical([1; 0; 1]); str = ["Text 1"; "Text 2"; "Text 3"];
TT = timetable(num, log, str, TimeStep=hours(2), VariableNames=["num" "log" "str"]);
B1 = paddata(TT, 6);
assert(height(B1) == 6, 'height %d', height(B1));
assert(isequal(hours(B1.Time), (0:5)' * 2), mat2str(hours(B1.Time)));
assert(isequal(B1.num, [10; 20; 30; 0; 0; 0]));
assert(isequal(B1.log, logical([1; 0; 1; 0; 0; 0])) && all(ismissing(B1.str(4:6))));
B2 = paddata(TT, 6, FillValue={mean(num), 1, ""});
assert(isequal(B2.num(4:6), [20; 20; 20]));
assert(all(B2.log(4:6)) && all(B2.str(4:6) == ""));
T = table([1; 2], {'x'; 'y'}, 'RowNames', {'r1', 'r2'});
P = paddata(T, 4);
assert(height(P) == 4 && isequal(P.Var1, [1; 2; 0; 0]) && isequal(P.Var2, {'x'; 'y'; []; []}));
assert(isequal(cellstr(P.Properties.RowNames), {'r1'; 'r2'; 'Row3'; 'Row4'}));
Q = paddata(T, 4, Side="both");
assert(isequal(cellstr(Q.Properties.RowNames), {'Row1'; 'r1'; 'r2'; 'Row4'}));
E = paddata(table([1; 2]), 4, Pattern="edge");
assert(isequal(E.Var1, [1; 2; 2; 2]));
L = paddata(table([1; 2]), 4, Side="leading");
assert(isequal(L.Var1, [0; 0; 1; 2]));"#;

pub(crate) const PADDATA_ROW_AXES: &str = r#"t = datetime(2024, 1, 1) + hours((0:2)');
TT = timetable(t, [1; 2; 3], 'VariableNames', {'x'});
P = paddata(TT, 5);
assert(isequal(P.x, [1; 2; 3; 0; 0]));
assert(all(abs(datenum(P.Properties.RowTimes) - datenum(datetime(2024, 1, 1) + hours((0:4)'))) < 1e-9));
L = paddata(TT, 5, Side="leading");
assert(abs(datenum(L.Properties.RowTimes(1)) - datenum(datetime(2023, 12, 31, 22, 0, 0))) < 1e-9);
assert(isequal(L.x, [0; 0; 1; 2; 3]));
D = timetable(minutes([5; 10; 15]), [1; 2; 3], 'VariableNames', {'x'});
B = paddata(D, 6, Side="both", Pattern="edge");
assert(all(abs(hours(B.Properties.RowTimes - minutes((0:5)' * 5))) < 1e-9));
assert(isequal(B.x, [1; 1; 2; 3; 3; 3]));
I = timetable(seconds([0; 1; 3]), [1; 2; 3]);
try
    paddata(I, 5);
    error('expected irregular row times to be refused');
catch err
    assert(strcmp(err.identifier, 'RunMat:paddata:InvalidInput'), err.identifier);
end"#;

pub(crate) const EXTRACT_FORMS: &str = r#"str = ["73 Beacon St., Boston, MA, 02116"; "1640 Riverside Dr., Hill Valley, CA, 92530"; "138 Main St., Cambridge, MA, 02138"];
n = extract(str, digitsPattern);
assert(isequal(n, ["73" "02116"; "1640" "92530"; "138" "02138"]));
z = extract(str, digitsPattern + textBoundary);
assert(isequal(z, ["02116"; "92530"; "02138"]));
s = "All's well that ends well";
assert(extract(s, 1) == "A" && extract(s, strlength(s)) == "l");
w = extract(s, "well");
assert(isequal(w, ["well"; "well"]), strjoin(string(size(w))));
assert(isequal(extract(s, ["well" "All"]), ["All"; "well"; "well"]));
c = extract('abc 12 de 3', digitsPattern);
assert(iscell(c) && isequal(c(:), {'12'; '3'}));
cc = extract({'a1', 'b22'}, digitsPattern);
assert(iscell(cc) && isequal(cc(:), {'1'; '22'}));
assert(isequal(extract({'ab', 'cd'}, 2), {'b', 'd'}));
assert(isequal(extract(["ab" "cde"], [1 3]), ["a" "e"]));
assert(isequal(extract(s, lettersPattern(4)), ["well"; "that"; "ends"; "well"]));
assert(isequal(extract(s, {'that', 'ends'}), ["that"; "ends"]));
e = extract("xyz", digitsPattern);
assert(isstring(e) && isempty(e));
"#;

pub(crate) const WRITESTRUCT_FORMS: &str = r#"d = '@DIR@';
S = struct('Ensemble', struct('Music', 'Jazz', 'Instrument', struct('typeAttribute', 'wind', 'Text', 'Trumpet')));
writestruct(S, fullfile(d, 'band.xml'));
x = fileread(fullfile(d, 'band.xml'));
assert(contains(x, '<struct>') && contains(x, '<Music>Jazz</Music>'), x);
assert(contains(x, '<Instrument type="wind">') && contains(x, 'Trumpet'), x);
assert(contains(x, newline + "    <Ensemble>"), x);
R = readstruct(fullfile(d, 'band.xml'));
assert(strcmp(R.Ensemble.Music, "Jazz"));
writestruct(S, fullfile(d, 'band2.xml'), StructNodeName="JazzBand", PrettyPrint=false);
x = fileread(fullfile(d, 'band2.xml'));
assert(contains(x, '<JazzBand>') && ~contains(x, newline + "    <"), x);
U = struct('Instrument', struct('type_att', 'wind'));
writestruct(U, fullfile(d, 'u1.xml'));
assert(contains(fileread(fullfile(d, 'u1.xml')), '<type_att>wind</type_att>'));
writestruct(U, fullfile(d, 'u2.xml'), AttributeSuffix="_att");
assert(contains(fileread(fullfile(d, 'u2.xml')), '<Instrument type="wind"'));
N = struct('a', NaN, 'b', "x", 'c', missing);
writestruct(N, fullfile(d, 'n.xml'));
assert(contains(fileread(fullfile(d, 'n.xml')), '<a></a>') || contains(fileread(fullfile(d, 'n.xml')), '<a/>'));
J = struct();
J.Band.Musicians = [5 NaN Inf];
J.name = "Trio";
J.ok = true;
writestruct(J, fullfile(d, 'j.json'));
j = fileread(fullfile(d, 'j.json'));
assert(contains(j, '"name": "Trio"') && contains(j, 'NaN') && contains(j, '5.0'), j);
writestruct(J, fullfile(d, 'j2.json'), PreserveInfAndNaN=false, PrettyPrint=false);
j = fileread(fullfile(d, 'j2.json'));
assert(contains(j, 'null') && ~contains(j, 'NaN') && ~contains(j, 'Inf') && ~contains(j, newline + " "), j);
writestruct(J, fullfile(d, 'j.txt'), FileType="json", PreserveInfAndNaN=false);
assert(isequal(jsondecode(fileread(fullfile(d, 'j.txt'))).name, 'Trio'));
writestruct(struct('v', [1 2; 3 4]), fullfile(d, 'm.json'));
m = jsondecode(fileread(fullfile(d, 'm.json')));
assert(isequal(m.v, [1 2; 3 4]));
try
    writestruct(S, fullfile(d, 'bad.txt'));
    error('expected an unknown file type error');
catch err
    assert(startsWith(err.identifier, 'RunMat:writestruct:'), err.identifier);
end"#;

pub(crate) const DATA_DEFECTS_ROUND_FOUR: &str = r#"c = categorical(["A"; "B"; "A"]);
assert(isequal(size(c), [3 1]) && numel(c) == 3);
assert(isequal(size(categorical({'x', 'y'})), [1 2]));
d = '@DIR@';
fid = fopen(fullfile(d, 'x.json'), 'w');
fprintf(fid, '{"a": 1}');
fclose(fid);
try
    readstruct(fullfile(d, 'x.json'));
    error('expected the JSON file type to be selected');
catch err
    assert(contains(err.message, 'FileType'), err.message);
end
t = seconds([1; 2]);
num = [10; 20];
flag = [true; false];
TT = timetable(t, num, flag);
assert(isequal(string(TT.Properties.VariableNames), ["num" "flag"]), strjoin(string(TT.Properties.VariableNames)));
T = table(num, flag + 0, 'RowNames', {'r1', 'r2'});
assert(isequal(string(T.Properties.VariableNames), ["num" "Var2"]), strjoin(string(T.Properties.VariableNames)));
assert(isequal(string(timetable(num, 'RowTimes', t).Properties.VariableNames), "num"));"#;

pub(crate) const EXTRACT_MISSING: &str = r#"assert(ismissing(extract(string(missing), digitsPattern)));
r = extract(["a1b2"; missing; "c3d4"], digitsPattern);
assert(isequal(size(r), [3 2]));
assert(isequal(r([1 3], :), ["1" "2"; "3" "4"]) && all(ismissing(r(2, :))));
m = extract([missing missing], "x");
assert(isequal(size(m), [1 2]) && all(ismissing(m)));
p = extract(["ab"; missing], 1);
assert(p(1) == "a" && ismissing(p(2)));"#;

pub(crate) const PADDATA_NESTED_ZONED: &str = r#"inner = table([1; 2], ["a"; "b"], 'VariableNames', {'p', 'q'});
T = table([10; 20], inner, 'VariableNames', {'x', 'nested'});
P = paddata(T, 4);
assert(height(P) == 4 && isequal(P.x, [10; 20; 0; 0]));
assert(istable(P.nested) && height(P.nested) == 4);
assert(isequal(P.nested.p, [1; 2; 0; 0]));
assert(numel(P.nested.q) == 4 && isequal(P.nested.q(1:2), ["a"; "b"]));
L = paddata(T, 3, Side="leading", FillValue={7, {8, "z"}});
assert(isequal(L.x, [7; 10; 20]) && isequal(L.nested.p, [8; 1; 2]) && L.nested.q(1) == "z");
t = datetime(1710000000 + 3600 * (0:2)', 'ConvertFrom', 'posixtime', 'TimeZone', 'UTC');
Z = timetable(t, [1; 2; 3], 'VariableNames', {'v'});
Q = paddata(Z, 5);
rt = Q.Properties.RowTimes;
assert(strcmp(rt.TimeZone, 'UTC'));
assert(isequal(Q.v, [1; 2; 3; 0; 0]));
assert(all(rt == datetime(1710000000 + 3600 * (0:4)', 'ConvertFrom', 'posixtime', 'TimeZone', 'UTC')));
B = paddata(Z, 5, Side="both");
assert(all(B.Properties.RowTimes == datetime(1710000000 + 3600 * (-1:3)', 'ConvertFrom', 'posixtime', 'TimeZone', 'UTC')));
I = timetable(datetime(1710000000 + 3600 * [0; 1; 3], 'ConvertFrom', 'posixtime', 'TimeZone', 'UTC'), [1; 2; 3]);
try
    paddata(I, 5);
    error('expected irregular zoned row times to be refused');
catch err
    assert(strcmp(err.identifier, 'RunMat:paddata:InvalidInput'), err.identifier);
end"#;

pub(crate) const DURATION_FORMS: &str = r#"h = hours(0:2)';
assert(isduration(h) && isequal(size(h), [3 1]) && isequal(hours(h), [0; 1; 2]));
m = minutes([1 2; 3 4]).';
assert(isequal(minutes(m), [1 3; 2 4]));
d = datetime(2024, 1, 1) + days(0:2);
c = d';
assert(isdatetime(c) && isequal(size(c), [3 1]) && isequal(day(c), [1; 2; 3]));
z = datetime(1710000000 + [0 3600], 'ConvertFrom', 'posixtime', 'TimeZone', 'UTC');
assert(isequal(size(z'), [2 1]) && strcmp(z'.TimeZone, 'UTC'));
k = calmonths([1 2 3])';
assert(isequal(size(k), [3 1]));
g = categorical(["r" "s"])';
assert(iscategorical(g) && isequal(size(g), [2 1]));
a = abs(hours([-1.5 2]));
assert(isduration(a) && isequal(hours(a), [1.5 2]));
s = abs(seconds(-3));
assert(seconds(s) == 3);
e = datetime(2024, 1, 3, 6, 0, 0) - datetime(2024, 1, 1);
assert(isduration(e) && abs(hours(e) - 54) < 1e-9 && strcmp(e.Format, 'hh:mm:ss'));
v = datetime(2024, 1, 1) + hours([1 2]) - datetime(2024, 1, 1);
assert(isduration(v) && all(abs(hours(v) - [1 2]) < 1e-9));"#;

/// Zoned datetime components and arithmetic
/// (www.mathworks.com/help/matlab/ref/datetime.html "TimeZone" and
/// "Arithmetic Operations"; .../matlab_prog/datetime-arithmetic.html;
/// .../ref/datetime.hour.html; .../ref/dateshift.html; .../ref/isbetween.html).
pub(crate) const ZONED_DATETIME_FORMS: &str = r#"f = {};
t = datetime(2024, 3, 10, 1, 30, 0, 'TimeZone', 'America/New_York');
if ~(year(t) == 2024 && month(t) == 3 && day(t) == 10), f{end+1} = 'ymd'; end
if ~(hour(t) == 1 && minute(t) == 30 && second(t) == 0), f{end+1} = 'hms'; end
assert(strcmp(t.TimeZone, 'America/New_York'));
u = t + hours(1);
if ~(hour(u) == 3 && minute(u) == 30 && strcmp(u.TimeZone, 'America/New_York')), f{end+1} = sprintf('spring forward %g:%g', hour(u), minute(u)); end
c = t + caldays(1);
if ~(day(c) == 11 && hour(c) == 1 && minute(c) == 30), f{end+1} = 'caldays keeps the clock'; end
q = caldays(1) + t;
if ~(day(q) == 11 && hour(q) == 1 && strcmp(q.TimeZone, 'America/New_York')), f{end+1} = 'calendarDuration plus datetime'; end
if ~(abs(hours(c - t) - 23) < 1e-9), f{end+1} = 'elapsed across the transition'; end
e = u - t;
if ~(isduration(e) && abs(hours(e) - 1) < 1e-9), f{end+1} = 'zoned difference'; end
v = hours(2) + t;
if ~(hour(v) == 4 && minute(v) == 30), f{end+1} = 'duration plus datetime'; end
w = t - minutes(30);
if ~(hour(w) == 1 && minute(w) == 0), f{end+1} = sprintf('minus duration %g:%g', hour(w), minute(w)); end
if ~(hour(t + 1) == 2 && day(t + 1) == 11), f{end+1} = sprintf('numeric days %g %g', hour(t + 1), day(t + 1)); end
m = t + calmonths(1);
if ~(month(m) == 4 && day(m) == 10 && hour(m) == 1), f{end+1} = 'calmonths'; end
g = datetime(2024, 3, 10, 2, 30, 0, 'TimeZone', 'America/New_York');
if ~(hour(g) == 3 && minute(g) == 30), f{end+1} = sprintf('gap moves forward %g:%g', hour(g), minute(g)); end
z = datetime(t, 'TimeZone', 'UTC');
if ~(hour(z) == 6 && z == t && strcmp(z.TimeZone, 'UTC')), f{end+1} = 'rezone keeps the instant'; end
k = datetime(t);
if ~(k == t && strcmp(k.TimeZone, 'America/New_York')), f{end+1} = 'copy'; end
n = datetime(t, 'TimeZone', '');
if ~(ischar(n.TimeZone) && isequal(size(n.TimeZone), [0 0]) && hour(n) == 1 && minute(n) == 30), f{end+1} = 'drop zone keeps the clock'; end
if ~(ischar(t.TimeZone) && isempty(datetime(2024, 1, 1).TimeZone) && ischar(datetime(2024, 1, 1).TimeZone)), f{end+1} = 'TimeZone is char'; end
p = datetime(2024, 1, 1, 0, 0, 12.5, 'TimeZone', 'Europe/Paris');
if ~(abs(second(p) - 12.5) < 1e-4), f{end+1} = 'fractional second'; end
ns = datetime(1710000040.123456789, 'ConvertFrom', 'posixtime', 'TimeZone', 'UTC') + seconds(1e-9 * [0 1]);
if ~(abs(second(ns(1)) - 40.123456789) < 2e-7 && second(ns(2)) > second(ns(1))), f{end+1} = sprintf('nanosecond second %.9f', second(ns(1))); end
if ~(abs(second(datetime(2024, 1, 1, 0, 0, 59.999999, 'TimeZone', 'UTC')) - 59.999999) < 1e-9), f{end+1} = 'microsecond second'; end
if ~(weekday(t) == 1), f{end+1} = 'weekday'; end
if ~(isequal(datevec(t), [2024 3 10 1 30 0])), f{end+1} = 'datevec'; end
if ~(abs(datenum(t) - datenum(2024, 3, 10, 1, 30, 0)) < 1e-9), f{end+1} = 'datenum'; end
a = datetime([2024 2024], [1 7], [15 15], 'TimeZone', 'Europe/London');
if ~(isequal(size(a), [1 2]) && isequal(hour(a), [0 0])), f{end+1} = 'array components'; end
if ~(abs(hours(a(2) - a(1)) - (182 * 24 - 1)) < 1e-9), f{end+1} = 'array elapsed'; end
ft = datetime({'2024-03-10 01:30'}, 'InputFormat', 'yyyy-MM-dd HH:mm', 'TimeZone', 'America/New_York');
if ~(ft == t), f{end+1} = 'text input'; end
d = dateshift(u, 'start', 'day');
if ~(hour(d) == 0 && day(d) == 10 && strcmp(d.TimeZone, 'America/New_York')), f{end+1} = 'dateshift'; end
if ~(isbetween(u, t, t + hours(2)) && ~isbetween(t - hours(1), t, u)), f{end+1} = 'isbetween'; end
assert(isempty(f), strjoin(f, ', '));
try
    t - datetime(2024, 1, 1);
    error('expected zoned minus unzoned to fail');
catch err
    assert(contains(err.message, 'time zone'), err.message);
end"#;

/// grouptransform: every documented form (www.mathworks.com/help/matlab/ref/grouptransform.html):
/// the six named methods, function handles (scalar broadcast and one row per
/// observation), ReplaceValues, [B,BG], several grouping vectors, numeric bin
/// counts and edges with IncludedEdge, datetime unit and calendar bins, scalar
/// duration and calendarDuration widths, duration edges, tables (datavars) and
/// timetables. Rows with a missing grouping value form one group.
pub(crate) const GROUPTRANSFORM_FORMS: &str = r#"f = {};
A = [1; 2; 3; 10; 20; 30]; g = [1; 1; 1; 2; 2; 2];
if ~isequal(grouptransform(A, g, 'meancenter'), [-1; 0; 1; -10; 0; 10]), f{end+1} = 'meancenter'; end
if ~(max(abs(grouptransform(A, g, 'zscore') - [-1; 0; 1; -1; 0; 1])) < 1e-12), f{end+1} = 'zscore'; end
if ~(max(abs(grouptransform(A, g, "norm") - [A(1:3) / norm(A(1:3)); A(4:6) / norm(A(4:6))])) < 1e-12), f{end+1} = 'norm'; end
if ~(max(abs(grouptransform(A, g, 'rescale') - [0; 0.5; 1; 0; 0.5; 1])) < 1e-12), f{end+1} = 'rescale'; end
M = [1; NaN; 3; 10; NaN; 30];
if ~isequal(grouptransform(M, g, 'meanfill'), [1; 2; 3; 10; 20; 30]), f{end+1} = 'meanfill'; end
if ~isequal(grouptransform(M, g, 'linearfill'), [1; 2; 3; 10; 20; 30]), f{end+1} = 'linearfill'; end
if ~isequal(grouptransform(A, g, @max), [3; 3; 3; 30; 30; 30]), f{end+1} = 'scalar broadcast'; end
if ~isequal(grouptransform(A, g, @(x) x - min(x)), [0; 1; 2; 0; 10; 20]), f{end+1} = 'row per observation'; end
gi = [2; 1; 2; 1; 2; 1];
if ~isequal(grouptransform(A, gi, @(x) x - x(1)), [0; 0; 2; 8; 19; 28]), f{end+1} = 'source row order'; end
B = grouptransform(A, g, 'meancenter', 'ReplaceValues', false);
if ~isequal(B, [A, [-1; 0; 1; -10; 0; 10]]), f{end+1} = 'ReplaceValues false'; end
C = grouptransform([A, 2 * A], g, 'meancenter');
if ~isequal(C, [-1 -2; 0 0; 1 2; -10 -20; 0 0; 10 20]), f{end+1} = 'matrix data'; end
[B, BG] = grouptransform(A, g, 'meancenter');
if ~isequal(BG, g), f{end+1} = 'BG one vector'; end
h = [1; 2; 1; 2; 1; 2];
[B, BG] = grouptransform(A, [g, h], @sum);
if ~(iscell(BG) && numel(BG) == 2 && isequal(BG{2}, h) && isequal(B, [4; 2; 4; 40; 20; 40])), f{end+1} = 'BG several vectors'; end
[B, BG] = grouptransform([1; 2; 3; 4], [1; 2; 6; 7], 2, 'meancenter');
if ~isequal(B, [-0.5; 0.5; -0.5; 0.5]), f{end+1} = sprintf('bin count %s', mat2str(B')); end
if ~isequal(grouptransform([1; 2; 3; 4], [0; 5; 10; 15], [0 5 10 15], @numel), [1; 1; 2; 2]), f{end+1} = 'edges left'; end
if ~isequal(grouptransform([1; 2; 3; 4], [0; 5; 10; 15], [0 5 10 15], @numel, 'IncludedEdge', 'right'), [2; 2; 1; 1]), f{end+1} = 'edges right'; end
if ~isequal(grouptransform([1; 2; 3; 4], [1; NaN; 1; NaN], 'meancenter'), [-1; -1; 1; 1]), f{end+1} = 'missing group'; end
if ~isequal(grouptransform([1; 2; 3; 4], categorical(["a"; "b"; missing; missing]), @numel), [1; 1; 2; 2]), f{end+1} = 'undefined group'; end
T = table([1; 1; 2; 2], [1; 3; 10; 30], [2; 4; 6; 8], 'VariableNames', {'g', 'x', 'y'});
G = grouptransform(T, 'g', 'meancenter');
if ~(istable(G) && isequal(G.g, T.g) && isequal(G.x, [-1; 1; -10; 10]) && isequal(G.y, [-1; 1; -1; 1])), f{end+1} = 'table'; end
G = grouptransform(T, 'g', 'meancenter', 'x');
if ~(isequal(G.y, T.y) && isequal(G.x, [-1; 1; -10; 10])), f{end+1} = 'datavars'; end
G = grouptransform(T, "g", "meancenter", ReplaceValues=false);
if ~(width(G) == 5 && isequal(G.meancenter_x, [-1; 1; -10; 10]) && isequal(G.x, T.x)), f{end+1} = 'table append'; end
TT = timetable(datetime(2024, 1, 1) + days(0:3)', [1; 1; 2; 2], [1; 3; 10; 30], 'VariableNames', {'g', 'x'});
G = grouptransform(TT, 'g', 'meancenter');
if ~(istimetable(G) && isequal(G.x, [-1; 1; -10; 10]) && isequal(G.Properties.RowTimes, TT.Properties.RowTimes)), f{end+1} = 'timetable'; end
T2 = table(datetime(2024, 1, 1) + hours([0; 1; 25; 26]), [1; 3; 10; 30], 'VariableNames', {'t', 'x'});
G = grouptransform(T2, 't', 'day', 'meancenter');
if ~(isequal(G.x, [-1; 1; -10; 10]) && any(strcmp(G.Properties.VariableNames, 'day_t'))), f{end+1} = 'day bins'; end
G = grouptransform(T2, 't', 'dayname', 'meancenter');
if ~(isequal(G.x, [-1; 1; -10; 10]) && isequal(string(G.dayname_t), ["Monday"; "Monday"; "Tuesday"; "Tuesday"])), f{end+1} = 'dayname'; end
G = grouptransform(T2, 't', hours(12), 'meancenter');
if ~(isequal(G.x, [-1; 1; -10; 10]) && any(strcmp(G.Properties.VariableNames, 'disc_t'))), f{end+1} = 'duration width'; end
[B, BG] = grouptransform([1; 3; 10; 30], hours([0; 1; 25; 26]), hours([0 12 24 36]), 'meancenter');
if ~(isequal(B, [-1; 1; -10; 10]) && iscategorical(BG)), f{end+1} = 'duration edges'; end
if ~isequal(grouptransform([1; 3; 10; 30], hours([0; 1; 25; 26]), 'day', 'meancenter'), [-1; 1; -10; 10]), f{end+1} = 'duration day unit'; end
if ~isequal(grouptransform([1; 3; 10; 30], hours([0; 1; 25; 26]), hours(24), 'meancenter'), [-1; 1; -10; 10]), f{end+1} = 'duration width on durations'; end
assert(isempty(f), strjoin(f, ', '));
try
    grouptransform(A, g, 'nosuchmethod');
    error('expected an unknown method to fail');
catch err
    assert(contains(err.message, 'grouptransform'), err.message);
end
try
    grouptransform(A, g, @(x) x(1:2));
    error('expected a wrong-height result to fail');
catch err
    assert(contains(err.message, 'one row'), err.message);
end"#;

/// nominal: the page's first example, labels, eq against text and cellstr
/// (www.mathworks.com/help/stats/nominal.html). The remaining documented
/// forms (mergelevels, ismember, edges, levels and the other object
/// functions) are open; see design-coord/073/lanes/data.md round 8.
pub(crate) const NOMINAL_FORMS: &str = r#"f = {};
X = {'r' 'b' 'g'; 'g' 'r' 'b'; 'b' 'r' 'g'};
labels = {'blue', 'green', 'red'};
colors = nominal(X, labels);
if ~(strcmp(class(colors), 'nominal') && isequal(size(colors), [3 3])), f{end+1} = 'class and size'; end
if ~isequal(cellstr(colors(:, 1))', {'red' 'green' 'blue'}), f{end+1} = sprintf('labels %s', strjoin(cellstr(colors(:))', ',')); end
if ~isequal(colors == 'red', logical([1 0 0; 0 1 0; 0 1 0])), f{end+1} = 'eq'; end
assert(isempty(f), strjoin(f, ', '));"#;

/// parquetwrite: every name-value option and the documented type mappings,
/// including row names, LIST cells, nested tables and timetables, zoned and
/// unzoned datetimes, durations and categoricals
/// (www.mathworks.com/help/matlab/ref/parquetwrite.html and
/// .../import_export/datatype-mappings-matlab-parquet.html). Runs natively and
/// in the browser against the shared filesystem; each file must carry the
/// Parquet magic at both ends.
pub(crate) const PARQUETWRITE_FORMS: &str = r#"d = '@DIR@';
T = table([1; 2; 3], ["a"; "b"; missing], datetime(2024, 1, 1) + days(0:2)', hours([1; 2; NaN]), categorical(["x"; "y"; "x"]), int16([1; -2; 3]), ...
    'VariableNames', {'n', 's', 't', 'h', 'c', 'i'}, 'RowNames', {'r1', 'r2', 'r3'});
T.list = {[1 2]; []; 3};
T.words = {["p" "q"]; string(missing); "z"};
T.inner = table([4; 5; 6], 'VariableNames', {'q'});
T.when = timetable(hours([1; 2; 3]), [7; 8; 9]);
files = {};
files{end+1} = fullfile(d, 'forms_default.parquet');
parquetwrite(files{end}, T);
files{end+1} = fullfile(d, 'forms_options.parquet');
parquetwrite(files{end}, T, 'VariableCompression', 'brotli', 'VariableEncoding', 'plain', 'RowGroupHeights', 2, 'Version', '1.0');
files{end+1} = fullfile(d, 'forms_names.parquet');
parquetwrite(files{end}, T, VariableNames=["N" "S" "T" "H" "C" "I" "L" "W" "In" "Wh"], RowGroupHeights=[1 2], ...
    VariableCompression=["gzip" "uncompressed" "snappy" "gzip" "snappy" "snappy" "snappy" "snappy" "snappy" "snappy"]);
TT = timetable(datetime(2024, 3, 10, 'TimeZone', 'America/New_York') + hours(0:2)', [1; 2; 3]);
files{end+1} = fullfile(d, 'forms_timetable.parquet');
parquetwrite(files{end}, TT, 'VariableEncoding', 'dictionary');
for k = 1:numel(files)
    fid = fopen(files{k}, 'r');
    b = fread(fid, Inf, 'uint8=>char')';
    fclose(fid);
    assert(numel(b) > 8 && strcmp(b(1:4), 'PAR1') && strcmp(b(end-3:end), 'PAR1'), files{k});
end
try
    parquetwrite(fullfile(d, 'bad.parquet'), T, 'RowGroupHeights', [1 1]);
    error('expected RowGroupHeights that do not sum to the height to fail');
catch err
    assert(contains(err.message, 'RowGroupHeights'), err.message);
end"#;

/// parquetwrite row names and flat columns read back through parquetread
/// (native only: parquetread decodes in native hosts).
pub(crate) const PARQUETWRITE_READBACK: &str = r#"d = '@DIR@';
T = table([1; 2], ["a"; "b"], 'VariableNames', {'n', 's'}, 'RowNames', {'r1', 'r2'});
f = fullfile(d, 'rows.parquet');
parquetwrite(f, T);
R = parquetread(f);
names = string(R.Properties.VariableNames);
assert(numel(names) == 3 && startsWith(names(1), "Row") && isequal(names(2:3), ["n" "s"]), strjoin(names, ","));
assert(isequal(string(R.(char(names(1)))), ["r1"; "r2"]) && isequal(R.n, [1; 2]));"#;
