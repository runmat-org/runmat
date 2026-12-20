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
assert(isequal(P.Properties.RowNames, {'r1'; 'r2'; 'Row3'; 'Row4'}));
Q = paddata(T, 4, Side="both");
assert(isequal(Q.Properties.RowNames, {'Row1'; 'r1'; 'r2'; 'Row4'}));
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
[namesCount, labels] = histcounts(c, ["B" "A"]);
assert(isequal(namesCount,[1 2]) && isequal(labels,{'B','A'}));
[peak,frequency,ties] = mode(c);
assert(peak=="A" && frequency==2 && iscategorical(ties{1}) && ties{1}=="A");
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
assert(isequal(string(timetable(num, 'RowTimes', t).Properties.VariableNames), "num"));
% VariableNames and DimensionNames read as cell arrays of character vectors (table.html "Properties").
S = table([7; 8], [1; 2], 'VariableNames', ["a" "b"]);
names = S.Properties.VariableNames;
assert(iscellstr(names) && isequal(names, {'a', 'b'}) && strcmp(names{2}, 'b'));
dims = S.Properties.DimensionNames;
assert(iscellstr(dims) && isequal(dims, {'Row', 'Variables'}), sprintf('%s ', class(dims), string(dims)));
assert(iscellstr(TT.Properties.VariableNames) && strcmp(TT.Properties.VariableNames{1}, 'num'));
assert(iscellstr(TT.Properties.DimensionNames) && numel(TT.Properties.DimensionNames) == 2);"#;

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
assert(isequal(hours(cumsum([h h]*2)), [0 0; 2 2; 6 6]));
assert(abs(hours(mean(h/2)) - 0.5) < 1e-12 && nnz(h) == 2);
assert(isequal(size(reshape(repmat(h, 2, 1), 2, 3)), [2 3]));
m = minutes([1 2; 3 4]).';
assert(isequal(minutes(m), [1 3; 2 4]));
d = datetime(2024, 1, 1) + days(0:2);
[peak,freq,ties]=mode(d([2 1 2 1]));
assert(peak==d(1) && freq==2 && isequal(ties{1}(:),d(1:2)'));
[filled,mask]=fillmissing([d(1) NaT d(3)],'previous');
assert(isequal(filled,d([1 1 3])) && isequal(mask,[false true false]));
[counts,edges,idx]=histcounts(d,d);
assert(isequal(counts,[1 2]) && isequal(edges,d) && isequal(idx,[1 2 2]));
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
[latest, idx] = max(ns);
assert(idx == 2 && latest == ns(2) && isequal(size(unique(ns)), [1 2]));
fold = datetime([1730611800 1730615400], 'ConvertFrom', 'posixtime', 'TimeZone', 'America/New_York');
assert(isequal(posixtime(flip(fold)), [1730615400 1730611800]));
assert(posixtime(mean(fold)) == 1730613600);
assert(isequal(cellstr(fold, 'HH:mm'), {'01:30' '01:30'}));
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
% Relational operators return logical values (datetime.html "Comparison").
a = datetime(2024, 1, 1) + days(0:2); b = datetime(2024, 1, 2);
if ~(islogical(a >= b) && isequal(a >= b, [false true true]) && islogical(a > b) && islogical(a < b) && islogical(a <= b) && islogical(a == b) && islogical(a ~= b)), f{end+1} = 'unzoned comparison class'; end
if ~(islogical(b >= b) && isscalar(b >= b) && (b >= b)), f{end+1} = 'scalar comparison class'; end
if ~(islogical(t >= t) && islogical((t + hours([0 1])) < t) && isequal((t + hours([0 1])) > t, [false true])), f{end+1} = 'zoned comparison class'; end
if ~(islogical(calmonths(1) == calmonths(1)) && isequal(calmonths([1 2]) ~= calmonths(1), [false true])), f{end+1} = 'calendarDuration comparison class'; end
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
% calendarDuration widths: calendar months on datetimes, days and time on durations.
if ~isequal(grouptransform([1; 3; 10; 30], datetime(2024, 1, 15) + calmonths(0:3)', calmonths(2), 'meancenter'), [-1; 1; -10; 10]), f{end+1} = 'calendarDuration width'; end
if ~isequal(grouptransform([1; 3; 10; 30], hours([0; 1; 25; 26]), caldays(1), 'meancenter'), [-1; 1; -10; 10]), f{end+1} = 'calendarDuration width on durations'; end
% Widths on zoned datetimes: a duration is elapsed time; caldays(1) follows the zone's clock (23 hours on 10 March 2024).
z = datetime(2024, 3, 10, 0, 0, 0, 'TimeZone', 'America/New_York') + hours([0; 1; 3; 4]);
if ~isequal(grouptransform([1; 3; 10; 30], z, hours(2), 'meancenter'), [-1; 1; -10; 10]), f{end+1} = 'zoned duration width'; end
z = datetime(2024, 3, 9, 12, 0, 0, 'TimeZone', 'America/New_York') + hours([0; 1; 23.5; 25]);
if ~isequal(grouptransform([1; 3; 10; 30], z, caldays(1), 'meancenter'), [-1; 1; -10; 10]), f{end+1} = 'zoned calendarDuration width'; end
% Named-zone hour bins are elapsed hours: the repeated fall hour forms two bins, the skipped spring hour none.
z = datetime(2024, 11, 3, 0, 30, 0, 'TimeZone', 'America/New_York') + hours([0; 1; 2]);
[B, BG] = grouptransform([1; 3; 10], z, 'hour', @(x) x * 0 + numel(x));
if ~(isequal(B, [1; 1; 1]) && numel(unique(string(BG))) == 3), f{end+1} = sprintf('fall hour bins %s', strjoin(string(BG)', '|')); end
z = datetime(2024, 3, 10, 1, 30, 0, 'TimeZone', 'America/New_York') + hours([0; 0.25; 1]);
if ~isequal(grouptransform([1; 3; 10], z, 'hour', @(x) x * 0 + numel(x)), [2; 2; 1]), f{end+1} = 'spring hour bins'; end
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

/// nominal: every example on the nominal and mergelevels pages and the
/// documented object functions, construction forms (labels, levels, edges),
/// comparison, isequal, concatenation, assignment and grp2idx
/// (www.mathworks.com/help/stats/nominal.html,
/// www.mathworks.com/help/stats/nominal.mergelevels.html).
pub(crate) const NOMINAL_FORMS: &str = r#"f = {};
X = {'r' 'b' 'g'; 'g' 'r' 'b'; 'b' 'r' 'g'};
labels = {'blue', 'green', 'red'};
colors = nominal(X, labels);
if ~(strcmp(class(colors), 'nominal') && isequal(size(colors), [3 3])), f{end+1} = 'class and size'; end
if ~isequal(cellstr(colors), {'red' 'blue' 'green'; 'green' 'red' 'blue'; 'blue' 'red' 'green'}), c = cellstr(colors); f{end+1} = sprintf('labels %s %s %s', class(c), mat2str(size(c)), strjoin(c(:)', ',')); end
if ~isequal(colors == 'red', logical([1 0 0; 0 1 0; 0 1 0])), f{end+1} = 'eq'; end
if ~isequal(ismember(colors, {'red', 'blue'}), logical([1 1 0; 0 1 1; 1 1 0])), f{end+1} = 'ismember cellstr'; end
if ~isequal(ismember(colors, "green"), logical([0 0 1; 1 0 0; 0 0 1])), f{end+1} = 'ismember string'; end
L = getlevels(colors);
if ~(isa(L, 'nominal') && isequal(size(L), [1 3]) && isequal(cellstr(L), labels)), f{end+1} = 'getlevels'; end
if ~isequal(getlabels(colors), labels), f{end+1} = 'getlabels'; end
if ~isequal(levelcounts(colors), [1 1 1; 1 0 2; 1 2 0]), f{end+1} = 'levelcounts columns'; end
if ~isequal(levelcounts(colors, 2), ones(3)), f{end+1} = 'levelcounts dim 2'; end
if ~isequal(double(colors), [3 1 2; 2 3 1; 1 3 2]), f{end+1} = 'double codes'; end
% Merge levels (nominal.mergelevels.html).
merged = mergelevels(colors, {'red', 'blue'}, 'purple');
if ~isequal(cellstr(merged), {'purple' 'purple' 'green'; 'green' 'purple' 'purple'; 'purple' 'purple' 'green'}), f{end+1} = 'mergelevels values'; end
M = getlevels(merged);
if ~(isequal(size(M), [1 2]) && isequal(cellstr(M), {'purple', 'green'})), f{end+1} = 'mergelevels levels'; end
if ~isequal(levelcounts(merged), [2 3 1; 1 0 2]), f{end+1} = 'mergelevels counts'; end
text = evalc('summary(merged)');
if ~(contains(text, 'purple') && contains(text, 'green')), f{end+1} = sprintf('summary %s', text); end
if ~isequal(getlabels(mergelevels(colors, {'red', 'blue'})), {'red', 'green'}), f{end+1} = 'mergelevels default label'; end
if ~isequal(getlabels(mergelevels(colors, ["green" "red"], "warm")), {'blue', 'warm'}), f{end+1} = 'mergelevels string'; end
% Integer data with duplicate labels.
B = nominal([4 1; 4 2; 1 3; 4 4; 3 4], {'odd', 'even', 'odd', 'even'});
if ~isequal(cellstr(B), {'even' 'odd'; 'even' 'even'; 'odd' 'odd'; 'even' 'even'; 'odd' 'even'}), f{end+1} = 'duplicate labels'; end
if ~isequal(getlabels(B), {'odd', 'even'}), f{end+1} = 'duplicate label levels'; end
% Levels and edges forms.
A = nominal([3 1 7], {'low', 'high', 'unused'}, [1 3 5]);
if ~(isequal(getlabels(A), {'low', 'high', 'unused'}) && isequal(isundefined(A), [false false true])), f{end+1} = 'levels form'; end
E = nominal([0 2 5 9 10 11 -1], {'lo', 'hi'}, [], [0 5 10]);
if ~isequal(cellstr(E), {'lo' 'lo' 'hi' 'hi' 'hi' '<undefined>' '<undefined>'}), f{end+1} = sprintf('edges %s', strjoin(cellstr(E), ',')); end
% Level edits.
added = addlevels(colors, {'cyan'});
if ~(isequal(getlabels(added), {'blue', 'green', 'red', 'cyan'}) && isequal(levelcounts(added(:)), [3; 3; 3; 0])), f{end+1} = 'addlevels'; end
dropped = droplevels(colors, {'green'});
if ~(isequal(getlabels(dropped), {'blue', 'red'}) && isequal(isundefined(dropped), colors == 'green')), f{end+1} = 'droplevels'; end
reordered = reorderlevels(colors, {'red', 'green', 'blue'});
if ~(isequal(getlabels(reordered), {'red', 'green', 'blue'}) && isequal(double(reordered), [1 3 2; 2 1 3; 3 1 2]) && isequal(cellstr(reordered), cellstr(colors))), f{end+1} = 'reorderlevels'; end
relabelled = setlabels(colors, {'B', 'G', 'R'});
if ~isequal(cellstr(relabelled(1, :)), {'R' 'B' 'G'}), f{end+1} = 'setlabels'; end
if ~isequal(islevel({'red', 'cyan'}, colors), [true false]), f{end+1} = 'islevel'; end
% isequal, concatenation, assignment and grouping.
if ~isequal(colors, nominal(X, labels)), f{end+1} = 'isequal same'; end
if isequal(colors, merged), f{end+1} = 'isequal different'; end
row = [colors(1, :) colors(2, :)];
if ~(isa(row, 'nominal') && isequal(size(row), [1 6]) && isequal(cellstr(row), {'red' 'blue' 'green' 'green' 'red' 'blue'})), f{end+1} = 'horzcat'; end
both = [colors; colors];
if ~(isa(both, 'nominal') && isequal(size(both), [6 3])), f{end+1} = 'vertcat'; end
changed = colors;
changed(1, 1) = 'green';
changed(3, :) = {'red'};
if ~isequal(cellstr(changed), {'green' 'blue' 'green'; 'green' 'red' 'blue'; 'red' 'red' 'red'}), f{end+1} = 'assignment'; end
[g, gn] = grp2idx(colors(:));
if ~(isequal(g, [3; 2; 1; 1; 3; 3; 2; 1; 2]) && isequal(gn, {'blue'; 'green'; 'red'})), f{end+1} = 'grp2idx'; end
assert(isempty(f), strjoin(f, ', '));"#;

/// categorical paren indexing, assignment, deletion and `categories`
/// (www.mathworks.com/help/matlab/ref/categorical.html,
/// .../matlab_prog/add-and-remove-categories.html,
/// .../ref/categorical.categories.html).
pub(crate) const CATEGORICAL_INDEXING_FORMS: &str = r#"f = {};
A = categorical({'red' 'blue' 'red' 'green'});
if ~isequal(categories(A), {'blue'; 'green'; 'red'}), f{end+1} = 'categories'; end
B = A([2 4]);
if ~(isa(B, 'categorical') && isequal(size(B), [1 2]) && isequal(cellstr(B), {'blue' 'green'}) && isequal(categories(B), categories(A))), f{end+1} = 'select'; end
if ~isequal(cellstr(A(end)), {'green'}), f{end+1} = 'end'; end
if ~isequal(cellstr(A(logical([1 0 1 0]))), {'red' 'red'}), f{end+1} = 'logical select'; end
if ~(isequal(size(A(:)), [4 1]) && isequal(cellstr(A(2:end)), {'blue' 'red' 'green'})), f{end+1} = 'colon and range'; end
c = categorical({'x'; 'y'});
if ~isequal(cellstr(c(2)), {'y'}), f{end+1} = 'column linear'; end
if ~(isequal(c, categorical({'x'; 'y'})) && ~isequal(c, categorical({'y'; 'x'}))), f{end+1} = 'isequal'; end
txt = evalc('disp(c)');
if ~(contains(txt, 'x') && contains(txt, 'y') && ~contains(txt, 'props')), f{end+1} = sprintf('display %s', txt); end
txt = evalc('c');
if contains(txt, 'props'), f{end+1} = sprintf('variable display %s', txt); end
A(2) = 'green';
if ~(isequal(cellstr(A), {'red' 'green' 'red' 'green'}) && isequal(categories(A), {'blue'; 'green'; 'red'})), f{end+1} = 'assign existing'; end
A(1) = "purple";
if ~(isequal(cellstr(A), {'purple' 'green' 'red' 'green'}) && isequal(categories(A), {'blue'; 'green'; 'red'; 'purple'})), f{end+1} = 'assign new category'; end
A([3 4]) = {'cyan', 'blue'};
if ~(isequal(cellstr(A), {'purple' 'green' 'cyan' 'blue'}) && isequal(categories(A), {'blue'; 'green'; 'red'; 'purple'; 'cyan'})), f{end+1} = 'assign cellstr'; end
A(2) = '';
if ~isequal(ismissing(A), [false true false false]), f{end+1} = 'assign undefined'; end
A(6) = 'red';
if ~(isequal(size(A), [1 6]) && isequal(ismissing(A), [false true false false true false])), f{end+1} = 'growth'; end
A([2 5]) = [];
if ~(isequal(cellstr(A), {'purple' 'cyan' 'blue' 'red'}) && numel(categories(A)) == 5), f{end+1} = 'delete'; end
C = categorical({'x' 'y'});
A(1:2) = C;
if ~(isequal(cellstr(A), {'x' 'y' 'blue' 'red'}) && isequal(categories(A), {'blue'; 'green'; 'red'; 'purple'; 'cyan'; 'x'; 'y'})), f{end+1} = 'assign categorical'; end
M = categorical([1 2; 3 1], [1 2 3], {'lo', 'mid', 'hi'});
M(2, :) = 'mid';
if ~isequal(cellstr(M), {'lo' 'mid'; 'mid' 'mid'}), f{end+1} = 'matrix row'; end
P = categorical({'a' 'b'}, {'a' 'b'}, 'Protected', true);
P(1) = 'b';
if ~isequal(cellstr(P), {'b' 'b'}), f{end+1} = 'protected existing'; end
try
    P(2) = 'c';
    f{end+1} = 'protected new category accepted';
catch
end
O = categorical({'lo' 'hi'}, {'lo' 'hi'}, 'Ordinal', true);
O(1) = 'hi';
if ~(isordinal(O) && isequal(cellstr(O), {'hi' 'hi'})), f{end+1} = 'ordinal existing'; end
try
    O(1) = 'mid';
    f{end+1} = 'ordinal new category accepted';
catch
end
try
    A(1) = 5;
    f{end+1} = 'numeric value accepted';
catch
end
E = categorical({});
if ~(iscell(categories(E)) && isequal(size(categories(E)), [0 1])), f{end+1} = 'empty categories'; end
assert(isempty(f), strjoin(f, ', '));"#;

/// Timetable dimension names follow the row-times input or variable
/// (www.mathworks.com/help/matlab/ref/timetable.html, table2timetable.html,
/// timetable2table.html).
pub(crate) const TIMETABLE_DIMENSION_FORMS: &str = r#"MeasurementTime = datetime(2024, 1, 1) + hours(0:2)';
Temp = [37.3; 39.1; 42.3];
TT = timetable(MeasurementTime, Temp);
assert(isequal(TT.Properties.DimensionNames, {'MeasurementTime', 'Variables'}), strjoin(TT.Properties.DimensionNames, ','));
assert(isequal(TT.MeasurementTime, MeasurementTime));
S = TT(2:3, :);
assert(isequal(S.Properties.DimensionNames{1}, 'MeasurementTime'));
T = timetable2table(TT);
assert(isequal(T.Properties.VariableNames, {'MeasurementTime', 'Temp'}));
R = table2timetable(T);
assert(isequal(R.Properties.DimensionNames{1}, 'MeasurementTime'));
N = timetable(Temp, 'RowTimes', MeasurementTime);
assert(isequal(N.Properties.DimensionNames{1}, 'Time'));
G = timetable(Temp, 'SampleRate', 1);
assert(isequal(G.Properties.DimensionNames{1}, 'Time'));
E = timetable(datetime(2024, 1, 1) + hours(0:2)', Temp);
assert(isequal(E.Properties.DimensionNames{1}, 'Time'));"#;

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
assert(isequal(string(R.(char(names(1)))), ["r1"; "r2"]) && isequal(R.n, [1; 2]));
% LIST and nested STRUCT columns that parquetwrite produced read back
% (datatype-mappings-matlab-parquet.html): a list row is a column vector,
% null items are NaN or missing, nested tables and timetables are tables.
T = table([1; 2; 3], 'VariableNames', {'n'});
T.list = {[1 2]; []; [3 NaN]};
T.flags = {[true false]; true; false};
T.words = {["p" "q"]; string(missing); "z"};
T.deep = {{[1 2], 5}; {}; {3}};
T.inner = table([4; 5; 6], {[1 2]; 3; []}, 'VariableNames', {'q', 'l'});
T.inner.sub = table(categorical(["u"; "v"; "u"]), 'VariableNames', {'k'});
T.when = timetable(hours([1; 2; 3]), [7; 8; 9]);
f = fullfile(d, 'nested.parquet');
parquetwrite(f, T);
R = parquetread(f);
assert(iscell(R.list) && isequal(R.list{1}, [1; 2]) && isempty(R.list{2}) && isequal(isnan(R.list{3}), [false; true]) && R.list{3}(1) == 3, 'numeric LIST');
assert(isequal(R.flags{1}, [true; false]) && islogical(R.flags{2}) && R.flags{2}, 'logical LIST');
assert(isequal(R.words{1}, ["p"; "q"]) && ismissing(R.words{2}) && R.words{3} == "z", 'string LIST');
assert(iscell(R.deep{1}) && isequal(R.deep{1}{1}, [1; 2]) && isequal(R.deep{1}{2}, 5) && isempty(R.deep{2}) && isequal(R.deep{3}{1}, 3), 'nested LIST');
assert(istable(R.inner) && isequal(R.inner.q, [4; 5; 6]) && isequal(R.inner.l{1}, [1; 2]), 'STRUCT with LIST');
assert(istable(R.inner.sub) && isequal(cellstr(R.inner.sub.k), {'u'; 'v'; 'u'}), 'deep STRUCT');
W = R.when;
names = W.Properties.VariableNames;
assert(istable(W) && numel(names) == 2 && isequal(W.(names{2}), [7; 8; 9]), sprintf('timetable STRUCT %s', strjoin(names, ',')));"#;

/// Null assignment (deletion) across array classes: Removing Rows or Columns
/// from a Matrix (www.mathworks.com/help/matlab/math/removing-rows-or-columns-from-a-matrix.html)
/// and Delete Elements in Array Indexing
/// (www.mathworks.com/help/matlab/math/array-indexing.html).
pub(crate) const MATRIX_DELETION_FORMS: &str = r#"f = {};
A = magic(4);
B = A; B(:,2) = [];
if ~isequal(B, A(:,[1 3 4])), f{end+1} = 'column'; end
B = A; B(2,:) = [];
if ~isequal(B, A([1 3 4],:)), f{end+1} = 'row'; end
B = A; B(:,[1 1 4]) = [];
if ~isequal(B, A(:,[2 3])), f{end+1} = 'repeated columns'; end
B = A; B(1:end, 3) = [];
if ~isequal(B, A(:,[1 2 4])), f{end+1} = 'full range acts as colon'; end
B = A; B(logical([1 0 1 0]), :) = [];
if ~isequal(B, A([2 4],:)), f{end+1} = 'logical rows'; end
B = A; B([1 6 11]) = [];
keep = setdiff(1:16, [1 6 11]);
if ~(isequal(size(B), [1 13]) && isequal(B, A(keep))), f{end+1} = 'linear deletion reshapes to a row'; end
B = A; B(A > 10) = [];
if ~isequal(B, A(A <= 10).'), f{end+1} = 'logical mask'; end
B = A; B(:,:) = [];
if ~isequal(size(B), [0 0]), f{end+1} = sprintf('all colon %s', mat2str(size(B))); end
B = A; B(:) = [];
if ~isequal(size(B), [0 0]), f{end+1} = 'linear colon'; end
x = 1:3; x([1 2 3]) = [];
if ~isequal(size(x), [1 0]), f{end+1} = sprintf('emptied row %s', mat2str(size(x))); end
B = A; B(:,1:4) = [];
if ~isequal(size(B), [4 0]), f{end+1} = 'all columns'; end
B = A; B([], 2) = [];
if ~isequal(B, A), f{end+1} = 'empty selection'; end
try
    B = A; B(2,2) = [];
    f{end+1} = 'two non-colon subscripts accepted';
catch err
    if ~contains(err.message, 'A null assignment can have only one non-colon index'), f{end+1} = ['wrong error: ' err.message]; end
end
N = reshape(1:24, 2, 3, 4);
P = N; P(:,:,2) = [];
if ~(isequal(size(P), [2 3 3]) && isequal(P(:,:,2), N(:,:,3))), f{end+1} = 'page'; end
P = N; P(:,2,:) = [];
if ~(isequal(size(P), [2 2 4]) && isequal(P(:,:,4), N(:,[1 3],4))), f{end+1} = 'N-D column'; end
P = N; P(:,:,[1 4]) = [];
if ~(isequal(size(P), [2 3 2]) && isequal(P(:,:,1), N(:,:,2))), f{end+1} = 'pages'; end
P = N; P(:,2) = [];
if ~(isequal(size(P), [2 11]) && isequal(P(:,1:2), [1 5; 2 6])), f{end+1} = 'trailing subscript reshapes'; end
P = N; P(5) = [];
if ~(isequal(size(P), [1 23]) && P(5) == 6), f{end+1} = 'N-D linear'; end
x = 1:5; x(:,[2 4]) = [];
if ~isequal(x, [1 3 5]), f{end+1} = 'row vector columns'; end
x = 1:5; x(1,:) = [];
if ~isequal(size(x), [0 5]), f{end+1} = 'row vector row'; end
y = (1:3)'; y(2) = [];
if ~isequal(y, [1; 3]), f{end+1} = 'column vector'; end
Z = [1+1i 2; 3 4]; Z(:,1) = [];
if ~isequal(Z, [2; 4]), f{end+1} = 'complex'; end
I = int8(magic(3)); I(2,:) = [];
if ~(isa(I, 'int8') && isequal(I, int8([8 1 6; 4 9 2]))), f{end+1} = 'integer'; end
L = logical(eye(3)); L(:,2) = [];
if ~(islogical(L) && isequal(L, logical([1 0; 0 0; 0 1]))), f{end+1} = 'logical'; end
L = logical(eye(3)); L([1 5]) = [];
if ~(islogical(L) && isequal(size(L), [1 7])), f{end+1} = 'logical linear'; end
c = ['abc'; 'def']; c(:,2) = [];
if ~isequal(c, ['ac'; 'df']), f{end+1} = 'char column'; end
c = ['abc'; 'def']; c(1,:) = [];
if ~isequal(c, 'def'), f{end+1} = 'char row'; end
c = 'hello'; c([1 5]) = [];
if ~isequal(c, 'ell'), f{end+1} = 'char vector'; end
c = ['abc'; 'def']; c(3) = [];
if ~isequal(c, 'adecf'), f{end+1} = 'char linear'; end
C = {1 2 3; 4 5 6}; C(:,2) = [];
if ~isequal(C, {1 3; 4 6}), f{end+1} = 'cell column'; end
C = {1 2 3; 4 5 6}; C(1,:) = [];
if ~isequal(C, {4 5 6}), f{end+1} = 'cell row'; end
C = {1 2; 3 4}; C(2) = [];
if ~isequal(C, {1 2 4}), f{end+1} = 'cell linear'; end
S = ["a" "b" "c"; "d" "e" "f"]; S(:,1) = [];
if ~isequal(S, ["b" "c"; "e" "f"]), f{end+1} = 'string column'; end
S = ["a" "b" "c"; "d" "e" "f"]; S(2,:) = [];
if ~isequal(S, ["a" "b" "c"]), f{end+1} = 'string row'; end
S = ["a" "b"; "c" "d"]; S([1 4]) = [];
if ~isequal(S, ["c" "b"]), f{end+1} = 'string linear'; end
st = struct('a', {1 2 3; 4 5 6}); st(:,2) = [];
if ~(isequal(size(st), [2 2]) && isequal([st(:,2).a], [3 6])), f{end+1} = 'struct column'; end
K = categorical({'a' 'b'; 'c' 'd'}); K(:,1) = [];
if ~(isa(K, 'categorical') && isequal(cellstr(K), {'b'; 'd'})), f{end+1} = 'categorical column'; end
K = categorical({'a' 'b'; 'c' 'd'}); K(2,:) = [];
if ~isequal(cellstr(K), {'a' 'b'}), f{end+1} = 'categorical row'; end
try
    C = {1 2; 3 4}; C(1,1) = [];
    f{end+1} = 'cell two non-colon accepted';
catch err
    if ~contains(err.message, 'only one non-colon index'), f{end+1} = ['wrong cell error: ' err.message]; end
end
assert(isempty(f), strjoin(f, ', '));"#;

/// corpusLanguage (www.mathworks.com/help/textanalytics/ref/corpuslanguage.html):
/// the documented example, every input type and the four language codes. The
/// page leaves mixed-language and empty input unspecified; RunMat classifies
/// the whole corpus (the majority language wins) and rejects text that names
/// no supported language.
pub(crate) const CORPUS_LANGUAGE_FORMS: &str = r#"f = {};
str = [
    "恋の悩みで 苦しむ。"
    "空の星が輝きを増している。"];
language = corpusLanguage(str);
if ~(ischar(language) && isequal(language, 'ja')), f{end+1} = 'documented example'; end
en = "The committee published its annual report on the regional economy and the labor market.";
if ~isequal(corpusLanguage(en), 'en'), f{end+1} = 'english string'; end
if ~isequal(corpusLanguage(char(en)), 'en'), f{end+1} = 'english char'; end
de = {'Die Ergebnisse der Untersuchung sind eindeutig.', 'Die Temperatur ist über Nacht gestiegen.'};
if ~isequal(corpusLanguage(de), 'de'), f{end+1} = 'german cellstr'; end
ko = "오늘 날씨가 정말 좋습니다. 우리는 공원에 산책을 갔습니다.";
if ~isequal(corpusLanguage(ko), 'ko'), f{end+1} = 'korean'; end
mixed = [en; "The results show strong growth in manufacturing and services across every district."; "Guten Tag."];
if ~isequal(corpusLanguage(mixed), 'en'), f{end+1} = 'mixed corpus majority'; end
try
    corpusLanguage("");
    f{end+1} = 'empty text accepted';
catch err
    if ~strcmp(err.identifier, 'RunMat:corpusLanguage:InvalidInput'), f{end+1} = ['empty id ' err.identifier]; end
end
try
    corpusLanguage(42);
    f{end+1} = 'numeric accepted';
catch err
    if ~strcmp(err.identifier, 'RunMat:corpusLanguage:InvalidInput'), f{end+1} = ['numeric id ' err.identifier]; end
end
try
    corpusLanguage({'The text is English.', 5});
    f{end+1} = 'non-text cell accepted';
catch
end
assert(isempty(f), strjoin(f, ', '));"#;

/// date (www.mathworks.com/help/matlab/ref/date.html): one syntax, a 1x11
/// character vector `dd-MMM-yyyy` with an English month abbreviation; the page
/// names `string(datetime("today"))` as the equivalent text. The sample is
/// taken between two `datetime("today")` reads so a midnight crossing passes.
pub(crate) const DATE_FORMS: &str = r#"f = {};
before = string(datetime("today"));
c = date;
after = string(datetime("today"));
if ~(ischar(c) && isequal(size(c), [1 11])), f{end+1} = 'shape'; end
if isempty(regexp(c, '^\d{2}-(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{4}$', 'once')), f{end+1} = ['format ' c]; end
if ~(strcmp(c, before) || strcmp(c, after)), f{end+1} = ['not today: ' c]; end
d = datetime(c, 'InputFormat', 'dd-MMM-yyyy');
if ~(isequal(d, datetime(before)) || isequal(d, datetime(after))), f{end+1} = 'round trip'; end
try
    date(1);
    f{end+1} = 'input accepted';
catch
end
try
    [a, b] = date;
    f{end+1} = 'two outputs accepted';
catch
end
assert(isempty(f), strjoin(f, ', '));"#;

/// calendar (www.mathworks.com/help/matlab/ref/calendar.html): the 6x7 month
/// matrix for `calendar(y,m)`, a datetime, a text timestamp and a datenum
/// conversion (hours ignored), and the displayed header of the no-output form.
pub(crate) const CALENDAR_FORMS: &str = r#"f = {};
dec = [0 0 0 1 2 3 4; 5:11; 12:18; 19:25; 26:31 0; zeros(1, 7)];
c = calendar(1999, 12);
if ~(isa(c, 'double') && isequal(c, dec)), f{end+1} = 'calendar(1999,12)'; end
jan = [0 0 0 0 0 0 1; 2:8; 9:15; 16:22; 23:29; 30 31 0 0 0 0 0];
if ~isequal(calendar("2022-01-01"), jan), f{end+1} = 'text timestamp'; end
if ~isequal(calendar('2022-01-01'), jan), f{end+1} = 'char timestamp'; end
if ~isequal(calendar(datetime(738522, "ConvertFrom", "datenum")), jan), f{end+1} = 'datenum datetime'; end
if ~isequal(calendar(datetime(2022, 1, 15, 13, 5, 0)), jan), f{end+1} = 'time of day ignored'; end
if ~isequal(calendar(2024, 2), [0 0 0 0 1 2 3; 4:10; 11:17; 18:24; 25:29 0 0; zeros(1, 7)]), f{end+1} = 'leap February'; end
t0 = datetime("today"); cur = calendar; t1 = datetime("today");
if ~(isequal(cur, calendar(year(t0), month(t0))) || isequal(cur, calendar(year(t1), month(t1)))), f{end+1} = 'current month'; end
txt = evalc('calendar(1999,12)');
expected = sprintf(['                   Dec 1999\n' ...
    '     S     M    Tu     W    Th     F     S\n' ...
    '     0     0     0     1     2     3     4\n' ...
    '     5     6     7     8     9    10    11\n']);
if ~contains(txt, expected), f{end+1} = ['display: ' txt]; end
try
    calendar(2024, 13);
    f{end+1} = 'month 13 accepted';
catch
end
try
    [a, b] = calendar(2024, 1);
    f{end+1} = 'two outputs accepted';
catch
end
assert(isempty(f), strjoin(f, ', '));"#;

/// tabular: the common superclass of table and timetable (istabular.html,
/// "Tables" and argument validation pages). It classifies through isa,
/// superclasses, mustBeA and arguments blocks, and it
/// cannot be constructed directly.
pub(crate) const TABULAR_FORMS: &str = r#"f = {};
T = table([1; 2], ["a"; "b"]);
TT = timetable(seconds([1; 2]), [10; 20]);
assert(isequal(T,T(1:2,:)) && ~isequal(T,T([2 1],:)) && ~isequal(T,T(:,[2 1])));
assert(isequal(TT,TT) && ~isequal(T,TT));
M = table([1;NaN]);
assert(~isequal(M,M) && isequaln(M,M));
if ~(isa(T, 'tabular') && isa(TT, "tabular") && isa(table(), 'tabular')), f{end+1} = 'isa'; end
if isa(1, 'tabular') || isa({T}, 'tabular') || isa(struct('a', 1), 'tabular') || isa("t", 'tabular'), f{end+1} = 'isa non-tabular'; end
if ~(isequal(superclasses(T), {'tabular'}) && isequal(superclasses('timetable'), {'tabular'})), f{end+1} = 'superclasses'; end
mustBeA(T, "tabular");
mustBeA(TT, ["double" "tabular"]);
try
    mustBeA(1, "tabular");
    f{end+1} = 'mustBeA numeric';
catch
end
if ~istimetable(acceptTabular(TT)) || ~istable(acceptTabular(T)), f{end+1} = 'arguments block'; end
try
    acceptTabular(5);
    f{end+1} = 'arguments numeric';
catch
end
try
    x = tabular();
    f{end+1} = 'abstract class constructed';
catch
end
assert(isempty(f), strjoin(f, ', '));
function r = acceptTabular(x)
    arguments
        x tabular
    end
    r = x;
end"#;

/// uminus and uplus (www.mathworks.com/help/matlab/ref/double.uminus.html,
/// .../double.uplus.html): numeric, logical and char inputs (unary plus and
/// minus of logical and char give double), integer saturation, complex,
/// duration and calendarDuration, and (R2026a) tables and timetables whose
/// variables all support the operation. Negating a datetime has no meaning
/// and is refused.
pub(crate) const UNARY_FORMS: &str = r#"f = {};
A = [1 -3; -2 4];
if ~(isequal(-A, [-1 3; 2 -4]) && isequal(uminus(A), -A)), f{end+1} = 'uminus matrix'; end
if ~(isequal(+A, A) && isequal(uplus(A), A)), f{end+1} = 'uplus matrix'; end
if ~(isa(-single(2), 'single') && -single(2) == -2), f{end+1} = 'single'; end
if ~(isa(-int8(-128), 'int8') && -int8(-128) == 127 && -uint8(5) == 0), f{end+1} = 'integer saturation'; end
if ~(isa(+int16(4), 'int16') && +int16(4) == 4), f{end+1} = 'uplus integer'; end
if ~(isa(-true, 'double') && -true == -1 && isa(+true, 'double') && +true == 1), f{end+1} = 'logical'; end
if ~(isa(-'a', 'double') && -'a' == -97 && isequal(+'ab', [97 98])), f{end+1} = 'char'; end
if ~isequal(-[1+2i 3], [-1-2i -3]), f{end+1} = 'complex'; end
if ~isequal(size(-zeros(2, 0, 3)), [2 0 3]), f{end+1} = 'empty N-D'; end
if ~(isduration(-hours(1)) && -hours(1) == hours(-1) && +minutes(2) == minutes(2)), f{end+1} = 'duration'; end
if ~(iscalendarduration(-caldays(2)) && isequal(-caldays(2), caldays(-2)) && isequal(+calmonths(1), calmonths(1))), f{end+1} = 'calendarDuration'; end
if ~issparse(-sparse([1 0 2])) || ~isequal(full(-sparse([1 0 2])), [-1 0 -2]), f{end+1} = 'sparse'; end
T = table([1; -2], [3; 4], 'VariableNames', {'a', 'b'});
N = -T;
if ~(istable(N) && isequal(N.a, [-1; 2]) && isequal(N.b, [-3; -4]) && isequal(N.Properties.VariableNames, {'a', 'b'})), f{end+1} = 'uminus table'; end
P = +T;
if ~(istable(P) && isequal(P.a, T.a) && isequal(P.b, T.b)), f{end+1} = 'uplus table'; end
TT = timetable(hours([1; 2]), [3; -4], minutes([5; 6]), 'VariableNames', {'x', 'w'});
M = uminus(TT);
if ~(istimetable(M) && isequal(M.Time, TT.Time) && isequal(M.x, [-3; 4]) && isequal(M.w, -minutes([5; 6]))), f{end+1} = 'uminus timetable'; end
if ~isequal(uplus(TT).x, TT.x), f{end+1} = 'uplus timetable'; end
try
    -table(["a"; "b"]);
    f{end+1} = 'string table variable accepted';
catch
end
try
    -datetime(2024, 1, 1);
    f{end+1} = 'datetime negated';
catch
end
try
    -{1};
    f{end+1} = 'cell negated';
catch
end
assert(isempty(f), strjoin(f, ', '));"#;

/// Deletion beyond round 12 (www.mathworks.com/help/matlab/math/removing-rows-or-columns-from-a-matrix.html):
/// sparse matrices and half arrays use the same geometry as dense arrays.
pub(crate) const DELETION_LEFTOVER_FORMS: &str = r#"f = {};
A = sparse([1 0 2; 0 3 0; 4 0 5]);
B = A; B(:, 2) = [];
if ~(issparse(B) && isequal(full(B), [1 2; 0 0; 4 5])), f{end+1} = 'sparse column'; end
B = A; B(2, :) = [];
if ~(issparse(B) && isequal(full(B), [1 0 2; 4 0 5])), f{end+1} = 'sparse row'; end
B = A; B([1 3]) = [];
if ~(issparse(B) && isequal(size(B), [1 7]) && isequal(full(B), [0 0 3 0 2 0 5])), f{end+1} = 'sparse linear'; end
B = A; B(logical([1 0 0; 0 1 0; 0 0 0])) = [];
if ~isequal(full(B), [0 4 0 0 2 0 5]), f{end+1} = 'sparse mask'; end
B = A; B(:) = [];
if ~(issparse(B) && isequal(size(B), [0 0])), f{end+1} = 'sparse all'; end
B = A; B(:, 1:end) = [];
if ~isequal(size(B), [3 0]), f{end+1} = 'sparse 1:end columns'; end
B = A; B([3 1], :) = [];
if ~isequal(full(B), [0 3 0]), f{end+1} = 'sparse repeated rows'; end
v = sparse([1; 0; 2; 0]); v(2) = [];
if ~(isequal(size(v), [3 1]) && isequal(full(v), [1; 2; 0])), f{end+1} = 'sparse column vector'; end
L = sparse(logical([1 0; 0 1])); L(:, 1) = [];
if ~(islogical(L) && issparse(L) && isequal(full(L), logical([0; 1]))), f{end+1} = 'sparse logical'; end
Z = sparse([1+2i 0; 0 3]); Z(1) = [];
if ~isequal(full(Z), [0 0 3]), f{end+1} = 'sparse complex'; end
try
    B = A; B(1, 2) = [];
    f{end+1} = 'sparse two non-colon accepted';
catch err
    if ~contains(err.message, 'only one non-colon index'), f{end+1} = ['sparse error: ' err.message]; end
end
h = half([1 2; 3 4]); h(:, 1) = [];
if ~(isa(h, 'half') && isequal(double(h), [2; 4])), f{end+1} = 'half column'; end
h = half([1 2; 3 4]); h(2) = [];
if ~isequal(double(h), [1 2 4]), f{end+1} = 'half linear'; end
h = half(reshape(1:8, 2, 2, 2)); h(:, :, 1) = [];
if ~isequal(double(h), [5 7; 6 8]), f{end+1} = 'half page'; end
assert(isempty(f), strjoin(f, ', '));"#;

/// formattedDisplayText (www.mathworks.com/help/matlab/ref/formatteddisplaytext.html):
/// the result is a string scalar holding what disp(X) writes; the doc page's
/// table example is matched exactly (bank, SuppressMarkup, compact), markup
/// inside string data survives SuppressMarkup, and each NumericFormat,
/// LineSpacing and UseTrueFalseForLogical value applies to the call only.
pub(crate) const FORMATTED_DISPLAY_TEXT_FORMS: &str = r#"f = {};
Customer = ["Rivera"; "Park"; "Gupta"];
Balance = [5670; 868.54; 3015];
LastDeposit = [325.10; 35.20; 70];
T = table(Customer, Balance, LastDeposit);
expected = "    Customer    Balance    LastDeposit" + newline + ...
    "    ________    _______    ___________" + newline + ...
    "    ""Rivera""    5670.00      325.10   " + newline + ...
    "    ""Park""       868.54       35.20   " + newline + ...
    "    ""Gupta""     3015.00       70.00   " + newline;
strT = formattedDisplayText(T, NumericFormat='bank', SuppressMarkup=true, LineSpacing='compact');
if ~strcmp(strT, expected), f{end+1} = ['doc table example: ' char(strT)]; end
loose = formattedDisplayText(T, SuppressMarkup=true, LineSpacing='loose');
if ~startsWith(loose, "    Customer    Balance    LastDeposit" + newline + "    ________    _______    ___________" + newline + newline), f{end+1} = ['loose table: ' char(loose)]; end
if ~contains(loose, "      5670   ") || ~contains(loose, "    868.54   "), f{end+1} = ['table short values: ' char(loose)]; end
marked = formattedDisplayText(T);
if ~contains(marked, "<strong>Customer</strong>"), f{end+1} = ['header markup: ' char(marked)]; end
if contains(strT, "<strong>"), f{end+1} = 'markup suppressed'; end
Customer(3) = string('<a href="https://mathworks.com">Gupta</a>');
T = table(Customer, Balance, LastDeposit);
linked = formattedDisplayText(T, NumericFormat='bank', SuppressMarkup=true, LineSpacing='compact');
if ~(contains(linked, "<a href=") && contains(linked, "Gupta</a>")) || contains(linked, "<strong>"), f{end+1} = 'string markup kept'; end
I = diag([1 1 1]);
s = formattedDisplayText(I);
if ~(isstring(s) && isscalar(s) && endsWith(s, newline)), f{end+1} = 'string scalar'; end
% The page's two matrix examples, byte for byte.
if ~strcmp(s, "     1     0     0" + newline + "     0     1     0" + newline + "     0     0     1" + newline), f{end+1} = ['doc identity example: ' char(s)]; end
if ~strcmp(formattedDisplayText(2*I + ones(3)), "     3     1     1" + newline + "     1     3     1" + newline + "     1     1     3" + newline), f{end+1} = 'doc expression example'; end
if ~strcmp(formattedDisplayText(pi), "    3.1416" + newline), f{end+1} = ['scalar indent: ' char(formattedDisplayText(pi))]; end
q = formattedDisplayText(["a""b"; "c"]);
if contains(q, """""") || ~contains(q, """a""b"""), f{end+1} = ['string array quotes: ' char(q)]; end
if ~strcmp(s, evalc('disp(I)')), f{end+1} = ['matrix matches disp: ' char(s)]; end
if ~strcmp(formattedDisplayText(2*I + ones(3)), evalc('disp(2*I + ones(3))')), f{end+1} = 'expression'; end
S = struct("Type", "Button", "Size", 45, Enabled=false);
if ~contains(formattedDisplayText(S, UseTrueFalseForLogical=true), "Enabled: false"), f{end+1} = 'struct true/false'; end
if ~contains(formattedDisplayText(S), "Enabled: 0"), f{end+1} = 'struct 1/0 default'; end
if ~strcmp(formattedDisplayText(S), evalc('disp(S)')), f{end+1} = 'struct matches disp'; end
words = formattedDisplayText([true false], UseTrueFalseForLogical=true);
if ~(contains(words, "true") && contains(words, "false")), f{end+1} = 'logical words'; end
if contains(formattedDisplayText([true false]), "true"), f{end+1} = 'logical default'; end
if ~strcmp(formattedDisplayText(pi, NumericFormat="long"), evalc('format long; disp(pi); format short')), f{end+1} = 'long matches format long'; end
if ~contains(formattedDisplayText(pi, NumericFormat="long"), "3.141592653589793"), f{end+1} = 'long'; end
if ~contains(formattedDisplayText(single(pi), NumericFormat="long"), "3.1415927") || contains(formattedDisplayText(single(pi), NumericFormat="long"), "3.14159274"), f{end+1} = 'single long'; end
if ~contains(formattedDisplayText(pi, NumericFormat="shortE"), "3.1416e+00"), f{end+1} = 'shortE'; end
if ~contains(formattedDisplayText(pi, NumericFormat="longE"), "3.14159265358979e+00"), f{end+1} = 'longE'; end
if ~contains(formattedDisplayText(pi, NumericFormat="bank"), "3.14"), f{end+1} = 'bank'; end
if ~contains(formattedDisplayText(pi, NumericFormat="hex"), "400921fb54442d18"), f{end+1} = 'hex'; end
if ~contains(formattedDisplayText(pi, NumericFormat="rational"), "355/113"), f{end+1} = 'rational'; end
if ~contains(formattedDisplayText(1234.5, NumericFormat="shortEng"), "1.2345e+003"), f{end+1} = 'shortEng'; end
plus = formattedDisplayText([pi -2 0], NumericFormat="+");
if ~(contains(plus, "+") && contains(plus, "-") && ~contains(plus, "3")), f{end+1} = 'plus'; end
if ~contains(formattedDisplayText(pi, NumericFormat="shortG"), "3.1416"), f{end+1} = 'shortG'; end
if ~contains(formattedDisplayText(pi, NumericFormat="longG"), "3.14159265358979"), f{end+1} = 'longG'; end
if contains(formattedDisplayText(pi), "3.14159"), f{end+1} = 'format leaked from an earlier call'; end
if ~strcmp(formattedDisplayText(pi, 'NumericFormat', 'bank'), formattedDisplayText(pi, NumericFormat="bank")), f{end+1} = 'quoted name-value'; end
if ~strcmp(formattedDisplayText({1, 'a'}), evalc('disp({1, ''a''})')), f{end+1} = 'cell'; end
if ~strcmp(formattedDisplayText("hi"), evalc('disp("hi")')), f{end+1} = 'string'; end
if ~strcmp(formattedDisplayText(datetime(2022, 1, 3)), evalc('disp(datetime(2022, 1, 3))')), f{end+1} = 'datetime'; end
if ~strcmp(formattedDisplayText(categorical(["a"; "b"])), evalc('disp(categorical(["a"; "b"]))')), f{end+1} = 'categorical array'; end
if ~(isstring(formattedDisplayText([])) && strlength(formattedDisplayText([])) == 0), f{end+1} = 'empty'; end
try
    formattedDisplayText(1, NumericFormat="bogus");
    f{end+1} = 'bad NumericFormat accepted';
catch
end
try
    formattedDisplayText(1, LineSpacing="wide");
    f{end+1} = 'bad LineSpacing accepted';
catch
end
try
    formattedDisplayText(1, Foo=1);
    f{end+1} = 'unknown option accepted';
catch
end
try
    [a, b] = formattedDisplayText(1);
    f{end+1} = 'two outputs accepted';
catch
end
assert(isempty(f), strjoin(f, ', '));"#;

/// validateattributes (www.mathworks.com/help/matlab/ref/validateattributes.html):
/// every page example, every class and attribute, the message subjects for
/// argIndex/varName and the funcName identifier.
pub(crate) const VALIDATE_ATTRIBUTES_FORMS: &str = r#"f = {};
% Passing calls return nothing.
A = [1 5 8 2; 9 6 9 4];
validateattributes(A, {'double'}, {'nondecreasing'});
validateattributes(A, {'double'}, {'increasing'});
validateattributes(pi, {'numeric'}, {'scalar', 'positive', 'finite', 'nonnan', 'real', '>', 3, '<', 4, '>=', pi, '<=', pi});
validateattributes(int8(4), {'int8'}, {'even', 'integer', 'nonzero'});
validateattributes(uint8([0 1 1]), {'numeric'}, {'binary', 'row', 'vector', '2d', '3d', 'nonnegative'});
validateattributes([1;2;3], {'double', 'single'}, {'column', 'numel', 3, 'nrows', 3, 'ncols', 1, 'ndims', 2, 'increasing'});
validateattributes(eye(3), {}, {'square', 'diag', 'nonempty', 'nonsparse', 'size', [3 NaN]});
validateattributes(rand(2,3,4), {'double'}, {'3d', 'size', [2 3 4], 'ndims', 3});
validateattributes('abc', {'char'}, {'scalartext', 'row', 'positive'});
validateattributes("abc", "string", "scalartext");
validateattributes(1, ["double" "single"], {});
try
    validateattributes(1, {"numeric"}, {});
    f{end+1} = 'accepted string scalar inside class cell';
catch err
    assert(strcmp(err.identifier, 'MATLAB:validateattributes:badClassList'));
end
validateattributes('', {'char'}, {'scalartext'});
validateattributes({1}, {'cell'}, {'scalar'});
validateattributes(struct('a', 1), {'struct'}, {'nonempty'});
validateattributes(@sin, {'function_handle'}, {});
validateattributes(true, {'logical'}, {'binary'});
validateattributes(table(1), {'table'}, {});
validateattributes(single(7), {'float', 'single'}, {'odd'});
validateattributes(int64(9007199254740992) + 1, {'int64'}, {'odd', '>', 9007199254740990});
validateattributes([3 2 1], {'numeric'}, {'decreasing', 'nonincreasing'});
validateattributes(sparse([1 0; 0 2]), {'double'}, {'diag'});
validateattributes(half(2), {'half'}, {'scalar', 'real', 'even'});
validateattributes(5, {'numeric'}, {'positive'}, 'myfun', 'X', 2);
validateattributes(5, {'numeric'}, {'positive'}, '', '');
validateattributes(5, {'numeric'}, {'positive'}, string(missing), string(missing));
validateattributes(5, {'numeric'}, ["scalar" "positive"]);
cases = {
  'validateattributes(rand(3,5,2), {''numeric''}, {''size'',[4,6,2]})', 'MATLAB:incorrectSize', 'Expected input to be of size 4x6x2 when it is actually size 3x5x2.'
  'B = [1 5 8 2; 9 6 8 4]; validateattributes(B, {''double''}, {''increasing''})', 'MATLAB:expectedIncreasing', 'Expected input to be strictly increasing.'
  'validateattributes(complex(1,1), {''numeric''}, {''nonnegative''}, 2)', 'MATLAB:expectedNonnegative', 'Expected input number 2 to be nonnegative.'
  'validateattributes(int8(magic(4)), {''uint8'',''int8''}, {''>'',0,''<'',10}, ''Rankings'')', 'MATLAB:Rankings:notLess', 'Expected input to be an array with all of the values < 10.'
  'validateattributes(10, {''char''}, {''nonempty''}, ''findVolume'', ''Shape'', 1)', 'MATLAB:findVolume:invalidType', sprintf('Expected input number 1, Shape, to be one of these types:\n\nchar\n\nInstead its type was double.')
  'validateattributes(''x'', {''numeric''}, {})', 'MATLAB:invalidType', sprintf('Expected input to be one of these types:\n\ndouble, single, uint8, uint16, uint32, uint64, int8, int16, int32, int64\n\nInstead its type was char.')
  'validateattributes(-1, {''numeric''}, {''positive''}, ''f'', ''X'')', 'MATLAB:f:expectedPositive', 'Expected X to be positive.'
  'validateattributes([1 2], {''numeric''}, {''scalar''})', 'MATLAB:expectedScalar', 'Expected input to be a scalar.'
  'validateattributes(ones(2), {''numeric''}, {''vector''})', 'MATLAB:expectedVector', 'Expected input to be a vector.'
  'validateattributes([1 2], {''numeric''}, {''column''})', 'MATLAB:expectedColumn', 'Expected input to be a column vector.'
  'validateattributes([1;2], {''numeric''}, {''row''})', 'MATLAB:expectedRow', 'Expected input to be a row vector.'
  'validateattributes(ones(2,2,2), {''numeric''}, {''2d''})', 'MATLAB:expected2D', 'Expected input to be two-dimensional.'
  'validateattributes(ones(2,2,2,2), {''numeric''}, {''3d''})', 'MATLAB:expected3D', 'Expected input to be three-dimensional.'
  'validateattributes(ones(2,3), {''numeric''}, {''square''})', 'MATLAB:expectedSquare', 'Expected input to be a square matrix.'
  'validateattributes([1 2; 3 4], {''numeric''}, {''diag''})', 'MATLAB:expectedDiag', 'Expected input to be diagonal.'
  'validateattributes(zeros(0,3), {''numeric''}, {''nonempty''})', 'MATLAB:expectedNonempty', 'Expected input to be nonempty.'
  'validateattributes(sparse(1), {''numeric''}, {''nonsparse''})', 'MATLAB:expectedNonsparse', 'Expected input to be nonsparse.'
  'validateattributes(["a" "b"], {''string''}, {''scalartext''})', 'MATLAB:expectedScalartext', 'Expected input to be a character vector or string scalar.'
  'validateattributes(1:4, {''numeric''}, {''numel'', 3})', 'MATLAB:incorrectNumel', 'Expected input to be an array with number of elements equal to 3.'
  'validateattributes(1:4, {''numeric''}, {''ncols'', 3})', 'MATLAB:incorrectNumcols', 'Expected input to be an array with number of columns equal to 3.'
  'validateattributes(1:4, {''numeric''}, {''nrows'', 3})', 'MATLAB:incorrectNumrows', 'Expected input to be an array with number of rows equal to 3.'
  'validateattributes(1:4, {''numeric''}, {''ndims'', 3})', 'MATLAB:incorrectNumdims', 'Expected input to be an array with number of dimensions equal to 3.'
  'validateattributes(1:4, {''numeric''}, {''size'', [1 NaN 2]})', 'MATLAB:incorrectSize', 'Expected input to be of size 1xNx2 when it is actually size 1x4.'
  'validateattributes(0.5, {''numeric''}, {''>'', 0.5})', 'MATLAB:notGreater', 'Expected input to be an array with all of the values > 0.5.'
  'validateattributes(0, {''numeric''}, {''>='', 0.5})', 'MATLAB:notGreaterEqual', 'Expected input to be an array with all of the values >= 0.5.'
  'validateattributes(2, {''numeric''}, {''<='', 1})', 'MATLAB:notLessEqual', 'Expected input to be an array with all of the values <= 1.'
  'validateattributes([1 Inf], {''numeric''}, {''finite''})', 'MATLAB:expectedFinite', 'Expected input to be finite.'
  'validateattributes([1 NaN], {''numeric''}, {''nonnan''})', 'MATLAB:expectedNonNaN', 'Expected input to be non-NaN.'
  'validateattributes([0 2], {''numeric''}, {''binary''})', 'MATLAB:expectedBinary', 'Expected input to be binary.'
  'validateattributes(3, {''numeric''}, {''even''})', 'MATLAB:expectedEven', 'Expected input to be even.'
  'validateattributes(2.5, {''numeric''}, {''odd''})', 'MATLAB:expectedOdd', 'Expected input to be odd.'
  'validateattributes(2.5, {''numeric''}, {''integer''})', 'MATLAB:expectedInteger', 'Expected input to be integer-valued.'
  'validateattributes(1i, {''numeric''}, {''real''})', 'MATLAB:expectedReal', 'Expected input to be real.'
  'validateattributes([1 0], {''numeric''}, {''nonzero''})', 'MATLAB:expectedNonzero', 'Expected input to be nonzero.'
  'validateattributes([1 1], {''numeric''}, {''decreasing''})', 'MATLAB:expectedDecreasing', 'Expected input to be strictly decreasing.'
  'validateattributes([1 0], {''numeric''}, {''nondecreasing''})', 'MATLAB:expectedNondecreasing', 'Expected input to be nondecreasing.'
  'validateattributes([0 1], {''numeric''}, {''nonincreasing''})', 'MATLAB:expectedNonincreasing', 'Expected input to be nonincreasing.'
  'validateattributes([1 NaN 3], {''numeric''}, {''nondecreasing''})', 'MATLAB:expectedNondecreasing', 'Expected input to be nondecreasing.'
  'validateattributes({1}, {''cell''}, {''positive''})', 'MATLAB:expectedPositive', 'Expected input to be positive.'
  'validateattributes(int8(5), {''double''}, {})', 'MATLAB:invalidType', sprintf('Expected input to be one of these types:\n\ndouble\n\nInstead its type was int8.')
};
for k = 1:size(cases, 1)
    id = ''; msg = '';
    try
        eval(cases{k, 1});
    catch err
        id = err.identifier; msg = err.message;
    end
    if ~strcmp(id, cases{k, 2}) || ~strcmp(msg, cases{k, 3})
        f{end+1} = sprintf('case %d: [%s] [%s]', k, id, msg);
    end
end
usage = {
  'validateattributes(1, {''numeric''}, {''bogus''})'
  'validateattributes(1, {''numeric''}, {''size''})'
  'validateattributes(1, {''numeric''}, {''>'', ''a''})'
  'validateattributes(1, 5, {})'
  'validateattributes(1, {''numeric''}, 5)'
  'validateattributes(1, {''numeric''}, {}, 0)'
  'validateattributes(1, {''numeric''}, {}, ''f'', ''x'', 1.5)'
  'validateattributes(1, {''numeric''}, {}, ''f'', 5)'
  'validateattributes(1, {''numeric''})'
  'x = validateattributes(1, {''numeric''}, {})'
};
for k = 1:numel(usage)
    try
        eval(usage{k});
        f{end+1} = ['accepted: ' usage{k}];
    catch err
        if isempty(err.identifier), f{end+1} = ['no identifier: ' usage{k}]; end
    end
end
assert(isempty(f), strjoin(f, newline));"#;

/// string/char of calendarDuration (calendarduration.html, default 'ymdt'
/// format) and char/string of datetime with a format (datetime.char.html,
/// datetime.string.html).
pub(crate) const TEMPORAL_TEXT_FORMS: &str = r#"f = {};
c = calmonths(2) + caldays(3);
if ~strcmp(string(c), "2mo 3d"), f{end+1} = ['string(c): ' char(string(c))]; end
if ~strcmp(char(c), '2mo 3d'), f{end+1} = 'char(c)'; end
if ~strcmp(string(calyears(1)), "1y"), f{end+1} = 'years'; end
if ~strcmp(string(calmonths(14)), "1y 2mo"), f{end+1} = 'years and months'; end
if ~strcmp(string(calmonths(-14)), "-1y -2mo"), f{end+1} = 'negative'; end
if ~strcmp(string(caldays(0)), "0d"), f{end+1} = 'zero'; end
if ~strcmp(string(calendarDuration(1,2,3,4,5,6)), "1y 2mo 3d 4h 5m 6s"), f{end+1} = ['time: ' char(string(calendarDuration(1,2,3,4,5,6)))]; end
L = calendarDuration([0; 0], [1; 0], [0; 2]);
s = string(L);
if ~(isequal(size(s), [2 1]) && strcmp(s(2), "2d")), f{end+1} = 'array shape'; end
if ~isequal(char(L), ['1mo'; '2d ']), f{end+1} = 'char rows'; end
t = datetime(2024,3,5,14,7,9);
if ~strcmp(char(t, 'yyyy-MM-dd'), '2024-03-05'), f{end+1} = ['char fmt: ' char(t, 'yyyy-MM-dd')]; end
if ~strcmp(char(t, 'dd MMMM yyyy', 'en_US'), '05 March 2024'), f{end+1} = 'char fmt locale'; end
if ~strcmp(string(t, 'HH:mm'), "14:07"), f{end+1} = 'string fmt'; end
if ~strcmp(string(t, 'EEEE, MMMM dd'), "Tuesday, March 05") || ~strcmp(string(t, 'EEE'), "Tue"), f{end+1} = ['weekday and month names: ' char(string(t, 'EEEE, MMMM dd'))]; end
if ~strcmp(string(t, "MMM dd", "en_US"), "Mar 05"), f{end+1} = 'string fmt locale'; end
if ~isequal(char(datetime(2024, 3, [5; 6]), 'MM/dd'), ['03/05'; '03/06']), f{end+1} = 'char array fmt'; end
if ~strcmp(t.Format, 'dd-MMM-yyyy HH:mm:ss'), f{end+1} = 'Format unchanged'; end
n = datetime(NaN, NaN, NaN);
if ~strcmp(char(n), 'NaT'), f{end+1} = ['char NaT: ' char(n)]; end
try
    char(t, 'yyyy', 'xx_YY');
    f{end+1} = 'unsupported locale accepted';
catch
end
assert(isempty(f), strjoin(f, ', '));"#;

/// Call-site argument names after eval/evalc: later calls compile as
/// workspace-first calls (the name could have become a variable) and still
/// read the argument names (table.html: variable names come from the inputs).
pub(crate) const EVALC_CALLSITE_FORMS: &str = r#"f = {};
x = evalc('disp(1)');
Customer = ["a"; "b"];
T = table(Customer);
if ~isequal(T.Properties.VariableNames, {'Customer'}), f{end+1} = 'names after evalc'; end
T.Customer(2) = "z";
if ~strcmp(T.Customer(2), "z"), f{end+1} = 'assignment after evalc'; end
eval('y = 2;');
Balance = [1; 2];
T2 = table(Customer, Balance);
if ~isequal(T2.Properties.VariableNames, {'Customer', 'Balance'}), f{end+1} = 'names after eval'; end
T3 = table(Customer, Balance + 1);
if ~isequal(T3.Properties.VariableNames, {'Customer', 'Var2'}), f{end+1} = 'expression argument after eval'; end
s = evalc('T4 = table(Customer);');
if ~isequal(T4.Properties.VariableNames, {'Customer'}), f{end+1} = 'names inside evalc'; end
assert(isempty(f), strjoin(f, ', '));"#;

/// Round 15: command syntax (command-vs-function-syntax.html), NaT
/// (nat.html), datetime Format letters (datetime.html), datetime and
/// calendarDuration concatenation, validatestring (validatestring.html) and
/// readstruct types (readstruct.html).
pub(crate) const ROUND_FIFTEEN_FORMS: &str = r#"f = {};
s = evalc('disp hello');
if ~strcmp(s, sprintf('hello\n')), f{end+1} = ['disp command: ' s]; end
s = evalc('fprintf ''%s|%s'' a.xml ../b');
if ~strcmp(s, 'a.xml|../b'), f{end+1} = ['fprintf command: ' s]; end
s = evalc('fprintf ''[%s]'' -x');
if ~strcmp(s, '[-x]'), f{end+1} = ['dash word: ' s]; end
s = evalc('fprintf ''%s'' ''hello world''');
if ~strcmp(s, 'hello world'), f{end+1} = ['quoted word: ' s]; end
x = 5;
y = x -1;
if y ~= 4, f{end+1} = 'variable stays an expression'; end
format long g
format short
t = NaT;
if ~isdatetime(t) || ~strcmp(char(t), 'NaT'), f{end+1} = 'NaT scalar'; end
if ~isequal(size(NaT(2,3)), [2 3]) || ~isequal(size(NaT(3)), [3 3]) || ~isequal(size(NaT([1 4])), [1 4]), f{end+1} = 'NaT sizes'; end
if ~isequal(size(NaT(0, 2)), [0 2]), f{end+1} = 'NaT empty'; end
t = NaT(1, 2, 'Format', 'yyyy-MM-dd');
if ~strcmp(t.Format, 'yyyy-MM-dd'), f{end+1} = 'NaT Format'; end
d = datetime(2026, 3, 7, 14, 5, 9);
if ~strcmp(string(d, 'd/M/yy'), "7/3/26"), f{end+1} = ['d M: ' char(string(d, 'd/M/yy'))]; end
if ~strcmp(string(d, 'h:mm a'), "2:05 PM"), f{end+1} = ['h a: ' char(string(d, 'h:mm a'))]; end
if ~strcmp(string(d, 'H:m'), "14:5"), f{end+1} = ['H m: ' char(string(d, 'H:m'))]; end
if ~strcmp(string(d, 'yyyy-MM-dd''T''HH:mm'), "2026-03-07T14:05"), f{end+1} = 'quoted literal'; end
a = [datetime(2024, 1, 1); datetime(2024, 1, 2)];
if ~isdatetime(a) || ~isequal(size(a), [2 1]) || day(a(2)) ~= 2, f{end+1} = 'datetime vertcat'; end
b = [datetime(2024, 1, 1), NaT];
if ~isequal(size(b), [1 2]) || ~strcmp(char(b(2)), 'NaT'), f{end+1} = 'datetime horzcat'; end
c = [calmonths(1); caldays(2)];
sc = string(c);
if ~isequal(size(c), [2 1]) || ~strcmp(sc(2), "2d"), f{end+1} = 'calendarDuration vertcat'; end
e = [calmonths(1), calyears(1)];
se = string(e);
if ~isequal(size(e), [1 2]) || ~strcmp(se(2), "1y"), f{end+1} = 'calendarDuration horzcat'; end
v = validatestring("WON", ["wind", "wonder", "when"]);
if ~isstring(v) || v ~= "wonder", f{end+1} = 'validatestring partial'; end
v = validatestring('rig', {'righteously', 'right', 'righteous'});
if ~ischar(v) || ~strcmp(v, 'right'), f{end+1} = 'validatestring shortest'; end
try
    validatestring('octagon', {'square', 'rectangle', 'triangle'}, 1);
    f{end+1} = 'validatestring accepted octagon';
catch err
    if ~strcmp(err.message, sprintf('Expected input number 1 to match one of these values:\n\n''square'', ''rectangle'', ''triangle''\n\nThe input, ''octagon'', did not match any of the valid values.')), f{end+1} = ['validatestring message: ' err.message]; end
    if ~strcmp(err.identifier, 'MATLAB:unrecognizedStringChoice'), f{end+1} = 'validatestring id'; end
end
try
    validatestring('mi', {'cm', 'm', 'in', 'ft', 'yds'}, 'findArea', 'units', 4);
catch err
    if ~strcmp(err.identifier, 'MATLAB:findArea:unrecognizedStringChoice'), f{end+1} = 'validatestring funcName id'; end
    if ~startsWith(err.message, 'Expected input number 4, units, to match'), f{end+1} = 'validatestring subject'; end
end
try
    validatestring("show", ["showcase", "show up", "showtimes"]);
catch err
    if ~strcmp(err.identifier, 'MATLAB:ambiguousStringChoice'), f{end+1} = 'validatestring ambiguous'; end
end
S = struct('Name', "Piano", 'Count', 2);
writestruct(S, fullfile('@DIR@', 'round15.xml'));
R = readstruct(fullfile('@DIR@', 'round15.xml'));
if ~isstring(R.Name) || R.Name ~= "Piano", f{end+1} = 'readstruct string'; end
if ~isa(R.Count, 'double') || R.Count ~= 2, f{end+1} = 'readstruct number'; end
assert(isempty(f), strjoin(f, ', '));"#;

/// Round 16 forms. The session runs `x16 = 5;` as an earlier submission first.
pub(crate) const ROUND_SIXTEEN_FORMS: &str = r#"f = {};
y = x16 -1;
if y ~= 4, f{end+1} = 'workspace variable stays an expression'; end
d = datetime(2026, 3, 7, 14, 5, 9);
if ~strcmp(string(d, 'H:m:s'), "14:5:9"), f{end+1} = ['H m s: ' char(string(d, 'H:m:s'))]; end
if second(d) ~= 9, f{end+1} = 'second'; end
c = calmonths(1:3);
c2 = c(2);
if ~iscalendarduration(c2) || calmonths(c2) ~= 2, f{end+1} = 'calendarDuration scalar index'; end
r = c([3 1]);
if ~isequal(size(r), [1 2]) || ~strcmp(string(r(1)), "3mo"), f{end+1} = 'calendarDuration vector index'; end
q = [calmonths(1); caldays(2)];
if ~strcmp(string(q(end)), "2d"), f{end+1} = 'calendarDuration end index'; end
L = calendarDuration(1, 2, 3, 4, 5, 6);
s = strtrim(evalc('disp(L)'));
if ~strcmp(s, '1y 2mo 3d 4h 5m 6s'), f{end+1} = ['calendarDuration disp: ' s]; end
s = evalc('disp(calmonths(1:3))');
if isempty(strfind(s, '1mo')) || isempty(strfind(s, '3mo')) || ~isempty(strfind(s, 'props')), f{end+1} = ['calendarDuration array disp: ' s]; end
s = evalc('L');
if isempty(strfind(s, '1y 2mo 3d 4h 5m 6s')), f{end+1} = ['calendarDuration name display: ' s]; end
t1 = datetime(2026, 3, 7, 12, 0, 0, 'TimeZone', 'UTC');
t2 = datetime(2026, 3, 7, 12, 0, 0, 'TimeZone', 'America/New_York');
z = [t1, t2];
if ~isequal(size(z), [1 2]) || ~strcmp(z.TimeZone, 'UTC') || hour(z(2)) ~= 17, f{end+1} = 'zoned horzcat converts to the first TimeZone'; end
z = [t2; t1];
if ~isequal(size(z), [2 1]) || ~strcmp(z.TimeZone, 'America/New_York') || hour(z(2)) ~= 7, f{end+1} = 'zoned vertcat'; end
try
    z = [t1, datetime(2026, 3, 7)];
    f{end+1} = 'zoned and unzoned combined';
catch
end
C = categorical({'r', 'b', 'g', 'b', 'r'});
mask = C == 'b';
m = C(mask);
if numel(m) ~= 2 || ~all(m == 'b'), f{end+1} = 'categorical logical mask'; end
m = C(find(mask));
if ~isequal(size(m), [1 2]) || ~all(m == 'b'), f{end+1} = 'categorical find index'; end
m = C([5 1]);
if ~strcmp(string(m(1)), "r") || numel(m) ~= 2, f{end+1} = 'categorical vector index'; end
k = categories(C);
if ~iscell(k) || ~isequal(k, {'b'; 'g'; 'r'}), f{end+1} = 'categories'; end
if ~isequal(double(C), [3 1 2 1 3]), f{end+1} = 'double(categorical)'; end
if ~isequal(string(C), ["r", "b", "g", "b", "r"]), f{end+1} = 'string(categorical)'; end
s = evalc('y = [1 2 3]');
if isempty(strfind(s, sprintf('y =\n     1     2     3'))), f{end+1} = ['name = matrix: ' s]; end
s = evalc('disp(int8([-5.5 5.5]))');
if ~strcmp(s, sprintf('   -6    6\n')), f{end+1} = ['int8 layout: ' s]; end
s = evalc('disp([true false true])');
if ~strcmp(s, sprintf('   1   0   1\n')), f{end+1} = ['logical layout: ' s]; end
msg = '';
for i = 1:numel(f)
    msg = [msg sprintf('%s', f{i}) ' | '];
end
assert(isempty(f), msg);"#;

/// Round 17 forms: N-D page headers as MATLAB writes them
/// (multidimensional-arrays.html: `A(:,:,1,2) =`), the scalar
/// calendarDuration class header (calendarduration.html: `L = calendarDuration`
/// then `   1y 3mo 15d`), and application data on figures, app controls and
/// menus (getappdata.html, setappdata.html).
pub(crate) const ROUND_SEVENTEEN_FORMS: &str = r#"f = {};
s = evalc('A = repmat(5, [2 3 1 2])');
if isempty(strfind(s, 'A(:,:,1,1) =')) || isempty(strfind(s, 'A(:,:,1,2) =')) || ~isempty(strfind(s, '[')) || ~isempty(strfind(s, 'A =')), f{end+1} = ['4-D name display: ' s]; end
s = evalc('disp(reshape(1:4, 1, 1, 2, 2))');
if isempty(strfind(s, '(:,:,2,1) =')) || isempty(strfind(s, '(:,:,1,2) =')) || ~isempty(strfind(s, '[')), f{end+1} = ['4-D disp: ' s]; end
s = evalc('B = reshape(1:8, 2, 2, 2)');
if isempty(strfind(s, 'B(:,:,1) =')) || isempty(strfind(s, 'B(:,:,2) =')) || ~isempty(strfind(s, 'B =')) || ~isempty(strfind(s, '(:, :')), f{end+1} = ['3-D name display: ' s]; end
s = evalc('L = calendarDuration(1, 3, 15)');
if isempty(strfind(s, sprintf('L = calendarDuration\n   1y 3mo 15d'))), f{end+1} = ['calendarDuration scalar header: ' s]; end
s = evalc('C = calmonths(0:3)');
if isempty(strfind(s, '3mo')) || ~isempty(strfind(s, 'C = calendarDuration')), f{end+1} = ['calendarDuration array display: ' s]; end
if ~strcmp(mat2str([true false; false true]), '[true false;false true]') || ~strcmp(mat2str(true), 'true') || ~strcmp(mat2str(true, 'class'), 'true'), f{end+1} = ['mat2str logical: ' mat2str([true false])]; end
t = datetime(2026, 1, 1) + caldays(0:2);
e = t(1:0);
if ~isdatetime(e) || ~isequal(size(e), [1 0]), f{end+1} = 'datetime empty index'; end
r = t([3 1]);
if ~isequal(size(r), [1 2]) || day(r(1)) ~= 3, f{end+1} = 'datetime vector index'; end
if ~isequal(size(t(:)), [3 1]), f{end+1} = 'datetime colon index'; end
e = hours(1:3); e = e(1:0);
if ~isduration(e) || ~isequal(size(e), [1 0]), f{end+1} = 'duration empty index'; end
e = calmonths(1:3); e = e(1:0);
if ~iscalendarduration(e) || ~isequal(size(e), [1 0]), f{end+1} = 'calendarDuration empty index'; end
setappdata(0, 'Name', 'Smith');
if ~strcmp(getappdata(0, 'Name'), 'Smith'), f{end+1} = 'root app data'; end
fig = figure('Visible', 'off');
setappdata(fig, 'Info', struct('a', 1));
v = getappdata(fig, 'Info');
if ~isstruct(v) || v.a ~= 1, f{end+1} = 'figure app data'; end
if ~isempty(getappdata(fig, 'Missing')), f{end+1} = 'missing app data is empty'; end
close(fig);
msg = '';
for i = 1:numel(f)
    msg = [msg sprintf('%s', f{i}) ' | '];
end
assert(isempty(f), msg);"#;

/// Table and timetable Properties text lists are cell arrays of character
/// vectors (table.html and timetable.html "Properties"); assignment accepts
/// cellstr or string arrays.
pub(crate) const ROUND_EIGHTEEN_FORMS: &str = r#"f = {};
T = table([1;2], [3;4], 'VariableNames', ["A" "B"]);
P = T.Properties;
if ~iscellstr(P.VariableNames) || ~isequal(P.VariableNames, {'A', 'B'}), f{end+1} = 'VariableNames cellstr'; end
if ~iscellstr(P.DimensionNames) || ~isequal(P.DimensionNames, {'Row', 'Variables'}), f{end+1} = 'DimensionNames cellstr'; end
if ~iscell(P.RowNames) || ~isempty(P.RowNames), f{end+1} = 'RowNames default {}'; end
if ~iscell(P.VariableUnits) || ~isempty(P.VariableUnits), f{end+1} = 'VariableUnits default {}'; end
if ~iscell(P.VariableDescriptions) || ~isempty(P.VariableDescriptions), f{end+1} = 'VariableDescriptions default {}'; end
if ~ischar(P.Description) || ~isempty(P.Description), f{end+1} = 'Description default char'; end
T.Properties.VariableUnits = ["m" "s"];
if ~iscellstr(T.Properties.VariableUnits) || ~isequal(T.Properties.VariableUnits, {'m', 's'}), f{end+1} = 'VariableUnits from string'; end
T.Properties.VariableDescriptions = {'first', ''};
d = T.Properties.VariableDescriptions;
if ~isequal(d, {'first', ''}), f{end+1} = ['VariableDescriptions cellstr: ' class(d) mat2str(size(d)) evalc('disp(d)')]; end
T.Properties.RowNames = ["r1"; "r2"];
if ~iscellstr(T.Properties.RowNames) || ~isequal(T.Properties.RowNames, {'r1'; 'r2'}), f{end+1} = 'RowNames from string'; end
T.Properties.DimensionNames = ["Obs" "Vars"];
if ~isequal(T.Properties.DimensionNames, {'Obs', 'Vars'}), f{end+1} = 'DimensionNames from string'; end
T.Properties.VariableNames = ["X" "Y"];
if ~isequal(T.Properties.VariableNames, {'X', 'Y'}) || ~isequal(T.X, [1; 2]), f{end+1} = 'VariableNames from string'; end
if ~isequal(T.Properties.VariableUnits, {'m', 's'}), f{end+1} = 'units survive rename'; end
R = T('r2', :);
if ~isequal(R.Properties.RowNames, {'r2'}) || R.X ~= 2, f{end+1} = 'row-name selection'; end
R = T(2, :);
if ~isequal(R.Properties.RowNames, {'r2'}), f{end+1} = 'row selection keeps names'; end
T.Z = [5; 6];
d = T.Properties.VariableUnits;
if ~isequal(T.Properties.VariableNames, {'X', 'Y', 'Z'}) || ~isequal(d, {'m', 's', ''}), f{end+1} = ['added variable metadata: ' strjoin(T.Properties.VariableNames, ',') ' ' class(d) mat2str(size(d)) evalc('disp(d)')]; end
try
    T.Properties.VariableUnits = {'m'};
    f{end+1} = 'unit count is checked';
catch
end
T.Properties.Description = "survey";
if ~strcmp(T.Properties.Description, 'survey'), f{end+1} = 'Description'; end
s = evalc('disp(T.Properties.VariableNames)');
if isempty(strfind(s, '{''X''}')) && isempty(strfind(s, '''X''')), f{end+1} = ['VariableNames display: ' s]; end
U = table([1;2], 'RowNames', {'a', 'b'});
if ~isequal(U.Properties.RowNames, {'a'; 'b'}), f{end+1} = 'RowNames option'; end
TT = timetable(hours(1:2)', [1; 2]);
if ~isequal(TT.Properties.DimensionNames, {'Time', 'Variables'}) || ~isequal(TT.Properties.VariableNames, {'Var1'}), f{end+1} = 'timetable text lists'; end
TT.Properties.VariableUnits = {'degC'};
if ~isequal(TT.Properties.VariableUnits, {'degC'}), f{end+1} = 'timetable units'; end
TT.Properties.DimensionNames{1} = 'When';
if ~isequal(TT.Properties.DimensionNames, {'When', 'Variables'}) || ~isequal(TT.When, hours(1:2)'), f{end+1} = 'timetable dimension rename'; end
msg = '';
for i = 1:numel(f)
    msg = [msg sprintf('%s', f{i}) ' | '];
end
assert(isempty(f), msg);"#;

/// Round 20: indexed and deleting assignment on character arrays
/// (MATLAB pads grown regions with zeros) and the empty char display.
pub(crate) const ROUND_TWENTY_FORMS: &str = r#"f = {};
x = ''; x(end+1) = 'q';
if ~ischar(x) || ~isequal(size(x), [1 1]) || x ~= 'q', f{end+1} = 'grow empty by end+1'; end
x = 'abc'; x(3) = 'z';
if ~isequal(x, 'abz'), f{end+1} = 'scalar assign'; end
x = 'ab'; x(end+1:end+3) = 'cde';
if ~isequal(x, 'abcde'), f{end+1} = 'range growth'; end
x = 'abcd'; x(2) = [];
if ~isequal(x, 'acd'), f{end+1} = 'scalar delete'; end
x = 'abcdef'; x([1 3]) = [];
if ~isequal(x, 'bdef'), f{end+1} = 'vector delete'; end
x = ['ab'; 'cd']; x(:, 1) = ['X'; 'Y'];
if ~isequal(x, ['Xb'; 'Yd']), f{end+1} = 'column assign'; end
x = ['ab'; 'cd']; x(:, 1) = 'XY';
if ~isequal(x, ['Xb'; 'Yd']), f{end+1} = 'column assign from row'; end
x = ['ab'; 'cd']; x(2, :) = 'zz';
if ~isequal(x, ['ab'; 'zz']), f{end+1} = 'row assign'; end
x = ['ab'; 'cd']; x(:, 1) = [];
if ~isequal(x, ['b'; 'd']), f{end+1} = 'column delete'; end
x = ['ab'; 'cd']; x(3, 1) = 'e';
if ~isequal(double(x), [97 98; 99 100; 101 0]), f{end+1} = ['2-D growth keeps subscripts: ' mat2str(double(x))]; end
x = 'ab'; x(5) = 'e';
if ~isequal(double(x), [97 98 0 0 101]), f{end+1} = ['growth pads with zeros: ' mat2str(double(x))]; end
x = 'abc'; x(2) = "Z";
if ~isequal(x, 'aZc'), f{end+1} = 'string scalar RHS'; end
x = 'abc'; x(:) = 'w';
if ~isequal(x, 'www'), f{end+1} = 'scalar expansion'; end
s = "ab"; s(2) = "c";
if ~isequal(s, ["ab" "c"]), f{end+1} = 'string scalar growth'; end
try
    x = 'abc'; x(1:2) = 'wxyz'; f{end+1} = 'size mismatch accepted';
catch
end
S = struct(); S.x = 1; S.title = 'y = sin(x)';
C = struct2cell(S);
if ~iscell(C) || ~isequal(size(C), [2 1]) || C{1} ~= 1 || ~isequal(C{2}, 'y = sin(x)'), f{end+1} = 'struct2cell scalar'; end
if ~isequal(cell2struct(C, fieldnames(S), 1), S), f{end+1} = 'struct2cell round trip'; end
S2 = struct('a', {1, 2, 3}, 'b', {'x', 'y', 'z'});
C2 = struct2cell(S2);
if ~isequal(size(C2), [2 1 3]) || C2{1, 1, 2} ~= 2 || ~isequal(C2{2, 1, 3}, 'z'), f{end+1} = ['struct2cell row array ' mat2str(size(C2))]; end
S3 = struct('a', {1 2; 3 4});
C3 = struct2cell(S3);
if ~isequal(size(C3), [1 2 2]) || C3{1, 2, 1} ~= 3 || C3{1, 1, 2} ~= 2, f{end+1} = ['struct2cell matrix ' mat2str(size(C3))]; end
[B, I] = sort({'pear', 'Apple', 'fig', 'apple'});
if ~isequal(B, {'Apple', 'apple', 'fig', 'pear'}) || ~isequal(I, [2 4 3 1]), f{end+1} = 'sort cellstr ascend'; end
[B, I] = sort({'pear', 'Apple', 'fig', 'apple'}, 'descend');
if ~isequal(B, {'pear', 'fig', 'apple', 'Apple'}) || ~isequal(I, [1 3 4 2]), f{end+1} = 'sort cellstr descend'; end
if ~isequal(sort({'b'; 'a'; ''}), {''; 'a'; 'b'}), f{end+1} = 'sort cellstr column with empty'; end
if ~isequal(sort({'b', 'a'; 'd', 'c'}, 2), {'a', 'b'; 'c', 'd'}), f{end+1} = 'sort cellstr dim 2'; end
if ~isequal(sort({'b', 'a'; 'd', 'c'}), {'b', 'a'; 'd', 'c'}), f{end+1} = 'sort cellstr dim 1'; end
[~, I] = sort({'a', 'b', 'a'});
if ~isequal(I, [1 3 2]), f{end+1} = 'sort cellstr stable ties'; end
c = categorical({'red', 'blue', 'red', 'green'});
[u, ia, ic] = unique(c);
if ~isa(u, 'categorical') || ~isequal(string(u), ["blue" "green" "red"]) || ~isequal(ia, [2; 4; 1]) || ~isequal(ic, [3; 1; 3; 2]), f{end+1} = 'unique categorical'; end
if ~isequal(string(unique(c, 'stable')), ["red" "blue" "green"]), f{end+1} = 'unique categorical stable'; end
u2 = unique(categorical({'a', 'b', 'a'}, {'z', 'a', 'b'}));
if ~isequal(categories(u2), {'z'; 'a'; 'b'}) || ~isequal(string(u2), ["a" "b"]), f{end+1} = 'unique categorical keeps categories and their order'; end
if ~isequal(strcat('', 'a'), 'a') || ~isequal(strcat({''}, 'a'), {'a'}), f{end+1} = 'strcat with empty'; end
if ~strcmp('', '') || ~strcmp('', "") || ~isequal(strcmp({'', 'a'}, ''), [true false]), f{end+1} = 'strcmp with empty'; end
if ~isequal(strjoin({'a', ''}, ','), 'a,'), f{end+1} = 'strjoin with empty'; end
if '', f{end+1} = 'if on empty char is false'; end
t = 0; if 'ab', t = 1; end
if t ~= 1, f{end+1} = 'if on nonzero char is true'; end
d = evalc('a = ''''');
if isempty(strfind(d, '0×0 empty char array')), f{end+1} = ['empty char display: ' d]; end
d = evalc('c = {'''', ''a''}');
if isempty(strfind(d, '1×2 cell array')) || isempty(strfind(d, '''a''')), f{end+1} = ['cell display: ' d]; end
msg = '';
for i = 1:numel(f)
    msg = [msg sprintf('%s', f{i}) ' | '];
end
assert(isempty(f), msg);"#;

/// Round 21: colon growth from an empty array (numeric, char, cell), sort of
/// string arrays and categoricals.
pub(crate) const ROUND_TWENTY_ONE_FORMS: &str = r#"f = {};
y = []; y(:,1) = [1;2;3];
if ~isequal(size(y), [3 1]) || ~isequal(y, [1;2;3]), f{end+1} = ['numeric colon growth ' mat2str(size(y))]; end
y = []; y(1,:) = [4 5];
if ~isequal(y, [4 5]), f{end+1} = 'numeric row colon growth'; end
y = []; y(:,2) = [1;2];
if ~isequal(y, [0 1; 0 2]), f{end+1} = ['numeric colon growth pads columns ' mat2str(y)]; end
y = []; y(:,1) = 7;
if ~isequal(y, 7), f{end+1} = 'numeric colon growth scalar RHS'; end
y = []; y(:,1) = [1 2 3];
if ~isequal(y, [1;2;3]), f{end+1} = 'numeric colon growth from row RHS'; end
y = zeros(0, 3); y(:,2) = [5;6];
if ~isequal(y, [0 5 0; 0 6 0]), f{end+1} = ['0x3 colon growth ' mat2str(y)]; end
y = true(0, 0); y(:,1) = [true; false];
if ~islogical(y) || ~isequal(y, [true; false]), f{end+1} = 'logical colon growth'; end
x = ''; x(:,1) = ['a';'b'];
if ~ischar(x) || ~isequal(x, ['a';'b']), f{end+1} = 'char colon growth'; end
x = ''; x(1,:) = 'abc';
if ~isequal(x, 'abc'), f{end+1} = 'char row colon growth'; end
c = {}; c(:,1) = {1;2};
if ~iscell(c) || ~isequal(size(c), [2 1]) || c{2} ~= 2, f{end+1} = 'cell colon growth'; end
c = {}; c(2,:) = {1, 2, 3};
if ~isequal(size(c), [2 3]) || c{2,3} ~= 3 || ~isempty(c{1,1}), f{end+1} = 'cell row growth'; end
d = cell(2,2); d{1,2} = 'k'; d(3,3) = {5};
if ~isequal(size(d), [3 3]) || d{3,3} ~= 5 || ~isequal(d{1,2}, 'k') || ~isempty(d{3,1}), f{end+1} = 'cell subscript growth'; end
try
    y = []; y(:,1:2) = [1 2 3]; f{end+1} = 'colon growth with mismatched RHS accepted';
catch
end
[B, I] = sort(["pear" "Apple" "fig" "apple"]);
if ~isstring(B) || ~isequal(B, ["Apple" "apple" "fig" "pear"]) || ~isequal(I, [2 4 3 1]), f{end+1} = 'sort string ascend'; end
[B, I] = sort(["b"; missing; "a"]);
if ~isequal(I, [3; 1; 2]) || ~ismissing(B(3)), f{end+1} = 'sort string missing last'; end
[~, I] = sort(["b"; missing; "a"], 'descend');
if ~isequal(I, [2; 1; 3]), f{end+1} = 'sort string descend missing first'; end
[~, I] = sort(["b"; missing; "a"], 'MissingPlacement', 'first');
if ~isequal(I, [2; 3; 1]), f{end+1} = 'sort string missing first'; end
if ~isequal(sort(["b" "a"; "d" "c"], 2), ["a" "b"; "c" "d"]), f{end+1} = 'sort string dim 2'; end
if ~isequal(sort("z"), "z"), f{end+1} = 'sort string scalar'; end
c = categorical({'red', 'blue', 'red', 'green'});
[B, I] = sort(c);
if ~isa(B, 'categorical') || ~isequal(string(B), ["blue" "green" "red" "red"]) || ~isequal(I, [2 4 1 3]), f{end+1} = 'sort categorical'; end
B = sort(c, 'descend');
if ~isequal(string(B), ["red" "red" "green" "blue"]), f{end+1} = 'sort categorical descend'; end
o = categorical({'low', 'high', 'mid'}, {'low', 'mid', 'high'}, 'Ordinal', true);
B = sort(o);
if ~isordinal(B) || ~isequal(string(B), ["low" "mid" "high"]) || ~isequal(categories(B), {'low'; 'mid'; 'high'}), f{end+1} = 'sort ordinal keeps order and categories'; end
u = categorical({'b', '', 'a'});
[B, I] = sort(u);
if ~isequal(I, [3 1 2]) || ~ismissing(string(B(3))), f{end+1} = 'sort categorical undefined last'; end
msg = '';
for i = 1:numel(f)
    msg = [msg sprintf('%s', f{i}) ' | '];
end
assert(isempty(f), msg);"#;

/// Round 22: dictionary keys/isKey/numEntries and categorical isundefined
/// called as functions (MATLAB dictionary and categorical object functions).
pub(crate) const ROUND_TWENTY_TWO_FORMS: &str = r#"f = {};
cfg = configureDictionary("char","int32");
[kt, vt] = types(cfg);
if isConfigured(dictionary()) || ~isConfigured(cfg) || kt ~= "string" || vt ~= "int32", f{end+1} = 'dictionary types'; end
cfg = insert(cfg,"a",3);
cfg = remove(cfg,"a");
cfg = insert(cfg,"b",4);
if ~isa(lookup(cfg,"b"),'int32') || lookup(cfg,"b") ~= 4, f{end+1} = 'configured insert after remove'; end
d = dictionary(["Unicycle" "Bicycle" "Tricycle"], [1 2 3]);
k = keys(d);
if ~isstring(k) || ~isequal(k, ["Unicycle"; "Bicycle"; "Tricycle"]), f{end+1} = 'keys string column'; end
c = keys(d, "cell");
if ~iscell(c) || ~isequal(size(c), [3 1]) || ~isequal(c{2}, "Bicycle"), f{end+1} = 'keys cell'; end
if ~isequal(keys(d, 'cell'), c), f{end+1} = 'keys char cell option'; end
if ~isKey(d, "Bicycle") || isKey(d, "Car"), f{end+1} = 'isKey scalar'; end
tf = isKey(d, ["Car" "Tricycle"; "Unicycle" "Boat"]);
if ~islogical(tf) || ~isequal(tf, [false true; true false]), f{end+1} = 'isKey array shape'; end
if numEntries(d) ~= 3 || ~isa(numEntries(d), 'double'), f{end+1} = 'numEntries'; end
d("Car") = 4; d("Unicycle") = [];
if numEntries(d) ~= 3 || ~isequal(keys(d), ["Bicycle"; "Tricycle"; "Car"]), f{end+1} = 'keys after add and remove'; end
n = dictionary([10 20], ["a" "b"]);
if ~isequal(keys(n), [10; 20]) || ~isequal(isKey(n, [20 30]), [true false]), f{end+1} = 'numeric keys'; end
m = insert(n,[20 30],["changed" "c"],"Overwrite",false);
if ~isequal(values(m), ["a";"b";"c"]) || numEntries(n) ~= 2, f{end+1} = 'insert preserves original and existing keys'; end
if ~isequal(lookup(m,[30 40 10],"FallbackValue","none"), ["c" "none" "a"]), f{end+1} = 'lookup fallback'; end
m = remove(insert(m,20,"updated"),10);
pairs = entries(m); rows = entries(m,"struct");
if ~isequal(pairs.Key,[20;30]) || ~isequal(pairs.Value,["updated";"c"]) || rows(2).Key ~= 30, f{end+1} = 'entries after replace and remove'; end
if ~isequal(entries(m,"cell"),{20 "updated";30 "c"}), f{end+1} = 'entries cell'; end
try
    lookup(m,40); f{end+1} = 'missing key accepted';
catch
end
e = dictionary(string.empty, double.empty);
if numEntries(e) ~= 0 || ~isempty(keys(e)), f{end+1} = 'empty dictionary'; end
s0 = string.empty; s1 = string.empty(0, 1); z0 = double.empty; z1 = double.empty(0, 3);
if ~isa(s0, 'string') || ~isequal(size(s0), [0 0]), f{end+1} = 'string.empty'; end
if ~isa(s1, 'string') || ~isequal(size(s1), [0 1]), f{end+1} = 'string.empty(0,1)'; end
if ~isa(z0, 'double') || ~isequal(size(z0), [0 0]), f{end+1} = 'double.empty'; end
if ~isa(z1, 'double') || ~isequal(size(z1), [0 3]), f{end+1} = 'double.empty(0,3)'; end
b0 = logical.empty(1, 0); g0 = single.empty;
if ~islogical(b0) || ~isequal(size(b0), [1 0]) || ~isa(g0, 'single') || ~isempty(g0), f{end+1} = 'logical/single.empty'; end
try
    keys(d, "array"); f{end+1} = 'keys bad option accepted';
catch
end
a = categorical({'red' 'blue' 'pink'}, {'red' 'blue'});
tf = isundefined(a);
if ~islogical(tf) || ~isequal(tf, [false false true]), f{end+1} = 'isundefined'; end
b = categorical({'x'; ''; 'y'});
if ~isequal(isundefined(b), [false; true; false]), f{end+1} = 'isundefined column with empty'; end
a(5) = 'red';
if ~isequal(isundefined(a), [false false true true false]), f{end+1} = 'isundefined after growth'; end
msg = '';
for i = 1:numel(f)
    msg = [msg sprintf('%s', f{i}) ' | '];
end
assert(isempty(f), msg);"#;

/// Round 31 forms: sort, unique and issorted of cell arrays of character
/// vectors agree on one text order (UTF-16 code order, uppercase before
/// lowercase) and on shapes, index outputs and errors.
pub(crate) const ROUND_THIRTY_ONE_FORMS: &str = r#"f = {};
c = {'pear'; 'Apple'; 'fig'; 'apple'; 'Apple'};
[B, I] = sort(c);
if ~isequal(B, {'Apple'; 'Apple'; 'apple'; 'fig'; 'pear'}) || ~isequal(I, [2; 5; 4; 3; 1]), f{end+1} = 'sort cellstr column ties are stable'; end
[B, I] = sort(c, 'descend');
if ~isequal(B, {'pear'; 'fig'; 'apple'; 'Apple'; 'Apple'}) || ~isequal(I, [1; 3; 4; 2; 5]), f{end+1} = 'sort cellstr descend ties are stable'; end
r = {'b', 'B', 'a', 'A', ''};
[B, I] = sort(r);
if ~isequal(B, {'', 'A', 'B', 'a', 'b'}) || ~isequal(I, [5 4 2 3 1]) || ~isequal(size(B), [1 5]) || ~isequal(size(I), [1 5]), f{end+1} = 'sort cellstr row orientation'; end
M = {'b', 'a'; 'd', 'c'; 'a', 'z'};
[B, I] = sort(M, 1, 'descend');
if ~isequal(B, {'d', 'z'; 'b', 'c'; 'a', 'a'}) || ~isequal(I, [2 3; 1 2; 3 1]), f{end+1} = 'sort cellstr matrix dim 1 descend'; end
if ~isequal(sort(M, 2), {'a', 'b'; 'c', 'd'; 'a', 'z'}), f{end+1} = 'sort cellstr matrix dim 2'; end
if ~isequal(sort(M, 3), M), f{end+1} = 'sort cellstr dim beyond ndims'; end
if ~isequal(sort({}), {}) || ~isequal(size(sort(cell(0, 3))), [0 3]), f{end+1} = 'sort empty cell'; end
if ~isequal(sort({'abc', 'ab', 'abd'}), {'ab', 'abc', 'abd'}), f{end+1} = 'sort cellstr prefix order'; end
try
    sort({'a', 1});
    f{end+1} = 'sort mixed cell accepted';
catch
end
try
    sort({'a', {'b'}});
    f{end+1} = 'sort nested cell accepted';
catch
end
try
    sort({"a", 'b'});
    f{end+1} = 'sort cell with string element accepted';
catch
end
s = ["pear" "Apple" "fig" "apple"; "kiwi" "Kiwi" "date" "Date"];
[B, I] = sort(s, 2);
if ~isequal(B, ["Apple" "apple" "fig" "pear"; "Date" "Kiwi" "date" "kiwi"]) || ~isequal(I, [2 4 3 1; 4 2 3 1]), f{end+1} = 'sort string matrix dim 2'; end
[u, ia, ic] = unique(c);
if ~isequal(u, {'Apple'; 'apple'; 'fig'; 'pear'}) || ~isequal(ia, [2; 4; 3; 1]) || ~isequal(ic, [4; 1; 3; 2; 1]), f{end+1} = ['unique cellstr column ' mat2str(ia')]; end
[u, ia, ic] = unique(c, 'last');
if ~isequal(ia, [5; 4; 3; 1]) || ~isequal(ic, [4; 1; 3; 2; 1]), f{end+1} = 'unique cellstr last'; end
[u, ia, ic] = unique(c, 'stable');
if ~isequal(u, {'pear'; 'Apple'; 'fig'; 'apple'}) || ~isequal(ia, [1; 2; 3; 4]) || ~isequal(ic, [1; 2; 3; 4; 2]), f{end+1} = 'unique cellstr stable'; end
u = unique(r);
if ~isequal(u, sort(r)) || ~isequal(size(u), [1 5]), f{end+1} = 'unique cellstr row stays a row and matches sort'; end
u = unique({'b', 'a', 'b'; 'a', 'c', 'c'});
if ~isequal(u, {'a'; 'b'; 'c'}), f{end+1} = 'unique cellstr matrix is a column'; end
if ~isequal(unique(sort(c)), unique(c)), f{end+1} = 'unique and sort agree on cellstr'; end
u = unique({'a', '', 'a', ''});
if ~isequal(u, {'', 'a'}), f{end+1} = 'unique cellstr with empty'; end
if ~isequal(size(unique({})), [0 1]), f{end+1} = 'unique empty cell'; end
try
    unique({'a', 1});
    f{end+1} = 'unique mixed cell accepted';
catch
end
try
    unique({'a'; 'b'}, 'rows');
    f{end+1} = 'unique cellstr rows accepted';
catch
end
if ~issorted(sort(c)) || issorted(c), f{end+1} = 'issorted cellstr'; end
if ~issorted(sort(c, 'descend'), 'descend') || issorted(sort(c, 'descend')), f{end+1} = 'issorted cellstr descend'; end
if ~issorted({'A', 'B', 'a'}) || issorted({'a', 'B'}), f{end+1} = 'issorted cellstr is case-sensitive code order'; end
if ~issorted({'a', 'a', 'b'}) || issorted({'a', 'a', 'b'}, 'strictascend'), f{end+1} = 'issorted cellstr strict'; end
if ~issorted({'a', 'b'; 'c', 'd'}, 1) || issorted({'b', 'a'; 'c', 'd'}, 2) ~= false, f{end+1} = 'issorted cellstr dim'; end
try
    issorted({'a', 1});
    f{end+1} = 'issorted mixed cell accepted';
catch
end
msg = '';
for i = 1:numel(f)
    msg = [msg sprintf('%s', f{i}) ' | '];
end
assert(isempty(f), msg);"#;
