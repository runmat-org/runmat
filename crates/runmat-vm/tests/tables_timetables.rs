use runmat_value::{CellArray, IntegerStorage, Value};

#[path = "support/mod.rs"]
mod test_helpers;
use test_helpers::execute_source;

fn has_bool(vars: &[Value], expected: bool) -> bool {
    vars.iter()
        .any(|value| matches!(value, Value::Bool(value) if *value == expected))
}

fn has_table(vars: &[Value]) -> bool {
    vars.iter()
        .any(|value| matches!(value, Value::Object(object) if object.class_name().is(runmat_types::StaticClassIdentity::new("table"))))
}

fn has_timetable(vars: &[Value]) -> bool {
    vars.iter()
        .any(|value| matches!(value, Value::Object(object) if object.class_name().is(runmat_types::StaticClassIdentity::new("timetable"))))
}

fn has_tensor(vars: &[Value], expected: &[f64]) -> bool {
    vars.iter().any(|value| match value {
        Value::Tensor(tensor) => tensor.materialize_f64() == expected,
        _ => false,
    })
}

fn has_logical_array(vars: &[Value], expected: &[u8]) -> bool {
    vars.iter().any(|value| match value {
        Value::LogicalArray(array) => array.data == expected,
        _ => false,
    })
}

fn has_num(vars: &[Value], expected: f64) -> bool {
    vars.iter().any(
        |value| matches!(value, Value::Num(value) if (*value - expected).abs() <= f64::EPSILON),
    )
}

fn has_integer_storage(vars: &[Value], expected: &IntegerStorage) -> bool {
    vars.iter().any(|value| {
        matches!(value, Value::Tensor(tensor) if tensor.integer_storage() == Some(expected))
    })
}

#[test]
fn table_conversion_surface_executes_from_scripts() {
    let vars = execute_source(
        "T = array2table([1 3; 2 4], 'VariableNames', {'A','B'}); tf = istable(T); A = table2array(T); C = table2cell(T); S = table2struct(T); y = S(2).A; T2 = struct2table(S); H = head(T, 1); U = T.uminus(); negU = table2array(U); P = T.uplus(); p = P.A; assert(isequal(P.A, T.A)); assert(isequal(table2array(uminus(T)), negU)); assert(isequal(table2array(-T), negU)); assert(isequal(table2array(uplus(T)), A)); assert(isequal(table2array(+T), A)); assert(isequal(istabular(T),true)); assert(isequal(istabular(A),false)); assert(isequal(istabular(C),false)); assert(isequal(istabular(S),false));",
    )
    .expect("table conversion script");
    assert!(has_bool(&vars, true));
    assert!(has_table(&vars));
    assert!(has_tensor(&vars, &[1.0, 2.0, 3.0, 4.0]));
    assert!(has_tensor(&vars, &[-1.0, -2.0, -3.0, -4.0]));
    assert!(has_num(&vars, 2.0));
    assert!(vars.iter().any(|value| matches!(
        value,
        Value::Cell(CellArray {
            rows: 2,
            cols: 2,
            ..
        })
    )));
}

#[test]
fn array2table_compiled_surface_preserves_all_integer_classes() {
    let vars = execute_source(
        "a = table2array(array2table(int8([-128 127]))); b = table2array(array2table(int16([-32768 32767]))); c = table2array(array2table(int32([-2147483648 2147483647]))); d = table2array(array2table(int64([-7 9]))); e = table2array(array2table(uint8([0 255]))); f = table2array(array2table(uint16([0 65535]))); g = table2array(array2table(uint32([0 4294967295]))); base = uint64(9007199254740992); h = table2array(array2table(base + uint64([1 2])));",
    )
    .expect("compiled array2table integer conversion");
    for expected in [
        IntegerStorage::I8(vec![-128, 127]),
        IntegerStorage::I16(vec![-32768, 32767]),
        IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
        IntegerStorage::I64(vec![-7, 9]),
        IntegerStorage::U8(vec![0, 255]),
        IntegerStorage::U16(vec![0, 65535]),
        IntegerStorage::U32(vec![0, u32::MAX]),
        IntegerStorage::U64(vec![9_007_199_254_740_993, 9_007_199_254_740_994]),
    ] {
        assert!(
            has_integer_storage(&vars, &expected),
            "missing compiled storage {expected:?}"
        );
    }
}

#[test]
fn array2timetable_compiled_surface_preserves_all_integer_classes() {
    let vars = execute_source(
        "a = table2array(timetable2table(array2timetable(int8([-128 127]), 'SampleRate', int8(2)))); b = table2array(timetable2table(array2timetable(int16([-32768 32767]), 'SampleRate', int16(2)))); c = table2array(timetable2table(array2timetable(int32([-2147483648 2147483647]), 'SampleRate', int32(2)))); d = table2array(timetable2table(array2timetable(int64([-7 9]), 'SampleRate', int64(2)))); e = table2array(timetable2table(array2timetable(uint8([0 255]), 'SampleRate', uint8(2)))); f = table2array(timetable2table(array2timetable(uint16([0 65535]), 'SampleRate', uint16(2)))); g = table2array(timetable2table(array2timetable(uint32([0 4294967295]), 'SampleRate', uint32(2)))); base = uint64(9007199254740992); h = table2array(timetable2table(array2timetable(base + uint64([1 2]), 'SampleRate', uint64(2))));",
    )
    .expect("compiled array2timetable integer conversion");
    for expected in [
        IntegerStorage::I8(vec![-128, 127]),
        IntegerStorage::I16(vec![-32768, 32767]),
        IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
        IntegerStorage::I64(vec![-7, 9]),
        IntegerStorage::U8(vec![0, 255]),
        IntegerStorage::U16(vec![0, 65535]),
        IntegerStorage::U32(vec![0, u32::MAX]),
        IntegerStorage::U64(vec![9_007_199_254_740_993, 9_007_199_254_740_994]),
    ] {
        assert!(
            has_integer_storage(&vars, &expected),
            "missing compiled storage {expected:?}"
        );
    }
}

#[test]
fn array_datastore_compiled_surface_preserves_all_integer_classes() {
    let vars = execute_source(
        "a = arrayDatastore(int8([-128 127]), 'ReadSize', 2, 'OutputType', 'same').Data; b = arrayDatastore(int16([-32768 32767])).Data; c = arrayDatastore(int32([-2147483648 2147483647])).Data; d = arrayDatastore(int64([-7 9])).Data; e = arrayDatastore(uint8([0 255])).Data; f = arrayDatastore(uint16([0 65535])).Data; g = arrayDatastore(uint32([0 4294967295])).Data; base = uint64(9007199254740992); h = arrayDatastore(base + uint64([1 2])).Data;",
    )
    .expect("compiled arrayDatastore integer construction");
    for expected in [
        IntegerStorage::I8(vec![-128, 127]),
        IntegerStorage::I16(vec![-32768, 32767]),
        IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
        IntegerStorage::I64(vec![-7, 9]),
        IntegerStorage::U8(vec![0, 255]),
        IntegerStorage::U16(vec![0, 65535]),
        IntegerStorage::U32(vec![0, u32::MAX]),
        IntegerStorage::U64(vec![9_007_199_254_740_993, 9_007_199_254_740_994]),
    ] {
        assert!(
            has_integer_storage(&vars, &expected),
            "missing compiled storage {expected:?}"
        );
    }
}

#[test]
fn timetable_conversion_surface_executes_from_scripts() {
    let _runmat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source(
        "TT = timetable([1; 2], [10; 20], 'VariableNames', {'X'}); tf = istimetable(TT); H = head(TT, 1); tm = H.Time; T = timetable2table(TT, 'ConvertRowTimes', true); TT2 = table2timetable(T); N = TT.uminus(); negN = N.X; P = TT.uplus(); F = uminus(TT); O = -TT; FP = uplus(TT); OP = +TT; assert(isequal(F.X, negN)); assert(isequal(O.X, negN)); assert(isequal(FP.X, TT.X)); assert(isequal(OP.X, TT.X)); assert(isequal(P.X, TT.X)); assert(isequal(N.Time, TT.Time)); assert(isequal(O.Time, TT.Time)); assert(isequal(F.Time, TT.Time)); assert(isequal(istabular(TT),true)); assert(isequal(istable(TT),false));",
    )
    .expect("timetable conversion script");
    assert!(has_bool(&vars, true));
    assert!(has_table(&vars));
    assert!(has_timetable(&vars));
    assert!(has_tensor(&vars, &[1.0]));
    assert!(has_tensor(&vars, &[-10.0, -20.0]));
}

#[test]
fn istabular_classifies_values_through_compiled_calls() {
    let _strict = runmat_runtime::compatibility::push_runmat_extensions_enabled(false);
    execute_source(
        r#"
R = table([4;5;6], int32([7;8;9]), 'VariableNames', {'A','B'});
R(2,:) = [];
assert(R{end,end} == 9);
R(end+1,:) = {2,int32(3)};
assert(isequal(R.A,[4;6;2]) && isequal(R.B,int32([7;9;3])));
T = table(1);
TT = timetable(seconds([1;2]), [10;20]);
tf = istabular(T);
assert(islogical(tf) && isscalar(tf) && tf);
assert(isequal(istabular(TT), true));
assert(isequal(istabular(table()), true));
assert(isequal(istabular(TT([], :)), true));
tf = istabular([]);
assert(islogical(tf) && isscalar(tf) && ~tf);
assert(isequal(istabular({T, TT}), false));
assert(isa(T, "tabular") && isa(TT, 'tabular'));
assert(isa(table(), "tabular") && isa(TT([], :), "tabular"));
assert(~isa([], "tabular") && ~isa({T, TT}, "tabular"));
assert(isequal(superclasses(T), {'tabular'}));
assert(isequal(superclasses(TT), {'tabular'}));
assert(strcmp(class(checkedTabular(T)), 'table'));
assert(strcmp(class(checkedTabular(TT)), 'timetable'));
mustBeA(T, "tabular");
mustBeA(TT, "tabular");
istabular(T);
function result = checkedTabular(value)
    arguments
        value tabular
    end
    result = value;
end
"#,
    )
    .expect("compiled istabular calls in MATLAB compatibility mode");
}

#[test]
fn tabular_argument_class_rejects_numeric_values() {
    let _strict = runmat_runtime::compatibility::push_runmat_extensions_enabled(false);
    let error = execute_source(
        r#"
result = checkedTabular(1);
function result = checkedTabular(value)
    arguments
        value tabular
    end
    result = value;
end
"#,
    )
    .expect_err("numeric values do not satisfy the abstract tabular class");
    assert_eq!(error.identifier(), Some("RunMat:ArgumentValidationClass"));
}

#[test]
fn tall_gather_preserves_in_memory_source_class_shape_and_values() {
    let _strict = runmat_runtime::compatibility::push_runmat_extensions_enabled(false);
    execute_source(
        r#"
A = uint64(9007199254740992) + uint64([1; 2]);
T = table(A, 'VariableNames', {'Amount'});
TT = timetable(seconds([1; 2]), A, 'VariableNames', {'Amount'});
X = tall(A);
TX = tall(T);
TTX = tall(TT);
DS = arrayDatastore(T, 'ReadSize', 1, 'OutputType', 'same');
TDS = arrayDatastore(TT, 'ReadSize', 2, 'OutputType', 'same');
ADS = arrayDatastore(A, 'ReadSize', 1, 'OutputType', 'same');
DX = tall(DS);
DTX = tall(TDS);
AX = tall(ADS);
assert(strcmp(class(X), 'tall'));
assert(strcmp(class(DX), 'tall'));
A(1) = uint64(0);
[values, tab, times] = gather(X, TX, TTX);
assert(isa(values, 'uint64') && isequal(size(values), [2, 1]));
assert(isequal(values, uint64(9007199254740992) + uint64([1; 2])));
assert(istable(tab) && isequal(tab.Amount, values));
assert(istimetable(times) && isequal(times.Amount, values));
fromTable = gather(DX);
fromTimetable = gather(DTX);
fromArray = gather(AX);
assert(istable(fromTable) && isequal(fromTable.Amount, values));
assert(istimetable(fromTimetable) && isequal(fromTimetable.Amount, values));
assert(isequal(fromArray, values) && isa(fromArray, 'uint64') && ~istabular(fromArray));
assert(istabular(gather(tall(table()))));
"#,
    )
    .expect("compiled in-memory and in-memory datastore tall sources");
}

#[test]
fn tall_extract_preserves_positions_and_global_match_lanes_across_row_chunks() {
    let _strict = runmat_runtime::compatibility::push_runmat_extensions_enabled(false);
    execute_source(
        r#"
S = ["A12b3"; "C4d56"; "E7f89"];
P = digitsPattern(1, Inf);
I = uint16([1;3;4]);
one = tall(arrayDatastore(S, 'ReadSize', 3, 'OutputType', 'same'));
multi = tall(arrayDatastore(S, 'ReadSize', 1, 'OutputType', 'same'));
oneMatches = extract(one, P);
multiMatches = extract(multi, P);
onePositions = extract(one, I);
multiPositions = extract(multi, I);
assert(strcmp(class(oneMatches), 'tall') && strcmp(class(multiMatches), 'tall'));
assert(strcmp(class(onePositions), 'tall') && strcmp(class(multiPositions), 'tall'));
expected = ["12","3"; "4","56"; "7","89"];
assert(isequal(gather(oneMatches), expected));
assert(isequal(gather(multiMatches), expected));
assert(isequal(gather(onePositions), ["A";"d";"8"]));
assert(isequal(gather(multiPositions), extract(S, I)));
assert(isequal(gather(extract(tall(S), 2)), extract(S, 2)));
assert(isequal(gather(extract(multi, "not found")), extract(S, "not found")));
C = {'A12b3','F01g2';'C4d56','H3i45';'E7f89','J6k78'};
CM = tall(arrayDatastore(C, 'ReadSize', 2, 'OutputType', 'same'));
assert(isequal(gather(extract(CM, P)), extract(C, P)));
assert(isequal(gather(extract(CM, 2)), extract(C, 2)));
C3 = reshape({'A12b3','C4d56','E7f89','F01g2','H3i45','J6k78', ...
              'K1l20','L3m45','M6n78','N9o01','P2q34','Q5r67'}, [3 2 2]);
I3 = reshape(uint16([1 3 4 2 3 4 5 4 3 2 4 5]), [3 2 2]);
CM3 = tall(arrayDatastore(C3, 'ReadSize', 2, 'OutputType', 'same'));
matches3 = gather(extract(CM3, P));
assert(isequal(size(matches3), [3 2 2 2]));
assert(isequal(matches3, extract(C3, P)) && strcmp(matches3{3,2,2,2}, '67'));
assert(isequal(gather(extract(CM3, I3)), extract(C3, I3)));
assert(isequal(gather(tail(extract(CM3, P), 2)), tail(matches3, 2)));
assert(isequal(gather(extract(tail(CM3, 2), P)), extract(tail(C3, 2), P)));
S = ["12"; "3x45"];
bad = extract(tall(arrayDatastore(S, 'ReadSize', 1, 'OutputType', 'same')), P);
assert(strcmp(class(bad), 'tall'));
caught = false;
try
    gather(bad);
catch E
    caught = strcmp(E.identifier, 'RunMat:extract:InvalidArgument');
end
assert(caught);
"#,
    )
    .expect("compiled tall extraction defers materialization and preserves global shape");
}

#[test]
fn categorical_dictionary_and_selector_surface_executes_from_scripts() {
    let _runmat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source(
        "C = categorical({'red'; 'blue'; 'red'}); tf = iscategorical(C); O = ordinal({'medium'; 'low'}, {'low','medium','high'}, {'low','medium','high'}); of = isordinal(O); nf = isordinal(C); gtmask = O > 'low'; eqmask = O == 'medium'; lemask = O <= 'medium'; out = [of + 0, nf + 0]; D = dictionary({'a','b'}, {1,2}); R = timerange(1, 3); V = vartype('numeric'); F = rowfilter({'A'}, '@gt0'); DS = arrayDatastore([1; 2]); UI = uitable('Data', [1 2]);",
    )
    .expect("categorical dictionary script");
    assert!(has_bool(&vars, true));
    assert!(has_bool(&vars, false));
    assert!(has_tensor(&vars, &[1.0, 0.0]));
    assert!(has_logical_array(&vars, &[1, 0]));
    assert!(has_logical_array(&vars, &[1, 1]));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Object(object) if object.class_name().is(runmat_types::StaticClassIdentity::new("categorical")))));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Object(object) if object.class_name().is(runmat_types::StaticClassIdentity::new("dictionary")))));
}

#[test]
fn nominal_read_surface_uses_type_directed_and_dotted_methods() {
    execute_source(concat!(
        "A = nominal([3 1 NaN 3], {'low','high','unused'}, [1 3 5]);\n",
        "labels = getlabels(A); assert(isequal(labels, {'low','high','unused'}));\n",
        "assert(isequal(labels,A.getlabels())); B = A([4 3 1]);\n",
        "L = getlevels(A); assert(strcmp(class(L),'nominal')); assert(isequal(size(L),[1 3]));\n",
        "assert(isequal(getlabels(L),getlabels(A.getlevels())));\n",
        "assert(isequal(levelcounts(L),[1 1 1])); assert(isequal(A.levelcounts(),[1 2 0]));\n",
        "assert(isequal(islevel({'unused','absent'},A),logical([1 0])));\n",
        "assert(isequal(islevel([\"low\", \"none\"],A),logical([1 0])));\n",
        "assert(isequal(islevel(['low ';'none'],A),logical([1;0])));\n",
        "D = droplevels(A); assert(isequal(getlabels(D),{'low','high'})); assert(isequal(levelcounts(D),[1 2]));\n",
        "X = A.droplevels('high'); assert(isequal(getlabels(X),{'low','unused'}));\n",
        "assert(isequal(isundefined(X),logical([1 0 1 1]))); assert(isequal(size(X),size(A)));\n",
        "P = addlevels(A,{'next','later'}); assert(isequal(getlabels(P),{'low','high','unused','next','later'}));\n",
        "assert(isequal(levelcounts(P),[1 2 0 0 0])); assert(isequal(isundefined(P),isundefined(A)));\n",
        "Q = setlabels(A,[\"one\",\"two\",\"three\"]);\n",
        "R = A.setlabels({'high','low'},{'low','high'}); assert(isequal(getlabels(R),{'high','low','unused'}));\n",
        "assert(isequal(getlabels(Q),{'one','two','three'})); assert(isequal(levelcounts(R),[1 2 0]));\n",
        "assert(strcmp(class(B),'nominal')); assert(~iscategorical(B));\n",
        "assert(isequal(size(B),[1 3])); assert(isequal(getlabels(B),labels));\n",
        "assert(isequal(isundefined(B),logical([0 1 0])));\n",
        "E = A([]); assert(isempty(E)); assert(isequal(getlabels(E),labels));\n",
        "assert(isequal(size(isundefined(E)),size(E)));\n",
        "last = A(end); assert(isequal(size(last),[1 1]));\n",
        "assert(isequal(getlabels(last),labels));\n",
        "M = reshape(A,[2 2]); assert(strcmp(class(M),'nominal'));\n",
        "assert(isequal(size(M),[2 2])); assert(isequal(getlabels(M),labels));\n",
        "assert(isequal(levelcounts(M),[1 0;1 1;0 0]));\n",
        "assert(isequal(M.levelcounts(single(2)),[0 1 0;1 1 0]));\n",
        "N = reshape(M,[1 2 2]); assert(isequal(levelcounts(N),reshape([1 1 0 0 1 0],[1 3 2])));\n",
        "V = reshape(M,[],1); assert(isequal(size(V),[4 1]));\n",
        "assert(isequal(isundefined(V),logical([0;0;1;0])));\n",
        "assert(isequal(getlabels(V),labels)); assert(isequal(size(A),[1 4]));\n",
        "assert(isequal(levelcounts(V),[1;2;0]));\n",
    ))
    .expect("compiled nominal method selection, read indexing, and reshape");
}

#[test]
fn dictionary_compiled_surface_preserves_wide_integer_keys_and_scalar_expansion() {
    let vars = execute_source(
        "base = uint64(9007199254740992); keys = base + uint64([1 2 1]); D = dictionary(keys, int16(7)); x = D(base + uint64(2)); column = D(base + uint64([2; 1])); D(base + uint64([1 2])) = int16(9); y = D(base + uint64(1)); D(base + uint64(2)) = [];",
    )
    .expect("compiled exact integer dictionary construction and mutation");
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Int(runmat_value::IntValue::I16(7)))));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Int(runmat_value::IntValue::I16(9)))));
    assert!(vars.iter().any(|value| {
        matches!(
            value,
            Value::Tensor(tensor)
                if tensor.shape() == [2, 1]
                    && tensor.integer_storage()
                        == Some(&runmat_value::IntegerStorage::I16(vec![7, 7]))
        )
    }));
    let dictionary = vars
        .iter()
        .find_map(|value| match value {
            Value::Object(object)
                if object
                    .class_name()
                    .is(runmat_types::StaticClassIdentity::new("dictionary")) =>
            {
                Some(object)
            }
            _ => None,
        })
        .expect("dictionary result");
    let Value::Cell(keys) = dictionary.properties().get("Keys").unwrap() else {
        panic!("dictionary keys");
    };
    assert_eq!(keys.data().len(), 1);
    assert_eq!(
        keys.data()[0],
        Value::Int(runmat_value::IntValue::U64(9_007_199_254_740_993))
    );
}

#[test]
fn categorical_compiled_surface_preserves_exact_integer_identity_and_flags() {
    let vars = execute_source(
        "base = uint64(9007199254740992); C = categorical(base + uint64([1 2]), base + uint64([2 1]), {'two','one'}, 'Ordinal', uint8(1)); tf = isordinal(C);",
    )
    .expect("compiled categorical integer construction");
    assert!(has_bool(&vars, true));
    let object = vars
        .iter()
        .find_map(|value| match value {
            Value::Object(object)
                if object
                    .class_name()
                    .is(runmat_types::StaticClassIdentity::new("categorical")) =>
            {
                Some(object)
            }
            _ => None,
        })
        .expect("categorical object");
    match object.properties().get("Codes").expect("codes") {
        Value::Tensor(codes) => assert_eq!(codes.materialize_f64(), vec![2.0, 1.0]),
        other => panic!("expected categorical codes, got {other:?}"),
    }
    match object.properties().get("Categories").expect("categories") {
        Value::StringArray(categories) => assert_eq!(categories.data(), vec!["two", "one"]),
        other => panic!("expected categorical names, got {other:?}"),
    }
}
