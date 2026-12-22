use super::*;
use futures::executor::block_on;

fn write(dir: &Path, path: &str, text: &str) {
    let full = dir.join(path);
    std::fs::create_dir_all(full.parent().unwrap()).unwrap();
    std::fs::write(full, text).unwrap();
}

fn call(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    let args = crate::execution::RootedValues::new(args)
        .expect("ordinary import fixture arguments")
        .into();
    block_on(import_from_builtin(args))
}

#[test]
fn named_and_whole_file_imports_read_values_in_si_units() {
    let dir = tempfile::tempdir().unwrap();
    write(
        dir.path(),
        "lib/shop.module",
        "material oak = { mass_density = 700 kg/m^3 }\ninput wall_t : length = 3 mm\n",
    );
    let module = dir.path().join("lib/shop.module");
    let from = Value::string(module.to_string_lossy().replace('\\', "/"));
    let wall = call(vec![from.clone(), Value::string("wall_t".to_string())]).unwrap();
    assert_eq!(wall, Value::Num(0.003));
    let shop = call(vec![from.clone()]).unwrap();
    let Value::Struct(shop) = shop else {
        panic!("a whole-file import is a struct")
    };
    assert!(shop.fields.get("ok").is_none());
    let Some(Value::Struct(oak)) = shop.fields.get("oak") else {
        panic!("oak is a struct")
    };
    assert_eq!(oak.fields.get("mass_density"), Some(&Value::Num(700.0)));
    let err = call(vec![from, Value::string("wal_t".to_string())]).unwrap_err();
    assert!(
        err.message().contains("did you mean `wall_t`"),
        "{}",
        err.message()
    );
    let missing = dir.path().join("lib/none.module");
    let err = call(vec![
        Value::string(missing.to_string_lossy().replace('\\', "/")),
        Value::string("oak".to_string()),
    ])
    .unwrap_err();
    assert!(err.message().contains("no file"), "{}", err.message());
}

fn import(dir: &Path, file: &str) -> runmat_value::ObjectInstance {
    let path = dir.join(file).to_string_lossy().replace('\\', "/");
    let Value::Object(s) = call(vec![Value::string(path)]).unwrap() else {
        panic!("expected a design object");
    };
    s
}

#[test]
fn unavailable_or_failed_geometry_keeps_inputs_readable() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "broken.part", "part broken {\n    input width : length = 3 mm\n    feature bad = extrude(profile = sketch.missing, distance = 1 mm)\n}\n");
    let broken = import(dir.path(), "broken.part");
    let Some(Value::Struct(inputs)) = broken.property("inputs") else {
        panic!()
    };
    assert_eq!(si(inputs.fields.get("width")), Some(&Value::Num(0.003)));
    assert_eq!(broken.property("ok"), Some(&Value::Bool(false)));
    let native = cfg!(all(not(target_arch = "wasm32"), feature = "occt-native"));
    assert_eq!(broken.property("available"), Some(&Value::Bool(native)));
    assert!(
        matches!(broken.property("diagnostic_count"), Some(Value::Num(n)) if (*n > 0.0) == native)
    );
    assert!(broken.property("area").is_none());
}

#[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
#[test]
fn geometry_at_defaults_reports_regions_and_nested_placements_in_si() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    write(
        dir,
        "puck.part",
        r#"part puck {
    sketch s on origin.xy {
        c = circle(center = [0 mm, 0 mm], radius = 7 mm)
    }
    feature puck = extrude(profile = sketch.s, distance = 5 mm)
    region top : face = { select = [feature.puck.face.end], expect = exactly_one }
    output puck = { body = feature.puck.body }
}
"#,
    );
    write(
        dir,
        "tray.assembly",
        r#"import { puck } from "./puck.part"
assembly tray {
    instance disc : puck = {
        placement = offset(translation = [0 mm, 25 mm, 0 mm])
    }
}
"#,
    );
    write(
        dir,
        "rack.assembly",
        r#"import { tray } from "./tray.assembly"
assembly rack {
    input shift : length = 100 mm
    instance shelf : tray = {
        placement = offset(translation = [input.shift, 0 mm, 0 mm])
    }
}
"#,
    );
    let puck = import(dir, "puck.part");
    assert_eq!(puck.property("ok"), Some(&Value::Bool(true)));
    assert_eq!(
        puck.property("units"),
        Some(&Value::string("SI".to_owned()))
    );
    assert!(puck.property("mass").is_none());
    let Some(Value::Struct(areas)) = puck.property("region_areas") else {
        panic!()
    };
    let close = |value: Option<&Value>, expected: f64| {
        let value = si(value);
        assert!(
            matches!(value, Some(Value::Num(x)) if (x - expected).abs() < 1e-9),
            "{value:?} vs {expected}"
        );
    };
    let top = std::f64::consts::PI * 0.007_f64.powi(2);
    let area = 2.0 * std::f64::consts::PI * 0.007 * 0.012;
    close(areas.fields.get("top"), top);
    close(puck.property("area"), area);
    close(puck.property("volume"), top * 0.005);
    let rack = import(dir, "rack.assembly");
    for x in [25., 75., 25.] {
        let args = crate::execution::RootedValues::new(vec![
            Value::Object(rack.clone()),
            Value::string("shift".into()),
            Value::string(format!("{x} mm")),
        ])
        .unwrap();
        let Value::Object(point) = block_on(design_run_builtin(args.into())).unwrap() else {
            panic!()
        };
        let Some(Value::StructArray(rows)) = point.property("occurrences") else {
            panic!("{point:?}")
        };
        let row = rows.get_linear(1).unwrap();
        let Some(Value::Tensor(t)) = row.fields.get("world") else {
            panic!()
        };
        assert!((t.as_f64_slice().unwrap()[12] - x / 1000.).abs() < 1e-10);
    }
    assert_eq!(rack.property("ok"), Some(&Value::Bool(true)), "{rack:?}");
    close(rack.property("area"), area);
    let Some(Value::StructArray(rows)) = rack.property("occurrences") else {
        panic!()
    };
    assert_eq!(rows.shape(), &[2, 1]);
    let row = rows.get_linear(1).unwrap();
    assert_eq!(
        row.fields.get("name"),
        Some(&Value::string("disc".to_owned()))
    );
    assert_eq!(
        row.fields.get("path"),
        Some(&Value::string("shelf/disc".to_owned()))
    );
    assert!(text_argument(row.fields.get("file").unwrap())
        .unwrap()
        .ends_with("/puck.part"));
    for (field, x) in [("local", 0.0), ("world", 0.1)] {
        let Some(Value::Tensor(t)) = row.fields.get(field) else {
            panic!()
        };
        assert_eq!(t.shape(), &[4, 4]);
        assert_eq!(
            t.as_f64_slice().unwrap(),
            &[1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., x, 0.025, 0., 1.]
        );
    }
    let Some(Value::Tensor(b)) = row.fields.get("bbox") else {
        panic!()
    };
    assert_eq!(b.shape(), &[2, 3]);
    for (actual, expected) in b
        .as_f64_slice()
        .unwrap()
        .iter()
        .zip([0.093, 0.107, 0.018, 0.032, 0., 0.005])
    {
        assert!((actual - expected).abs() < 1e-6, "{b:?}");
    }
    assert_eq!(
        rows.get_linear(0).unwrap().fields.get("bbox"),
        row.fields.get("bbox")
    );
    assert_eq!(si(rack.property("bbox")), row.fields.get("bbox"));
}

fn si(value: Option<&Value>) -> Option<&Value> {
    match value? {
        Value::Object(q) => q.property("si"),
        _ => None,
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
#[test]
fn named_part_regenerates_without_mutating_the_import() {
    let dir = tempfile::tempdir().unwrap();
    let source = r#"part disc {
    input h : length = 5 mm
    sketch s on origin.xy {
        c = circle(center = [0 mm, 0 mm], radius = 7 mm)
    }
    feature disc = extrude(profile = sketch.s, distance = input.h)
    output disc = { body = feature.disc.body }
}
"#;
    write(dir.path(), "disc.part", source);
    let path = dir.path().join("disc.part");
    let original = call(vec![
        Value::string(path.to_string_lossy().into_owned()),
        Value::string("disc".into()),
    ])
    .unwrap();
    for h in [2., 8., 2.] {
        let args = crate::execution::RootedValues::new(vec![
            original.clone(),
            Value::string("h".into()),
            Value::string(format!("{h} mm")),
        ])
        .unwrap();
        let Value::Object(p) = block_on(design_run_builtin(args.into())).unwrap() else {
            panic!()
        };
        assert!(
            matches!(si(p.property("volume")),Some(Value::Num(n)) if (n-std::f64::consts::PI*0.007_f64.powi(2)*h*0.001).abs()<1e-12),
            "{p:?}"
        );
        assert!(p.property("mass_issue").is_some());
        let Some(Value::Struct(outputs)) = p.property("outputs") else {
            panic!()
        };
        let Some(Value::Object(body)) = outputs.fields.get("disc") else {
            panic!()
        };
        assert_eq!(si(body.property("volume")), si(p.property("volume")));
    }
    assert_eq!(std::fs::read_to_string(path).unwrap(), source);
}

#[test]
fn script_member_access_keeps_imported_values_read_only() {
    use crate::object::resolve::{load_member, store_member};
    let dir = tempfile::tempdir().unwrap();
    write(
        dir.path(),
        "p.part",
        "part p {\n input width : length = 3 mm\n}\n",
    );
    let value = Value::Object(import(dir.path(), "p.part"));
    let group = block_on(load_member(value.clone(), "inputs".into(), false, None)).unwrap();
    let width = block_on(load_member((*group).clone(), "width".into(), false, None)).unwrap();
    let n = block_on(load_member((*width).clone(), "si".into(), false, None)).unwrap();
    assert_eq!(*n, Value::Num(0.003));
    assert!(block_on(store_member(
        value,
        "inputs".into(),
        Value::Num(9.),
        None,
        |_, _| {}
    ))
    .is_err());
}

#[test]
fn study_import_needs_a_runner_only_at_execution() {
    let dir = tempfile::tempdir().unwrap();
    write(
        dir.path(),
        "beam.fea",
        "study beam {\n input width : length { default = 3 mm }\n}\n",
    );
    let study = Value::Object(import(dir.path(), "beam.fea"));
    let args = crate::execution::RootedValues::new(vec![study]).unwrap();
    let err = block_on(design_run_builtin(args.into())).unwrap_err();
    assert!(
        err.message().contains("host study runner") || err.message().contains("cannot execute"),
        "{}",
        err.message()
    );
}
