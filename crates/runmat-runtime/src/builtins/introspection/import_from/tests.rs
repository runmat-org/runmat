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
