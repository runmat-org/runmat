use super::*;
use runmat_types::standard;

#[test]
fn standard_runtime_methods_preserve_canonical_members_and_callables() {
    for class in [
        standard::GPU_ARRAY,
        standard::PATTERN,
        standard::DURATION,
        standard::DATETIME,
        standard::CALENDAR_DURATION,
        standard::DL_ARRAY,
        standard::BUILD_FILE_COLLECTION,
    ] {
        let declaration = runmat_builtins::standard_class_declaration(&class.owned()).unwrap();
        let methods = standard_runtime_methods(class);
        assert_eq!(methods.len(), declaration.methods.len());
        for declared in declaration.methods {
            let actual = &methods[&declared.name];
            assert_eq!(actual.name, declared.name);
            assert_eq!(actual.is_static, declared.is_static);
            assert_eq!(actual.is_abstract, declared.attributes.is_abstract);
            assert_eq!(actual.is_sealed, declared.attributes.is_sealed);
            assert_eq!(actual.access, declared.attributes.access);
            assert_eq!(actual.display, Some(declared.display_attributes()));
            assert_eq!(
                actual.implicit_class_argument,
                declared.implicit_class_argument
            );
            assert_eq!(
                actual.function_name,
                declared.callable.display_name().unwrap()
            );
        }
    }
}
