use super::*;
use runmat_types::{ClassIdentity, MemberAccess, MethodName};

fn register_source_constructor(session: &RunMatSession, class_name: &str) {
    let class = ClassIdentity::new(class_name).expect("class identity");
    let leaf = class
        .qualified_name()
        .0
        .last()
        .expect("class leaf")
        .0
        .clone();
    let method = MethodName::from(leaf.as_str());
    let mut methods = std::collections::HashMap::new();
    methods.insert(
        method.clone(),
        runmat_runtime::class_registry::RuntimeMethod {
            display: None,
            name: method,
            is_static: false,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: format!("{class_name}.{leaf}"),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Constructor,
        },
    );
    let _selected = session.runtime_context().enter();
    runmat_runtime::class_registry::register_class(runmat_runtime::class_registry::RuntimeClass {
        display: None,
        name: class,
        parent: None,
        properties: std::collections::HashMap::new(),
        methods,
        events: std::collections::HashMap::new(),
    });
}

#[test]
fn registered_plain_and_package_sources_execute_their_exact_constructor_bodies() {
    crate::tests::with_filesystem_and_gc(|| {
        let directory = tempfile::TempDir::new().expect("constructor source directory");
        let package = directory.path().join("+pkg");
        std::fs::create_dir(&package).expect("package source directory");
        std::fs::write(
            directory.path().join("SourceCtor.m"),
            "classdef SourceCtor < handle\n methods\n function obj = SourceCtor()\n global source_ctor_witness;\n source_ctor_witness = obj;\n end\n end\nend",
        )
        .expect("plain class source");
        std::fs::write(
            package.join("PackageCtor.m"),
            "classdef PackageCtor < handle\n methods\n function obj = PackageCtor()\n global package_ctor_witness;\n package_ctor_witness = obj;\n end\n end\nend",
        )
        .expect("package class source");
        std::fs::write(
            directory.path().join("ImplicitBase.m"),
            "classdef ImplicitBase < handle & matlab.mixin.Heterogeneous\n properties\n n=2;\n end\n methods\n function obj=ImplicitBase()\n obj.n=obj.n+5;\n end\n function copyTo(obj,peer)\n peer.n=obj.n;\n end\n end\nend",
        ).expect("base source");
        std::fs::write(
            directory.path().join("ImplicitChild.m"),
            "classdef ImplicitChild < ImplicitBase\nend",
        )
        .expect("derived source");
        std::fs::write(
            directory.path().join("ImplicitPeer.m"),
            "classdef ImplicitPeer < ImplicitBase\nend",
        )
        .expect("derived source");
        std::fs::write(
            directory.path().join("UnrelatedPeer.m"),
            "classdef UnrelatedPeer < handle & matlab.mixin.Heterogeneous\nend",
        )
        .expect("unrelated source");
        let _cwd = crate::tests::push_cwd(directory.path());

        let mut cold = RunMatSession::with_options(false, false).expect("VM session");
        let outcome = crate::execute_text_request_for_testing(
            &mut cold, "x=feval('ImplicitChild'); assert(x.n==7); f=str2func('ImplicitChild'); y=f(); assert(y.n==7); z=ImplicitPeer(); x.n=9; x.copyTo(z); assert(z.n==9);
            a=x; a(1)=z; assert(isa(a,'ImplicitPeer'));
            a(2)=x; assert(strcmp(class(a),'ImplicitBase'));
            a(3)=z; assert(isa(a(2),'ImplicitChild')); z.n=13; assert(a(1).n==13 && a(3).n==13);
            b=[x z]; assert(strcmp(class(b),'ImplicitBase')); b([1 2])=a([1 2]); assert(b(1).n==13);
            b([1 2])=[]; assert(isempty(b)); b(end+1)=x; assert(b(1).n==9);
            c=[x y]; c([1 2])=[]; c(end+1)=z; assert(c(1).n==13);
            other=UnrelatedPeer(); rejected=false; try; a(2)=other; catch; rejected=true; end; assert(rejected && a(2).n==9);",
        ).expect("default constructor source execution");
        assert!(
            outcome.error.is_none(),
            "default constructor failed: {outcome:?}"
        );
        drop(cold);

        for (class_name, global_name, expression) in [
            (
                "SourceCtor",
                "source_ctor_witness",
                "object = SourceCtor();",
            ),
            (
                "pkg.PackageCtor",
                "package_ctor_witness",
                "object = pkg.PackageCtor();",
            ),
        ] {
            let mut session = RunMatSession::with_options(false, false).expect("VM session");
            register_source_constructor(&session, class_name);
            let outcome = crate::execute_text_request_for_testing(&mut session, expression)
                .expect("constructor source execution");
            assert!(!outcome.used_jit, "constructor must run through VM");
            assert!(
                outcome.error.is_none(),
                "constructor body failed: {outcome:?}"
            );
            let object = block_on(session.materialize_variable(
                crate::workspace::WorkspaceMaterializeTarget::Name("object".into()),
                crate::workspace::WorkspaceMaterializeOptions::default(),
            ))
            .expect("returned constructor object");
            let Value::HandleObject(returned) = object.value else {
                panic!("constructor must return its object")
            };
            assert_eq!(
                returned.class_name,
                ClassIdentity::new(class_name).expect("class identity")
            );
            let Some(Value::HandleObject(observed)) = session
                .runtime_context()
                .session_global_value(global_name)
                .expect("session global authority")
            else {
                panic!(
                    "constructor body did not publish its instance; session globals={:?}, witness={:?}",
                    session.runtime_context().session_global_names(),
                    session.runtime_context().session_global_value(global_name)
                )
            };
            assert_eq!(returned.target, observed.target);
        }
    });
}

#[test]
fn registered_source_mismatch_cannot_execute_an_ordinary_same_named_function() {
    crate::tests::with_filesystem_and_gc(|| {
        let directory = tempfile::TempDir::new().expect("mismatched constructor source directory");
        std::fs::write(
            directory.path().join("MismatchCtor.m"),
            "function obj = MismatchCtor()\n global constructor_mismatch_effect;\n constructor_mismatch_effect = 1;\n obj = 1;\nend",
        )
        .expect("ordinary same-named source");
        let _cwd = crate::tests::push_cwd(directory.path());
        let mut session = RunMatSession::with_options(false, false).expect("VM session");
        register_source_constructor(&session, "MismatchCtor");
        let outcome =
            crate::execute_text_request_for_testing(&mut session, "object = MismatchCtor();")
                .expect("source mismatch execution");
        assert_eq!(
            outcome.error.as_ref().and_then(|error| error.identifier()),
            Some("RunMat:ConstructorSourceMismatch")
        );
        assert!(
            session
                .runtime_context()
                .session_global_value("constructor_mismatch_effect")
                .expect("session global authority")
                .is_none(),
            "ordinary function must not execute before constructor proof"
        );
    });
}
