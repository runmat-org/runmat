use super::*;
use runmat_value::{CellArray, CharArray, ObjectInstance, StructValue};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn graphics_all_and_bare_close_never_claim_tcp_scope() {
    assert!(futures::executor::block_on(close_if_network_targets(
        None,
        crate::call::FunctionArgumentView::from_slice(&[])
    ))
    .unwrap()
    .is_none());
    assert!(futures::executor::block_on(close_if_network_targets(
        None,
        crate::call::FunctionArgumentView::from_slice(&[Value::String("all".into())])
    ))
    .unwrap()
    .is_none());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn scalar_selector_compatibility_precedes_browser_target_rejection() {
    let trailing = Value::CharArray(
        CharArray::from_unicode_scalars_with_shape("clients".chars().collect(), vec![1, 7, 1])
            .expect("trailing singleton"),
    );
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = futures::executor::block_on(close_if_network_targets(
            None,
            crate::call::FunctionArgumentView::from_slice(std::slice::from_ref(&trailing)),
        ))
        .expect_err("selector extension is rejected before target service");
        assert_eq!(
            error.identifier(),
            CLOSE_NETWORK_SELECTOR_EXTENSION.error_identifier
        );
    }
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    #[cfg(target_arch = "wasm32")]
    {
        let error = futures::executor::block_on(close_if_network_targets(None, &[trailing]))
            .expect_err("native TCP is unavailable in browser");
        assert_eq!(
            error.identifier(),
            runmat_builtins::NET_ERROR_UNSUPPORTED_TARGET.identifier
        );
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = trailing;
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn forged_tcp_class_and_legacy_struct_reject_before_service() {
    let forged = Value::Object(ObjectInstance::new(TCPCLIENT_CLASS));
    let error = futures::executor::block_on(close_if_network_targets(
        None,
        crate::call::FunctionArgumentView::from_slice(&[forged]),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:close:InvalidHandle"));
    let legacy = Value::Struct(StructValue::new());
    let error = futures::executor::block_on(close_if_network_targets(
        None,
        crate::call::FunctionArgumentView::from_slice(&[legacy]),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:close:InvalidHandle"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn nested_invalid_tcp_container_has_no_partial_close() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let cell = CellArray::new(
        vec![
            Value::String("clients".into()),
            Value::Object(ObjectInstance::new(TCPSERVER_CLASS)),
        ],
        1,
        2,
    )
    .unwrap();
    let error = futures::executor::block_on(close_if_network_targets(
        None,
        crate::call::FunctionArgumentView::from_slice(&[Value::Cell(cell)]),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:close:InvalidHandle"));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn native_service_closes_exact_session_objects_and_preserves_second_status() {
    use crate::context::{
        RuntimeServicePorts, RuntimeTcpBind, RuntimeTcpByteOrder, RuntimeTcpConnect,
        RuntimeTcpInvocation, RuntimeTcpService,
    };
    use crate::tcp::NativeTcpService;
    use std::rc::Rc;

    let driver = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("isolated TCP driver");
    let service = Rc::new(NativeTcpService::new(driver.handle().clone()));
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_tcp(service.clone()));
    let server = driver
        .block_on(service.bind(
            RuntimeTcpInvocation::from_context(Some(&runtime)),
            RuntimeTcpBind {
                address: "127.0.0.1".into(),
                port: 0,
                io_timeout: None,
                byte_order: RuntimeTcpByteOrder::Little,
            },
        ))
        .expect("bind");
    let client = driver
        .block_on(service.connect(
            RuntimeTcpInvocation::from_context(Some(&runtime)),
            RuntimeTcpConnect {
                host: "127.0.0.1".into(),
                port: server.local_addr.port(),
                connect_timeout: Some(std::time::Duration::from_secs(2)),
                io_timeout: None,
                byte_order: RuntimeTcpByteOrder::Little,
            },
        ))
        .expect("connect");
    let client =
        Value::Object(ObjectInstance::new(TCPCLIENT_CLASS).with_tcp_authority(client.authority));
    let other_session =
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
            .with_service_ports(RuntimeServicePorts::default().with_tcp(service.clone()));
    assert!(driver
        .block_on(close_if_network_targets(
            Some(&other_session),
            crate::call::FunctionArgumentView::from_slice(std::slice::from_ref(&client))
        ))
        .is_err());
    let foreign = driver
        .block_on(service.connect(
            RuntimeTcpInvocation::from_context(Some(&other_session)),
            RuntimeTcpConnect {
                host: "127.0.0.1".into(),
                port: server.local_addr.port(),
                connect_timeout: Some(std::time::Duration::from_secs(2)),
                io_timeout: None,
                byte_order: RuntimeTcpByteOrder::Little,
            },
        ))
        .expect("second session connects");
    let foreign =
        Value::Object(ObjectInstance::new(TCPCLIENT_CLASS).with_tcp_authority(foreign.authority));
    let error = driver
        .block_on(close_if_network_targets(
            Some(&runtime),
            crate::call::FunctionArgumentView::from_slice(&[client.clone(), foreign.clone()]),
        ))
        .expect_err("later foreign target must not replay or roll back earlier close");
    assert!(error.message().contains("TCP close failed"));
    assert_eq!(
        driver
            .block_on(close_if_network_targets(
                Some(&runtime),
                crate::call::FunctionArgumentView::from_slice(std::slice::from_ref(&client))
            ))
            .unwrap(),
        Some(0.0),
    );
    assert_eq!(
        driver
            .block_on(close_if_network_targets(
                Some(&runtime),
                crate::call::FunctionArgumentView::from_slice(&[client])
            ))
            .unwrap(),
        Some(0.0)
    );
    assert_eq!(
        driver
            .block_on(close_if_network_targets(
                Some(&other_session),
                crate::call::FunctionArgumentView::from_slice(&[foreign])
            ))
            .unwrap(),
        Some(1.0),
    );
}
