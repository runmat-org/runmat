use super::*;

#[test]
fn caffe_deploy_filters_to_test_without_rewriting_earlier_blob_producers() {
    let plan = deploy(br#"
        # Import always selects TEST; level and stages constrain layer rules.
        name: "branch" "\x2d" 'fixture'
        state < phase: TRAIN; level: 2; stage: "deploy" >
        layer [
          {name:"image" type:"Input" top:"x" input_param {shape: {dim:[1,3,8,8]}}},
          {name:"train" type:"Data" top:"train" include {phase:TRAIN}
            transform_param {mean_file:"never-read.binaryproto"}},
          {name:"before" type:"ReLU" bottom:"x" top:"before"
            include {phase:TRAIN} include {phase:TEST min_level:2 stage:"deploy" not_stage:"render"}},
          {name:"replace" type:"ReLU" bottom:"x" top:"x" relu_param {negative_slope:0.125}},
          {name:"excluded" type:"Unknown" exclude {phase:TEST}},
          {name:"after" type:"Softmax" bottom:"x" top:"after" softmax_param {axis:-1}},
          {name:"sum" type:"Eltwise" bottom:["before","after"] top:"y" eltwise_param {operation:SUM coeff:[1,0.5]}},
          {name:"concat" type:"Concat" bottom:["before","after"] top:"z" concat_param {concat_dim:1}}
        ]
    "#).unwrap();
    assert_eq!(plan.name.as_deref(), Some("branch-fixture"));
    assert_eq!(
        plan.nodes
            .iter()
            .map(|node| node.name.as_ref())
            .collect::<Vec<_>>(),
        ["image", "before", "replace", "after", "sum", "concat"]
    );
    let nodes = &plan.nodes;
    assert!(matches!(&nodes[0].operation, Op::Input { shapes }
        if shapes.as_slice() == [Some(ops::ImageShape([1,3,8,8]))]));
    assert!(matches!(
        nodes[1].operation,
        Op::Relu {
            negative_slope: 0.0
        }
    ));
    assert!(matches!(
        nodes[2].operation,
        Op::Relu {
            negative_slope: 0.125
        }
    ));
    assert_eq!(nodes[1].inputs, [Producer { node: 0, port: 0 }]);
    assert_eq!(nodes[2].inputs, [Producer { node: 0, port: 0 }]);
    assert_eq!(nodes[2].outputs[0], "x");
    assert_eq!(nodes[3].inputs, [Producer { node: 2, port: 0 }]);
    assert!(matches!(nodes[3].operation, Op::Softmax { axis: -1 }));
    assert_eq!(
        nodes[4].inputs,
        [Producer { node: 1, port: 0 }, Producer { node: 3, port: 0 }]
    );
    assert!(
        matches!(&nodes[4].operation, Op::Sum { coefficients } if coefficients.as_slice() == [1.0, 0.5])
    );
    assert!(matches!(nodes[5].operation, Op::Concat { axis: 1 }));
    assert_eq!(
        plan.outputs,
        [Producer { node: 4, port: 0 }, Producer { node: 5, port: 0 }]
    );
    assert!(!plan.is_sequential());
}

#[test]
fn caffe_deploy_retains_sequential_image_and_parameter_controls() {
    let plan = deploy(
        br#"
        input:"x" input_dim:[1,4,12,12]
        layer {name:"conv" type:"Convolution" bottom:"x" top:"features"
          convolution_param {num_output:0x4 kernel_h:3 kernel_w:5 stride:[2,3]
          pad:1 dilation:[2,1] group:2 bias_term:false axis:-3}}
        layer {name:"pool" type:"Pooling" bottom:"features" top:"pool"
          pooling_param <pool:AVE kernel_size:2 stride:2 pad:0>}
        layer {name:"drop" type:"Dropout" bottom:"pool" top:"pool"
          dropout_param {dropout_ratio:.25}}
        layer {name:"dense" type:"InnerProduct" bottom:"pool" top:"scores"
          inner_product_param {num_output:3 transpose:true axis:-1}}
    "#,
    )
    .unwrap();
    assert!(plan.is_sequential());
    assert!(matches!(&plan.nodes[0].operation, Op::Input { shapes }
        if shapes.as_slice() == [Some(ops::ImageShape([1,4,12,12]))]));
    assert!(matches!(
        plan.nodes[1].operation,
        Op::Convolution {
            outputs: 4,
            kernel: [3, 5],
            stride: [2, 3],
            pad: [1, 1],
            dilation: [2, 1],
            groups: 2,
            bias: false
        }
    ));
    assert!(matches!(
        plan.nodes[2].operation,
        Op::Pooling {
            average: true,
            kernel: Some([2, 2]),
            stride: [2, 2],
            pad: [0, 0]
        }
    ));
    // The dilated 3x5 kernel has a 5x5 extent. Convolution floors its
    // stride quotient, while Caffe Pooling rounds up a partial H window.
    assert_eq!(
        plan.nodes[1].image_shapes,
        [Some(ops::ImageShape([1, 4, 5, 4]))]
    );
    assert_eq!(
        plan.nodes[2].image_shapes,
        [Some(ops::ImageShape([1, 4, 3, 2]))]
    );
    assert_eq!(plan.nodes[3].image_shapes, plan.nodes[2].image_shapes);
    assert!(matches!(
        plan.nodes[3].operation,
        Op::Dropout { probability: 0.25 }
    ));
    assert!(matches!(
        plan.nodes[4].operation,
        Op::InnerProduct {
            outputs: 3,
            bias: true,
            transpose: true,
            axis: -1
        }
    ));
    let deferred = deploy(br#"input:"x""#).unwrap();
    assert!(
        matches!(&deferred.nodes[0].operation, Op::Input { shapes } if shapes.as_slice() == [None])
    );
}

#[test]
fn caffe_deploy_rejects_malformed_or_unsupported_graphs_without_publication() {
    for (extension, detail) in [
        (
            r#"layer { name:"n" type:"ReLU" bottom:"later" top:"y" }"#,
            "layer bottom has no earlier TEST-phase producer",
        ),
        (
            r#"layer { name:"n" type:"Input" top:"x" }"#,
            "top repeats an existing blob outside its in-place slot",
        ),
        (
            r#"layer { name:"n" type:"Input" top:["z","z"] }"#,
            "layer repeats a top blob name",
        ),
        (
            r#"layer { name:"n" type:"Python" bottom:"x" top:"y" }"#,
            "unsupported active Caffe layer type",
        ),
        (
            r#"layer { name:"n" type:"ReLU" bottom:"x" top:"y" include {} exclude {} }"#,
            "layer cannot have both include and exclude rules",
        ),
        (
            r#"layer { name:"n" type:"Pooling" bottom:"x" top:"y" pooling_param {global_pooling:true kernel_size:3} }"#,
            "Pooling requires either a local kernel or valid global pooling geometry",
        ),
        (
            r#"layer { name:"n" type:"Pooling" bottom:"x" top:"y" pooling_param {kernel_size:3 pad:3} }"#,
            "Pooling padding must be smaller than its kernel",
        ),
        (
            r#"layer { name:"n" type:"Pooling" bottom:"x" top:"y" pooling_param {pool:STOCHASTIC kernel_size:2} }"#,
            "only maximum and average Pooling are supported",
        ),
        (
            r#"layer { name:"n" type:"Pooling" bottom:"x" top:["y","mask"] pooling_param {kernel_size:2} }"#,
            "layer input/output count is unsupported",
        ),
        (
            r#"layer { name:"n" type:"Data" include {phase:TRAIN} example: 1broken }"#,
            "invalid or oversized numeric token",
        ),
        (
            r#"layer { name:"n" type:"ReLU" bottom:"x" top:"y" >"#,
            "expected a field name or matching message close",
        ),
    ] {
        let source = format!("input:\"x\"\n{extension}");
        let error = deploy(source.as_bytes()).unwrap_err();
        assert_eq!(error.detail, detail);
        assert!(error.at < source.len());
    }
    let nested = format!("{}{}", "layer {".repeat(18), "}".repeat(18));
    let nested = deploy(nested.as_bytes()).unwrap_err();
    assert_eq!(
        nested.detail,
        "message nesting exceeds the deployment limit"
    );
    assert_eq!(nested.kind, text::ErrorKind::Limit);
    let oversized = format!(
        r#"input:"x" {}"#,
        "layer {include {phase:TRAIN}}".repeat(MAX_LAYERS + 1)
    );
    assert_eq!(
        deploy(oversized.as_bytes()).unwrap_err().kind,
        text::ErrorKind::Limit
    );
    let unknown =
        deploy(br#"input:"x" layer {name:"python" type:"Python" bottom:"x" top:"y"}"#).unwrap_err();
    assert_eq!(unknown.kind, text::ErrorKind::Unsupported);
}

#[test]
fn caffe_deploy_checks_groups_and_clips_pool_windows_at_known_image_extents() {
    let bad_groups = deploy(
        br#"
        input:"x" input_dim:[1,3,4,4]
        layer {name:"n" type:"Convolution" bottom:"x" top:"y"
          convolution_param {num_output:4 group:2 kernel_size:1}}
    "#,
    )
    .unwrap_err();
    assert_eq!(
        bad_groups.detail,
        "Convolution input channels must be divisible by group"
    );
    let pooling = deploy(
        br#"
        input:"x" input_dim:[1,1,3,3]
        layer {name:"local" type:"Pooling" bottom:"x" top:"y"
          pooling_param {kernel_size:2 pad:1 stride:4}}
        layer {name:"global" type:"Pooling" bottom:"y" top:"z"
          pooling_param {pool:AVE global_pooling:true}}
    "#,
    )
    .unwrap();
    // With stride four, the second window starts wholly outside real data
    // (offset 4 - pad 1 == height); the Caffe padded clip removes it.
    assert_eq!(
        pooling.nodes[1].image_shapes,
        [Some(ops::ImageShape([1, 1, 1, 1]))]
    );
    assert_eq!(
        pooling.nodes[2].image_shapes,
        [Some(ops::ImageShape([1, 1, 1, 1]))]
    );
}
