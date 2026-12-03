#[path = "support/mod.rs"]
mod test_helpers;

use test_helpers::execute_source;

#[path = "support/deep_learning_doc_examples.rs"]
mod doc_examples;
#[path = "support/deep_learning_fixtures.rs"]
mod doc_fixtures;

/// Tests whose scripts `cd` into a temporary folder hold this lock: the
/// working folder belongs to the process, and the test harness runs tests
/// in parallel threads. The guard restores the starting folder, so the
/// next test does not start in a deleted temporary folder.
static WORKING_FOLDER: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct WorkingFolder {
    start: std::path::PathBuf,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Drop for WorkingFolder {
    fn drop(&mut self) {
        let _ = std::env::set_current_dir(&self.start);
    }
}

fn working_folder() -> WorkingFolder {
    let lock = WORKING_FOLDER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    WorkingFolder {
        start: std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")),
        _lock: lock,
    }
}

/// Every R2026a doc example of the closed deep-learning APIs (pages cited in
/// `support/deep_learning_doc_examples.rs`); the browser suite runs the same
/// scripts.
#[test]
fn deep_learning_r2026a_doc_examples() {
    let _folder = working_folder();
    let directory = tempfile::tempdir().unwrap();
    for (name, contents) in doc_fixtures::doc_example_files() {
        std::fs::write(directory.path().join(name), contents).unwrap();
    }
    let folder = directory.path().to_string_lossy().replace('\'', "''");
    for (api, script) in doc_examples::DOC_EXAMPLES {
        let program = format!("cd('{folder}');\n{script}\n{}", doc_examples::DISPLAY_CHECK);
        execute_source(&program).unwrap_or_else(|error| panic!("{api} doc example: {error:?}"));
    }
}

/// importONNXNetwork and importONNXLayers examples 2-3: squeezenet exported
/// to ONNX and imported back, with the SqueezeNet fixture files installed in
/// a model folder that RUNMAT_MODEL_DIR names.
#[test]
fn squeezenet_onnx_round_trip_doc_examples() {
    let _folder = working_folder();
    let models = tempfile::tempdir().unwrap();
    for (name, contents) in doc_fixtures::squeezenet_model_files() {
        let path = models.path().join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, contents).unwrap();
    }
    // Only this test reads the model folder; the bert tests expect no model.
    std::env::set_var("RUNMAT_MODEL_DIR", models.path());
    let directory = tempfile::tempdir().unwrap();
    let folder = directory.path().to_string_lossy().replace('\'', "''");
    for (api, script) in doc_examples::SQUEEZENET_DOC_EXAMPLES {
        let program = format!("cd('{folder}');\n{script}\n{}", doc_examples::DISPLAY_CHECK);
        execute_source(&program)
            .unwrap_or_else(|error| panic!("{api} squeezenet example: {error:?}"));
    }
}

/// bertTokenizer, encode, decode, encodeTokens, subwordTokenize and
/// wordTokenize; the browser suite runs the same scripts.
#[test]
fn bert_tokenizer_doc_examples() {
    for (api, script) in doc_examples::BERT_TOKENIZER_EXAMPLES {
        let program = format!("{script}\n{}", doc_examples::DISPLAY_CHECK);
        execute_source(&program).unwrap_or_else(|error| panic!("{api} example: {error:?}"));
    }
}

#[test]
fn bert_names_the_install_command_when_the_model_is_missing() {
    execute_source(
        r#"
try
    net = bert(Model="large");
    error("bert returned a network without an installed model");
catch err
    assert(contains(err.message, "runmat models install bert --model large"), err.message);
    assert(strcmp(err.identifier, "RunMat:bert:ModelNotInstalled"), err.identifier);
end
try
    net = bert(Model="huge");
    error("bert accepted an unknown model");
catch err
    assert(strcmp(err.identifier, "RunMat:bert:InvalidModel"), err.identifier);
end
        "#,
    )
    .unwrap_or_else(|error| panic!("bert without a model: {error:?}"));
}

#[test]
fn minibatchqueue_aliases_partition_reset_and_shuffle_have_real_cursors() {
    execute_source(
        r#"
        ds = arrayDatastore(int16([1;2;3;4;5]));
        q = minibatchqueue(ds, 'MiniBatchSize', 2, 'OutputCast', [], ...
            'OutputAsDlarray', false, 'OutputEnvironment', 'cpu');
        copy = q;
        part = partition(q, 3, 2);
        assert(isequal(next(part), int16([3;4])) && ~hasdata(part));
        reset(part);
        assert(hasdata(part));
        first = next(q);
        second = copy.next();
        assert(isequal(first, int16([1;2])) && isequal(second, int16([3;4])));
        q.PartialMiniBatch = 'discard';
        assert(~hasdata(copy));
        rejected = false;
        try
            next(q);
        catch
            rejected = true;
        end
        assert(rejected);
        q.PartialMiniBatch = 'return';
        assert(isequal(next(copy), int16(5)) && ~hasdata(q));
        reset(q);
        assert(isequal(next(copy), int16([1;2])));
        rng(73);
        shuffle(q);
        a = next(q);
        rng(73);
        other = minibatchqueue(ds, 'MiniBatchSize', 2, 'OutputCast', [], ...
            'OutputAsDlarray', false, 'OutputEnvironment', 'cpu');
        shuffle(other);
        assert(isequal(a, next(other)));
        reset(copy);
        assert(isequal(a, next(copy)));
        "#,
    )
    .expect("batch storage is exact and queue methods track alias/partition ownership");
}

#[test]
fn minibatchqueue_callback_output_format_uses_the_existing_dlarray_path() {
    execute_source(
        r#"
        ds = arrayDatastore([1 11;2 22;3 33]);
        q = minibatchqueue(ds, 2, MiniBatchSize=2, MiniBatchFcn=@preprocess, ...
            OutputAsDlarray=[1 0], MiniBatchFormat=["BC" ""], ...
            OutputCast=["single" "uint32"], OutputEnvironment="cpu");
        [X,Y] = next(q);
        % "BC" is stored in the documented S, C, B, T, U order as "CB".
        assert(strcmp(class(X), 'dlarray') && strcmp(X.Format, 'CB'));
        assert(isequal(X.Data, single([1 2])) && isequal(Y, uint32([11;22])));
        [X,Y] = next(q);
        assert(isequal(X.Data, single(3)) && isequal(Y, uint32(33)));
        assert(~hasdata(q));
        function [a,b] = preprocess(observations)
            assert(iscell(observations) && size(observations, 2) == 1);
            m = cat(1, observations{:});
            a = m(:,1);
            b = m(:,2);
        end
        "#,
    )
    .expect("child execution handles exact callback outputs and output policies");
}

#[test]
fn minibatchqueue_worker_preprocessing_options_without_a_worker_pool() {
    // The pool-worker route itself runs in runmat-execution-runner-native's
    // graph_worker_roundtrip (minibatchqueue_preprocesses_on_pool_workers).
    execute_source(
        r#"
        ds = arrayDatastore([1;2;3]);
        q = minibatchqueue(ds, MiniBatchSize=2, MiniBatchFcn=@double2, ...
            DispatchInBackground=true, OutputAsDlarray=false);
        assert(strcmp(q.PreprocessingEnvironment, 'parallel'));
        q = minibatchqueue(ds, MiniBatchSize=2, DispatchInBackground=true, ...
            PreprocessingEnvironment="serial", OutputAsDlarray=false);
        assert(strcmp(q.PreprocessingEnvironment, 'serial'));
        q = minibatchqueue(ds, MiniBatchSize=2, DispatchInBackground=false, OutputAsDlarray=false);
        assert(strcmp(q.PreprocessingEnvironment, 'serial'));
        % background runs on the client when no pool is open.
        q = minibatchqueue(ds, MiniBatchSize=2, MiniBatchFcn=@double2, ...
            PreprocessingEnvironment="background", OutputAsDlarray=false);
        assert(isequal(next(q), single([2;4])));
        % parallel needs a worker pool; this session has none.
        q = minibatchqueue(ds, MiniBatchSize=2, MiniBatchFcn=@double2, ...
            PreprocessingEnvironment="parallel", OutputAsDlarray=false);
        caught = false;
        try
            next(q);
        catch err
            caught = strcmp(err.identifier, 'RunMat:Execution:ParallelCallbackUnavailable');
        end
        assert(caught);
        assert(hasdata(q));
        function y = double2(x)
            y = 2*cat(1, x{:});
        end
        "#,
    )
    .expect("worker preprocessing options parse and fail closed without a pool");
}

#[test]
fn minibatchqueue_failed_preprocessing_leaves_the_observation_available() {
    execute_source(
        r#"
        q = minibatchqueue(arrayDatastore(42), MiniBatchFcn=@bad, OutputEnvironment="cpu");
        rejected = false;
        try
            next(q);
        catch
            rejected = true;
        end
        assert(rejected && hasdata(q));
        function output = bad(observations)
            output = observations;
            error('preprocessing did not finish');
        end
        "#,
    )
    .expect("callbacks fail before cursor publication");
}

#[test]
fn input_and_dropout_layer_metadata_and_validation() {
    execute_source(
        r#"
        input = inputLayer([2 NaN], "CB", Name="in");
        drop = dropoutLayer("Name", "");
        assert(strcmp(class(input), 'nnet.cnn.layer.InputLayer'));
        assert(strcmp(class(drop), 'nnet.cnn.layer.DropoutLayer'));
        assert(strcmp(input.InputFormat, 'CB') && strcmp(class(input.InputFormat), 'char'));
        assert(input.InputSize(1) == 2 && isnan(input.InputSize(2)));
        assert(input.NumInputs == 0 && isempty(input.InputNames) && strcmp(input.OutputNames{1}, 'out'));
        assert(input.NumOutputs == 1 && isa(input.InputSize, 'double'));
        input.Name = "renamed";
        assert(ischar(input.Name) && strcmp(input.Name, 'renamed'));
        input.Name = '';
        assert(ischar(input.Name) && isempty(input.Name));
        raw = inputLayer(int16([2 3]), Name="raw");
        assert(isequal(raw.InputSize, [2 3]) && ischar(raw.InputFormat) && isempty(raw.InputFormat));
        assert(ischar(raw.Name) && strcmp(raw.Name, 'raw'));
        explicit = inputLayer([2 3], '');
        assert(ischar(explicit.InputFormat) && isempty(explicit.InputFormat) && isempty(explicit.Name));
        netInput = dlnetwork(input);
        assert(isempty(input.Name) && ~isempty(netInput.Layers(1).Name));
        assert(ischar(netInput.Layers(1).Name) && strcmp(netInput.InputNames{1}, netInput.Layers(1).Name));
        assert(drop.Probability == 0.5 && isempty(drop.Name) && strcmp(class(drop.Name), 'char'));
        assert(drop.NumInputs == 1 && drop.NumOutputs == 1 && strcmp(drop.InputNames{1}, 'in'));
        assert(iscell(drop.OutputNames) && strcmp(drop.OutputNames{1}, 'out'));
        unnamed = dropoutLayer;
        assert(unnamed.Probability == 0.5 && isempty(unnamed.Name));
        zero = dropoutLayer(0);
        assert(zero.Probability == 0);
        named = dropoutLayer(0.75, 'Name', "skip");
        assert(named.Probability == 0.75 && strcmp(named.Name, 'skip') && ischar(named.Name));
        drop.Probability = single(0.25);
        assert(isa(drop.Probability, 'double') && drop.Probability == 0.25);
        drop.Name = "renamed";
        assert(ischar(drop.Name) && strcmp(drop.Name, 'renamed'));
        original = unnamed;
        net = dlnetwork({inputLayer([NaN 2], 'BC', 'Name', 'layer_2'); unnamed});
        assert(isempty(original.Name) && ~isempty(net.Layers(2).Name));
        assert(strcmp(net.LayerNames(2), net.Layers(2).Name));
        assert(~strcmp(net.Layers(2).Name, 'layer_2'));
        "#,
    ).expect("canonical typed properties and both name-value forms");
    for source in [
        "dropoutLayer(1);",
        "dropoutLayer(-0.01);",
        "dropoutLayer(NaN);",
        "dropoutLayer(Inf);",
        "dropoutLayer([0.1 0.2]);",
        "dropoutLayer('Name', [1 2]);",
        "dropoutLayer('Name', 'first', 'Name', 'second');",
        "drop = dropoutLayer; drop.Probability = 1;",
        "drop = dropoutLayer; drop.Probability = [0.1 0.2];",
        "drop = dropoutLayer; drop.Name = [1 2];",
        "drop = dropoutLayer; drop.NumInputs = 2;",
        "drop = dropoutLayer; drop.InputNames = {'override'};",
        "drop = dropoutLayer; drop.NumOutputs = 0;",
        "drop = dropoutLayer; drop.OutputNames = {'override'};",
        "inputLayer([2; 3]);",
        "inputLayer([2 3], 'CC');",
        "inputLayer([2 3], 'C');",
        "inputLayer([2 3 1], 'CBU');",
        "input = inputLayer([2 3]); input.Name = [1 2];",
        "input = inputLayer([2 3]); input.Name = [\"a\" \"b\"];",
        "input = inputLayer([2 3]); input.InputSize = [3 2];",
        "input = inputLayer([2 3]); input.InputFormat = 'CB';",
        "input = inputLayer([2 3]); input.OutputNames = {'override'};",
    ] {
        assert!(execute_source(source).is_err(), "{source} must reject");
    }
}

#[test]
fn input_and_dropout_layers_and_network_restore_in_a_fresh_mat_session() {
    use runmat_runtime::{context::RuntimeContext, execution::RuntimeExecutionService};
    use test_helpers::{compile_source, interpret_in_context};
    let path = std::env::temp_dir().join(format!("runmat_dl_layer_mat_{}.mat", std::process::id()));
    let quoted = path.to_string_lossy().replace('\'', "''");
    let runtime = || RuntimeContext::new(std::rc::Rc::new(RuntimeExecutionService::new()));
    let save = compile_source(&format!(
        "x = inputLayer([2 NaN], 'CB', 'Name', 'input'); x.Name = \"stored\"; passthrough = dlnetwork(inputLayer([2 NaN], 'CB')); d = dropoutLayer(0.25, 'Name', 'mask'); g = gruLayer(2, 'ResetGateMode', 'before-multiplication', 'HasStateOutputs', true); dense = fullyConnectedLayer(1, 'Weights', [2 3], 'Bias', 1, 'Name', 'proj'); n = dlnetwork({{featureInputLayer(2, 'Normalization', 'none', 'Name', 'features'); dropoutLayer; dense}}); save('{quoted}', 'x', 'd', 'g', 'n', 'passthrough'); saved = true;"
    )).unwrap();
    let load = compile_source(&format!(
        "S = load('{quoted}'); x = S.x; d = S.d; g = S.g; assert(iscell(x.InputNames) && isempty(x.InputNames)); assert(ischar(x.Name) && strcmp(x.Name, 'stored')); assert(iscell(d.InputNames)); assert(strcmp(d.InputNames{{1}}, 'in')); assert(strcmp(d.Name, 'mask') && d.Probability == 0.25); assert(strcmp(g.ResetGateMode, 'before-multiplication') && strcmp(g.OutputNames{{2}}, 'hidden')); n = S.n; assert(isa(n, 'dlnetwork') && n.Initialized); assert(strcmp(class(n.Layers), 'nnet.cnn.layer.Layer') && isequal(size(n.Layers), [3 1])); assert(iscellstr(n.InputNames) && iscellstr(n.OutputNames)); assert(strcmp(n.InputNames{{1}}, 'features') && strcmp(n.OutputNames{{1}}, 'proj')); assert(isequal(predict(n, [1 4; 2 5; 3 6]), [15; 20; 25])); assert(strcmp(n.Layers(2).Name, n.LayerNames(2)) && n.Layers(2).Probability == 0.5); assert(istable(n.State) && iscell(n.State.Value) && isempty(n.State.Value)); assert(height(n.Learnables) == 2); net = dlnetwork({{x; d}}); assert(isequal(predict(net, [1 2 3; 4 5 6]), [1 2 3; 4 5 6])); p = S.passthrough; assert(iscellstr(p.InputNames) && iscellstr(p.OutputNames)); assert(ischar(p.Layers(1).Name) && ~isempty(p.Layers(1).Name) && strcmp(p.InputNames{{1}}, p.Layers(1).Name)); assert(istable(p.State) && iscell(p.State.Value) && isempty(p.State.Value)); assert(isequal(predict(p, [1 2 3; 4 5 6]), [1 2 3; 4 5 6]));"
    )).unwrap();
    interpret_in_context(&save, runtime()).expect("save canonical layers and network");
    let restored = interpret_in_context(&load, runtime());
    let _ = std::fs::remove_file(path);
    restored.expect("restore fresh-session canonical layers and network and execute them");
}

#[test]
fn disconnected_dlnetwork_learnables_and_mat_restore() {
    use runmat_runtime::{context::RuntimeContext, execution::RuntimeExecutionService};
    use test_helpers::{compile_source, interpret_in_context};
    let path =
        std::env::temp_dir().join(format!("runmat_dl_disconnected_{}.mat", std::process::id()));
    let quoted = path.to_string_lossy().replace('\'', "''");
    let runtime = || RuntimeContext::new(std::rc::Rc::new(RuntimeExecutionService::new()));
    let save = compile_source(&format!(
        "net = dlnetwork; net = addLayers(net, [featureInputLayer(2, 'Name', 'in'); fullyConnectedLayer(3, 'Name', 'fc')]); net = addLayers(net, [reluLayer('Name', 'r'); fullyConnectedLayer(1, 'Name', 'out')]); assert(~net.Initialized); L = net.Learnables; assert(istable(L), class(L)); assert(isequal(string(L.Properties.VariableNames), [\"Layer\" \"Parameter\" \"Value\"]), evalc('disp(L.Properties.VariableNames)')); assert(height(L) == 4, evalc('disp(L)')); assert(isequal(string(L.Layer), [\"fc\"; \"fc\"; \"out\"; \"out\"]), evalc('disp(L)')); assert(isequal(string(L.Parameter), [\"Weights\"; \"Bias\"; \"Weights\"; \"Bias\"]), evalc('disp(L)')); assert(all(cellfun(@isempty, L.Value)), evalc('disp(L)')); save('{quoted}', 'net'); saved = true;"
    )).unwrap();
    let load = compile_source(&format!(
        "S = load('{quoted}'); net = S.net; assert(isa(net, 'dlnetwork') && ~net.Initialized); assert(isequal(size(net.Layers), [4 1])); assert(isequal(string(net.LayerNames), [\"in\"; \"fc\"; \"r\"; \"out\"]), evalc('disp(net.LayerNames)')); assert(height(net.Connections) == 2, evalc('disp(net.Connections)')); assert(height(net.Learnables) == 4); net = connectLayers(net, 'fc', 'r'); net = initialize(net); assert(net.Initialized); assert(height(net.Learnables) == 4); assert(isequal(size(net.Learnables.Value{{1}}), [3 2])); Y = predict(net, dlarray([1 2; 3 4], 'CB')); assert(isequal(size(Y), [1 2]));"
    )).unwrap();
    interpret_in_context(&save, runtime()).expect("disconnected network learnables and save");
    let restored = interpret_in_context(&load, runtime());
    let _ = std::fs::remove_file(path);
    restored.expect("restore a disconnected network, connect it and initialize it");
}

#[test]
fn compiled_network_learnables_writeback_updates_execution_without_a_second_authority() {
    execute_source(
        r#"
        input = featureInputLayer(2, 'Name', 'input');
        dense = fullyConnectedLayer(1, 'Name', 'dense');
        net = dlnetwork({input, dense});
        original = net;
        originalPrediction = predict(original, [7 11]);
        learnables = net.Learnables;
        assert(strcmp(class(learnables.Layer), 'string'));
        assert(strcmp(class(learnables.Parameter), 'string'));
        learnables.Value{1} = dlarray([2 3]);
        learnables.Value{2} = dlarray(5);
        net.Learnables = learnables;
        actual = predict(net, [7 11]);
        assert(isequal(actual, 52));
        assert(isequal(predict(original, [7 11]), originalPrediction));
        net.Learnables.Value{2} = dlarray(9);
        assert(isequal(predict(net, [7 11]), 56));
        assert(isequal(predict(original, [7 11]), originalPrediction));
        "#,
    )
    .expect("compiled dependent table property writeback updates only the owned network");
}

#[test]
fn compiled_dlfeval_traces_public_named_callback_and_preserves_single_gradient() {
    execute_source(
        r#"
        X = dlarray(single([1 2 3]));
        [loss, gradients] = dlfeval(@squareLoss, X);
        assert(strcmp(class(loss.Data), 'single'));
        assert(strcmp(class(gradients.Data), 'single'));
        assert(isequal(loss.Data, single(14)));
        assert(isequal(gradients.Data, single([2 4 6])));
        function [loss, gradients] = squareLoss(X)
            squared = X .* X;
            loss = sum(squared, 'all');
            gradients = dlgradient(loss, X);
        end
        "#,
    )
    .expect("compiled public dlfeval callback and repeated Single gradient");
}

#[test]
fn compiled_dlfeval_forwards_callback_requested_outputs() {
    execute_source(
        r#"
        [left, right] = dlfeval(@deal, uint16(7), single(2));
        assert(strcmp(class(left), 'uint16') && left == uint16(7));
        assert(strcmp(class(right), 'single') && right == single(2));
        "#,
    )
    .expect("compiled callback forwards output count and typed values");
}

#[test]
fn compiled_nested_dlfeval_restores_outer_tape() {
    execute_source(
        r#"
        X = dlarray(single([1 2]));
        [loss, outerGradient, innerGradient] = dlfeval(@outerLoss, X);
        assert(isequal(loss.Data, single(5)));
        assert(isequal(outerGradient.Data, single([2 4])));
        assert(isequal(innerGradient.Data, single(6)));
        function [loss, outerGradient, innerGradient] = outerLoss(X)
            Y = dlarray(single(3));
            [innerValue, innerGradient] = dlfeval(@innerLoss, Y);
            assert(isequal(innerValue.Data, single(9)));
            loss = sum(X .* X, 'all');
            outerGradient = dlgradient(loss, X);
        end
        function [loss, gradient] = innerLoss(Y)
            loss = sum(Y .* Y, 'all');
            gradient = dlgradient(loss, Y);
        end
        "#,
    )
    .expect("nested compiled callbacks restore separate autodiff tapes");
}

#[test]
fn compiled_layer_constructors_preserve_sizes_options_and_defaults() {
    execute_source(
        r#"
        fc = fullyConnectedLayer(uint16(7), 'Name', 'dense', 'Description', 'projection');
        assert(fc.OutputSize == 7 && strcmp(fc.Name, 'dense'));
        assert(strcmp(fc.Description, 'projection'));
        feature = featureInputLayer(4, 'Name', 'features');
        assert(feature.InputSize == 4 && strcmp(feature.Name, 'features'));
        sequence = sequenceInputLayer([4 2], 'Name', 'sequence');
        assert(isequal(sequence.InputSize, [4 2]));
        relu = reluLayer('Name', 'relu');
        elu = eluLayer(0.2, 'Name', 'elu');
        softmax = softmaxLayer('Name', 'probability');
        classification = classificationLayer('Name', 'labels');
        regression = regressionLayer('Name', 'response');
        assert(strcmp(relu.Name, 'relu') && strcmp(relu.Type, 'ReLU'));
        assert(elu.Alpha == 0.2 && strcmp(elu.Name, 'elu'));
        assert(strcmp(softmax.Name, 'probability'));
        assert(strcmp(classification.Classes, 'auto'));
        assert(strcmp(regression.Name, 'response'));

        norm = layerNormalizationLayer('Name', 'norm');
        pool = globalAveragePooling1dLayer('Name', 'pool');
        lstm = lstmLayer(uint8(8), 'Name', 'memory');
        bilstm = bilstmLayer(6, 'OutputMode', 'last', 'Name', 'bidirectional');
        gru = gruLayer(3, 'HasStateInputs', true, 'HasStateOutputs', true);
        conv = convolution1dLayer(uint8(3), uint16(16), 'Padding', 'causal');
        assert(norm.Epsilon == 1e-5 && strcmp(norm.Name, 'norm'));
        assert(strcmp(pool.Name, 'pool'));
        assert(lstm.NumHiddenUnits == 8 && strcmp(lstm.OutputMode, 'sequence'));
        assert(bilstm.NumHiddenUnits == 6 && strcmp(bilstm.OutputMode, 'last'));
        assert(gru.NumHiddenUnits == 3 && strcmp(gru.ResetGateMode, 'after-multiplication'));
        assert(gru.NumInputs == 2 && gru.NumOutputs == 2 && isempty(gru.HiddenState));
        assert(strcmp(gru.InputNames{2}, 'hidden') && strcmp(gru.OutputNames{2}, 'hidden'));
        assert(conv.FilterSize == 3 && conv.NumFilters == 16);
        assert(conv.Stride == 1 && strcmp(conv.Padding, 'causal'));
        "#,
    )
    .expect("compiled layer constructors preserve structural metadata and options");
}

#[test]
fn compiled_layer_graph_and_analysis_are_metadata_not_training() {
    execute_source(
        r#"
        input = featureInputLayer(3, 'Name', 'input');
        hidden = fullyConnectedLayer(2, 'Name', 'hidden');
        output = regressionLayer('Name', 'output');
        graph = layerGraph({input, hidden, output});
        assert(numel(graph.Layers) == 3);
        assert(numel(graph.LayerNames) == 3);
        report = analyzeNetwork(graph);
        assert(report.NumLayers == 3);
        assert(isequal(report.LayerNames, graph.LayerNames));
        assert(strcmp(report.Diagnostics, 'RunMat metadata analysis completed without launching UI'));
        empty = layerGraph();
        assert(isempty(empty.Layers));
        empty_report = analyzeNetwork(empty);
        assert(empty_report.NumLayers == 0);
        "#,
    )
    .expect("compiled layer graph and analysis return structural metadata");
}

#[test]
fn compiled_combvec_preserves_column_cartesian_order() {
    execute_source(
        r#"
        combinations = combvec([1 3; 2 4], [10 20]);
        assert(isequal(size(combinations), [3 4]));
        assert(isequal(combinations, [1 3 1 3; 2 4 2 4; 10 10 20 20]));
        "#,
    )
    .expect("compiled combvec cartesian column order");
}

#[test]
fn compiled_padsequences_preserves_class_shape_and_logical_mask() {
    for class_name in [
        "double", "single", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
        "uint64",
    ] {
        let program = format!(
            "sequences = {{{class_name}([1 2]), {class_name}(3)}}; [data, mask] = padsequences(sequences, 2); assert(isa(data, '{class_name}')); assert(isequal(size(data), [1 2 2])); assert(data(1,1,1) == 1 && data(1,2,1) == 2 && data(1,1,2) == 3 && data(1,2,2) == 0); assert(islogical(mask) && ~mask(1,2,2));"
        );
        execute_source(&program).unwrap_or_else(|error| {
            panic!("compiled padding of {class_name} sequences failed: {error}")
        });
    }
    execute_source(
        r#"
        sequences = {uint16([1 2]), uint16(3)};
        [padded, mask] = padsequences(sequences, 2);
        assert(isa(padded, 'uint16') && isequal(size(padded), [1 2 2]));
        assert(isequal(reshape(padded, 1, 4), uint16([1 2 3 0])));
        assert(islogical(mask) && isequal(reshape(mask, 1, 4), logical([1 1 1 0])));

        wide = uint64(9007199254740992) + uint64(1);
        [exact, wide_mask] = padsequences({[wide intmax('uint64')], uint64(7)}, 2);
        assert(isa(exact, 'uint64') && exact(1,1,1) == wide);
        assert(exact(1,2,1) == intmax('uint64') && exact(1,2,2) == uint64(0));
        assert(islogical(wide_mask) && ~wide_mask(1,2,2));
        "#,
    )
    .expect("compiled sequence padding retains integer storage and two-output mask");
}

#[test]
fn compiled_padsequences_applies_direction_length_and_cell_output_options() {
    execute_source(
        r#"
        sequences = {[1 2 3], 4};
        [cells, masks] = padsequences(sequences, 2, 'Length', 2, 'PaddingDirection', 'left', 'UniformOutput', false, 'PaddingValue', -1);
        assert(iscell(cells) && iscell(masks));
        assert(isequal(cells{1}, [2 3]));
        assert(isequal(cells{2}, [-1 4]));
        assert(isequal(masks{1}, logical([1 1])));
        assert(isequal(masks{2}, logical([0 1])));
        "#,
    )
    .expect("compiled sequence options preserve truncation, padding direction and cell masks");
}

#[test]
fn compiled_deep_learning_extension_and_exact_metadata_boundaries() {
    let _matlab = runmat_runtime::compatibility::push_runmat_extensions_enabled(false);
    let error = execute_source("layer = featureInputLayer([2 3]);")
        .expect_err("vector feature size is a RunMat extension");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:FeatureInputVectorExtension")
    );
    let error = execute_source("choices = combvec(uint8([1 2]), [3 4]);")
        .expect_err("integer combvec data is a RunMat extension");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:CombvecIntegerInputExtension")
    );
    drop(_matlab);

    execute_source(
        "wide = uint64(9223372036854775808); layer = fullyConnectedLayer(wide); assert(layer.OutputSize == 9223372036854775808);",
    )
    .expect("exactly representable wide integer metadata");
    let error = execute_source(
        "wide = uint64(9007199254740992) + uint64(1); layer = fullyConnectedLayer(wide);",
    )
    .expect_err("inexact wide integer cannot become double-valued metadata");
    assert_eq!(error.identifier(), Some("RunMat:deepLearning:InvalidInput"));
}

#[test]
fn compiled_dlarray_wraps_typed_host_data_and_projects_shape() {
    execute_source(
        r#"
        X = dlarray(single([1 2; 3 4]), 'CB');
        assert(strcmp(class(X), 'dlarray'));
        assert(isequal(size(X), [2 2]) && numel(X) == 4);
        assert(isa(X.Data, 'single') && isequal(X.Data, single([1 2; 3 4])));
        assert(strcmp(X.Format, 'CB') && strcmp(X.Labels, 'CB'));
        flags = dlarray(logical([1 0 1]));
        assert(isa(flags.Data, 'logical') && isequal(size(flags), [1 3]));
        assert(strcmp(flags.Format, '') && strcmp(flags.Labels, ''));
        "#,
    )
    .expect("compiled dlarray preserves typed payloads, labels and array geometry");
}

#[test]
fn compiled_training_options_preserve_defaults_and_exact_integer_controls() {
    execute_source(
        r#"
        sgdm = trainingOptions('sgdm');
        adam = trainingOptions('adam', 'MaxEpochs', uint16(5), 'Verbose', false);
        rmsprop = trainingOptions('rmsprop');
        assert(strcmp(class(sgdm), 'nnet.cnn.TrainingOptionsSGDM'));
        assert(strcmp(class(adam), 'nnet.cnn.TrainingOptionsADAM'));
        assert(strcmp(class(rmsprop), 'nnet.cnn.TrainingOptionsRMSProp'));
        assert(strcmp(sgdm.SolverName, 'sgdm'));
        assert(strcmp(adam.SolverName, 'adam'));
        assert(strcmp(rmsprop.SolverName, 'rmsprop'));
        assert(sgdm.MaxEpochs == 30);
        assert(sgdm.MiniBatchSize == 128 && sgdm.InitialLearnRate == 0.01);
        assert(adam.InitialLearnRate == 0.001 && isa(adam.MaxEpochs, 'uint16'));
        assert(adam.MaxEpochs == uint16(5) && adam.Verbose == false);
        assert(rmsprop.InitialLearnRate == 0.001);
        wide = uint64(9007199254740992) + uint64(1);
        metadata = trainingOptions('adam', 'MaxEpochs', wide);
        assert(isa(metadata.MaxEpochs, 'uint64') && metadata.MaxEpochs == wide);
        "#,
    )
    .expect("compiled training options retain class, defaults and exact control metadata");
}

#[test]
fn compiled_deep_learning_object_constructors_check_arity_even_when_discarded() {
    execute_source("dlarray(1); trainingOptions('adam');")
        .expect("discarded objects still execute valid constructors");
    for (source, identifier) in [
        ("[a,b] = dlarray(1);", "RunMat:deepLearning:InvalidInput"),
        (
            "[a,b] = trainingOptions('adam');",
            "RunMat:deepLearning:InvalidInput",
        ),
        (
            "trainingOptions('unavailable');",
            "RunMat:deepLearning:InvalidInput",
        ),
        (
            "trainingOptions('adam', 'MaxEpochs');",
            "RunMat:deepLearning:InvalidInput",
        ),
    ] {
        let error = execute_source(source).expect_err("invalid constructor invocation");
        assert_eq!(error.identifier(), Some(identifier), "{source}: {error}");
    }
    execute_source("trainingOptions();").expect_err("solver argument is required");
}

/// augmentedImageDatastore, combine, transform and minibatchqueue over
/// datastores, following the minibatchqueue R2026a examples 1 and 2
/// (https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/minibatchqueue.html)
/// with locally written images in place of the MATLAB sample data.
#[test]
fn datastores_feed_minibatchqueue_and_augmentation() {
    let directory = tempfile::tempdir().unwrap();
    let folder = directory.path().to_string_lossy().replace('\'', "''");
    let program = format!(
        r#"root = '{folder}';
merch = fullfile(root,'MerchData');
mkdir(merch); mkdir(fullfile(merch,'Cap')); mkdir(fullfile(merch,'Cube'));
for k = 1:10
    imwrite(uint8(k*ones(6,8,3)), fullfile(merch,'Cap',sprintf('cap%02d.jpg',k)));
    imwrite(uint8(200*ones(6,8,3)), fullfile(merch,'Cube',sprintf('cube%02d.png',k)));
end
imds = imageDatastore(merch, IncludeSubfolders=true, LabelSource="foldernames");
assert(numel(imds.Files) == 20);
mbq = minibatchqueue(imds,2,...
    MiniBatchSize=16,...
    MiniBatchFcn=@preprocessMiniBatch,...
    PreprocessingEnvironment="background",...
    OutputAsDlarray=false)
text = evalc('mbq');
want = strjoin({{'  minibatchqueue with 2 outputs and properties:', '', '   Mini-batch creation:', ...
    '               MiniBatchSize: 16', ...
    '            PartialMiniBatch: ''return''', ...
    '                MiniBatchFcn: @preprocessMiniBatch', ...
    '    PreprocessingEnvironment: ''background''', '', '   Outputs:', ...
    '                  OutputCast: {{''single''  ''single''}}', ...
    '             OutputAsDlarray: [0 0]', ...
    '             MiniBatchFormat: {{''''  ''''}}', ...
    '           OutputEnvironment: {{''auto''  ''auto''}}'}}, newline);
assert(contains(text, want), text);
[X,averageImage] = next(mbq);
assert(isa(X,'single') && isequal(size(X), [6 8 3 16]));
assert(isequal(size(averageImage), [6 8 3]));
imshow(averageImage)
[X,~] = next(mbq);
assert(size(X,4) == 4 && ~hasdata(mbq));

% augmentedImageDatastore over the image datastore.
auimds = augmentedImageDatastore([3 4], imds);
A = read(auimds);
assert(istable(A), class(A));
assert(height(A) == 20, evalc('disp(size(A))'));
assert(isequal(string(A.Properties.VariableNames), ["input","response"]), evalc('disp(A.Properties.VariableNames)'));
assert(isequal(size(A.input{{1}}), [3 4 3]) && isa(A.input{{1}}, 'uint8'));
assert(iscategorical(A.response));
H = head(A,2);
assert(height(H) == 2);
text = evalc('auimds');
assert(contains(text, '  augmentedImageDatastore with properties:') && contains(text, 'NumObservations: 20') && contains(text, 'OutputSize: [3 4]'), text);
assert(~hasdata(auimds));
reset(auimds);
auimds.MiniBatchSize = 8;
B = read(auimds);
assert(height(B) == 8);
gray = augmentedImageDatastore([6 8], imds, ColorPreprocessing="rgb2gray", OutputSizeMode="centercrop");
G = read(gray);
assert(isequal(size(G.input{{1}}), [6 8]));
mbq = minibatchqueue(auimds, MiniBatchSize=5, OutputAsDlarray=[1 0], MiniBatchFormat=["SSCB" ""], OutputEnvironment=["cpu" "cpu"]);
[X,Y] = next(mbq);
assert(isa(X,'dlarray') && isequal(size(X), [3 4 3 5]) && iscategorical(Y) && numel(Y) == 5);

% 4-D array source with responses.
XTrain = rand(8,8,1,6); YTrain = categorical([1;2;1;2;1;2]);
aux = augmentedImageDatastore([4 4], XTrain, YTrain);
C = read(aux);
assert(height(C) == 6 && isequal(size(C.input{{1}}), [4 4]));

% combine, transform and a custom training-loop queue (example 3 shape).
dsX = arrayDatastore(XTrain,IterationDimension=4);
dsY = arrayDatastore(YTrain);
dsTrain = combine(dsX,dsY);
first = read(dsTrain);
assert(iscell(first) && isequal(size(first), [1 2]) && isequal(first{{1}}, XTrain(:,:,1,1)));
mbq = minibatchqueue(dsTrain, MiniBatchSize=4, PartialMiniBatch="discard", ...
    MiniBatchFcn=@preprocessPair, MiniBatchFormat=["SSCB",""]);
shuffle(mbq);
[X,Y] = next(mbq);
assert(isequal(size(X), [8 8 1 4]) && isequal(size(Y), [2 4]) && ~hasdata(mbq));
imds2 = transform(imds, @(x) 2*x);
both = combine(imds, imds2);
pair = read(both);
assert(isequal(pair{{2}}, 2*pair{{1}}));
seq = combine(dsX, dsY, ReadOrder="sequential");
part = read(seq);
assert(iscell(part) && isequal(size(part), [1 1]));
sub = subset(imds, [1 3]);
assert(numel(sub.Files) == 2 && numpartitions(imds) == 20);
sh = shuffle(imds);
assert(numel(sh.Files) == 20 && isempty(setdiff(string(sh.Files), string(imds.Files))));
p = partition(imds, 4, 2);
assert(numel(p.Files) == 5);

function [X,averageImage] = preprocessMiniBatch(XCell)
    X = cat(4,XCell{{:}});
    X = rescale(X,InputMin=0,InputMax=255);
    averageImage = mean(X,4);
end

function [X,Y] = preprocessPair(XCell,YCell)
    X = cat(4,XCell{{:}});
    Y = cat(2,YCell{{:}});
    Y = onehotencode(Y,1);
end
"#
    );
    execute_source(&program).unwrap_or_else(|error| panic!("datastores: {error:?}"));
}

/// imageDatastore R2026a example "Specify Images to Read": the location is a
/// FileSet of explicit files
/// (https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.io.datastore.imagedatastore.html).
/// FileSet is a native-session class, so this example runs natively only.
#[test]
#[ignore = "FileSet binds files of a pinned input, which execute_source does not provide; runmat-runtime deep_learning::tests::file_set runs imageDatastore(FileSet) and minibatchqueue in a pinned input scope"]
fn image_datastore_reads_a_file_set() {
    let directory = tempfile::tempdir().unwrap();
    let folder = directory.path().to_string_lossy().replace('\'', "''");
    let program = format!(
        r#"cd('{folder}');
imwrite(uint8(repmat(80,10,12,3)), 'street1.jpg'); imwrite(uint8(repmat(90,10,12,3)), 'street2.jpg');
imwrite(uint8(repmat(reshape(1:20,4,5),[1 1 3])), 'peppers.png'); imwrite(uint8(magic(6)), 'corn.tif');
fs = matlab.io.datastore.FileSet(["street1.jpg","street2.jpg","peppers.png","corn.tif"]);
imds = imageDatastore(fs);
assert(numel(imds.Files) == 4 && endsWith(imds.Files{{3}}, 'peppers.png'));
assert(iscell(imds.Labels) && isempty(imds.Labels));
assert(isequal(readimage(imds,4), uint8(magic(6))));
try
    imageDatastore(fs, LabelSource="foldernames");
    error('expected a LabelSource error');
catch err
    assert(contains(err.message, 'FileSet'), err.message);
end
"#
    );
    execute_source(&program).unwrap_or_else(|error| panic!("imageDatastore(FileSet): {error:?}"));
}

/// dlgradient through 2-D convolution, batch normalization (mini-batch
/// statistics under `forward`), ReLU, max pooling, flatten, a fully
/// connected layer, softmax and crossentropy. Every learnable's gradient
/// matches central finite differences of the same loss evaluated by
/// `forward` outside dlfeval, after the perturbed values are written back
/// with `net.Learnables = L`.
#[test]
fn image_network_gradients_match_finite_differences() {
    execute_source(
        r#"
rng(0);
layers = [imageInputLayer([6 5 2],Normalization="none")
    convolution2dLayer(3,3,Padding="same")
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2,Stride=2)
    flattenLayer
    fullyConnectedLayer(4)
    softmaxLayer];
net = dlnetwork(layers);
L = net.Learnables;
for i = 1:height(L)
    L.Value{i} = dlarray(double(extractdata(L.Value{i})));
end
net.Learnables = L;
X = dlarray(rand(6,5,2,3),'SSCB');
T = zeros(4,3); T(2,1) = 1; T(4,2) = 1; T(1,3) = 1;
[loss, grad] = dlfeval(@modelLoss, net, X, T);
assert(isequal(size(forward(net, X)), [4 3]));
assert(abs(extractdata(loss) - extractdata(lossOf(net, X, T))) < 1e-12);
h = 1e-6;
L = net.Learnables;
for i = 1:height(L)
    W0 = extractdata(L.Value{i});
    G = extractdata(grad.Value{i});
    assert(isequal(size(G), size(W0)), sprintf('%s/%s size', L.Layer(i), L.Parameter(i)));
    for k = unique([1 ceil(numel(W0)/2) numel(W0)])
        Lp = L; Wp = W0; Wp(k) = Wp(k) + h; Lp.Value{i} = dlarray(Wp);
        Lm = L; Wm = W0; Wm(k) = Wm(k) - h; Lm.Value{i} = dlarray(Wm);
        np = net; np.Learnables = Lp;
        nm = net; nm.Learnables = Lm;
        fd = (extractdata(lossOf(np, X, T)) - extractdata(lossOf(nm, X, T))) / (2*h);
        assert(abs(fd - G(k)) <= 1e-5 * max(1, abs(fd)), ...
            sprintf('%s/%s(%d): fd %g, dlgradient %g', L.Layer(i), L.Parameter(i), k, fd, G(k)));
    end
end

function loss = lossOf(net, X, T)
    Y = forward(net, X);
    loss = crossentropy(Y, T);
end

function [loss, grad] = modelLoss(net, X, T)
    Y = forward(net, X);
    assert(isequal(size(Y), [4 3]), mat2str(size(Y)));
    loss = crossentropy(Y, T);
    grad = dlgradient(loss, net.Learnables);
end

"#,
    )
    .unwrap_or_else(|error| panic!("image network finite differences: {error:?}"));
}

/// crossentropy records on the dlfeval tape: the gradient of softmax
/// followed by crossentropy is `(Y - T)*X'/N` for the default batch-size
/// normalization, and the `Reduction="none"` form summed and divided by N
/// gives the same gradient. Targets, Weights and Mask are constants.
#[test]
fn crossentropy_differentiates_on_the_tape() {
    execute_source(
        r#"
rng(2);
W = dlarray(randn(3,4));
X = rand(4,5);
T = zeros(3,5); T(sub2ind([3 5],[1 2 3 1 2],1:5)) = 1;
[loss, g, gNone, gWeighted] = dlfeval(@celoss, W, X, T);
Y = extractdata(softmax(dlarray(extractdata(W)*X,'CB')));
expected = (Y - T) * X' / 5;
assert(max(abs(extractdata(g) - expected), [], 'all') < 1e-12, 'batch-size normalization');
assert(max(abs(extractdata(gNone) - expected), [], 'all') < 1e-12, 'Reduction none');
cw = [1; 2; 3];
assert(abs(extractdata(loss) + sum(T .* log(Y), 'all')/5) < 1e-12, 'loss value');
assert(all(isfinite(extractdata(gWeighted)), 'all'));
h = 1e-6; W0 = extractdata(W); Gw = extractdata(gWeighted);
for k = [1 6 12]
    Wp = W0; Wp(k) = Wp(k) + h; Wm = W0; Wm(k) = Wm(k) - h;
    fd = (weightedLoss(Wp, X, T, cw) - weightedLoss(Wm, X, T, cw)) / (2*h);
    assert(abs(fd - Gw(k)) < 1e-6, sprintf('Weights entry %d: fd %g, dlgradient %g', k, fd, Gw(k)));
end

function v = weightedLoss(W, X, T, cw)
    Y = softmax(dlarray(W*X), DataFormat="CB");
    v = extractdata(crossentropy(Y, T, cw, WeightsFormat="CU", DataFormat="CB"));
end

function [loss, g, gNone, gWeighted] = celoss(W, X, T)
    Y = softmax(W*X, DataFormat="CB");
    loss = crossentropy(Y, T, DataFormat="CB");
    g = dlgradient(loss, W, RetainData=true);
    perObservation = crossentropy(Y, T, DataFormat="CB", Reduction="none");
    gNone = dlgradient(sum(perObservation, 'all') / 5, W, RetainData=true);
    gWeighted = dlgradient(crossentropy(Y, T, [1; 2; 3], WeightsFormat="CU", DataFormat="CB"), W);
end
"#,
    )
    .unwrap_or_else(|error| panic!("crossentropy tape: {error:?}"));
}

/// trainNetwork with 2-D convolution, batch normalization, max pooling and
/// a classification output, on images in a 4-D array: the training loss
/// falls, the batch normalization running statistics move from their
/// initial values, and classify returns one label per observation.
#[test]
fn train_network_trains_an_image_classifier() {
    execute_source(
        r#"
rng(1);
X = zeros(8,8,1,40);
labels = mod(0:39,2)';
for k = 1:40
    X(:,:,1,k) = 0.1*rand(8,8);
    if labels(k) == 1
        X(2:4,2:4,1,k) = X(2:4,2:4,1,k) + 1;
    else
        X(5:7,5:7,1,k) = X(5:7,5:7,1,k) + 1;
    end
end
Y = categorical(labels);
layers = [imageInputLayer([8 8 1],Normalization="none")
    convolution2dLayer(3,4,Padding="same")
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2,Stride=2)
    fullyConnectedLayer(2)
    softmaxLayer
    classificationLayer];
options = trainingOptions('sgdm', MaxEpochs=8, MiniBatchSize=10, InitialLearnRate=0.05, Verbose=false);
[net, info] = trainNetwork(X, Y, layers, options);
assert(all(isfinite(info.TrainingLoss)) && info.TrainingLoss(end) < info.TrainingLoss(1), mat2str(info.TrainingLoss));
bn = net.Layers(3);
assert(any(abs(bn.TrainedMean(:)) > 0) && any(abs(bn.TrainedVariance(:) - 1) > 0));
YPred = classify(net, X);
assert(iscategorical(YPred) && numel(YPred) == 40);
assert(mean(YPred == Y) >= 0.9, sprintf('accuracy %g', mean(YPred == Y)));
"#,
    )
    .unwrap_or_else(|error| panic!("trainNetwork image classifier: {error:?}"));
}

/// trainNetwork validates on held-out data at iteration 1, every
/// ValidationFrequency iterations and after the last one (as predict runs the
/// network), records one training loss, accuracy and base learn rate per
/// iteration, and draws the training-progress figure with accuracy and loss
/// panels.
#[test]
fn train_network_validates_and_plots_training_progress() {
    execute_source(
        r#"
rng(3);
[X, Y] = makeData(40);
[XV, YV] = makeData(12);
lgraph = [imageInputLayer([6 6 1],Normalization="none",Name="in")
    convolution2dLayer(3,4,Padding="same",Name="c1")
    reluLayer(Name="r1")
    fullyConnectedLayer(2,Name="fc")
    softmaxLayer(Name="sm")
    classificationLayer(Name="out")];
options = trainingOptions('sgdm', MaxEpochs=6, MiniBatchSize=10, InitialLearnRate=0.05, ...
    Verbose=false, ValidationData={XV,YV}, ValidationFrequency=4, Plots="training-progress");
[net, info] = trainNetwork(X, Y, lgraph, options);
assert(isequal(size(info.TrainingLoss), [1 24]), mat2str(size(info.TrainingLoss)));
assert(isequal(size(info.TrainingAccuracy), [1 24]));
assert(isequal(find(~isnan(info.ValidationLoss)), [1 4 8 12 16 20 24]), mat2str(info.ValidationLoss));
assert(mean(info.TrainingLoss(end-3:end)) < mean(info.TrainingLoss(1:4)), mat2str(info.TrainingLoss));
assert(info.FinalValidationLoss == info.ValidationLoss(end));
assert(info.FinalValidationAccuracy >= 90, sprintf('validation accuracy %g', info.FinalValidationAccuracy));
assert(isequal(info.BaseLearnRate, 0.05*ones(1,24)));
YPred = classify(net, XV);
assert(abs(100*mean(YPred == YV) - info.FinalValidationAccuracy) < 1e-9);
% This Linux test build has no plotting engine: training completes with a
% warning. Tests running in parallel draw figures in the same process, so the
% figure count is not checked here; the browser suite checks the two panels.

function [X, Y] = makeData(n)
    X = zeros(6,6,1,n);
    labels = mod(0:n-1,2)';
    for k = 1:n
        X(:,:,1,k) = 0.1*rand(6,6);
        if labels(k) == 1
            X(1:3,1:3,1,k) = X(1:3,1:3,1,k) + 1;
        else
            X(4:6,4:6,1,k) = X(4:6,4:6,1,k) + 1;
        end
    end
    Y = categorical(labels);
end
"#,
    )
    .unwrap_or_else(|error| panic!("trainNetwork validation: {error:?}"));
}

/// addLayers appends layers connected to each other in order; connectLayers
/// joins a branch to a named input port.
#[test]
fn add_and_connect_layers_edit_graphs_and_networks() {
    execute_source(
        r#"
lgraph = layerGraph([imageInputLayer([6 6 1],Normalization="none",Name="in")
    convolution2dLayer(3,4,Padding="same",Name="c1")
    additionLayer(2,Name="add")
    fullyConnectedLayer(2,Name="fc")]);
lgraph = addLayers(lgraph, [convolution2dLayer(1,4,Name="skip"); reluLayer(Name="skiprelu")]);
assert(numel(lgraph.Layers) == 6);
assert(isequal(lgraph.Connections.Source(end), "skip") && isequal(lgraph.Connections.Destination(end), "skiprelu"));
lgraph = connectLayers(lgraph, "in", "skip");
lgraph = connectLayers(lgraph, "skiprelu", "add/in2");
assert(height(lgraph.Connections) == 6);
try
    connectLayers(lgraph, "c1", "add/in2");
    error('expected an already-connected error');
catch err
    assert(contains(err.message, 'already connected'), err.message);
end
try
    addLayers(lgraph, reluLayer(Name="c1"));
    error('expected a duplicate-name error');
catch err
    assert(contains(err.message, 'unique'), err.message);
end
"#,
    )
    .unwrap_or_else(|error| panic!("addLayers/connectLayers: {error:?}"));
}

/// A dlnetwork edit that leaves a layer unconnected returns an uninitialized
/// network, as R2026a does; connecting it and calling `initialize` sets the
/// missing learnables and keeps the set ones. initialize(net,X) takes sizes
/// from an example input.
#[test]
fn dlnetwork_edits_stay_uninitialized_until_initialize() {
    execute_source(
        r#"
rng(1);
net = dlnetwork([featureInputLayer(3,Name="in"); fullyConnectedLayer(4,Name="fc")]);
W = net.Layers(2).Weights;
net = addLayers(net, [reluLayer(Name="act"); fullyConnectedLayer(2,Name="fc2")]);
assert(isa(net, 'dlnetwork') && ~net.Initialized);
try
    initialize(net);
    error('expected an unconnected-layer error');
catch err
    assert(~contains(err.message, 'expected an unconnected'), err.message);
end
net = connectLayers(net, "fc", "act");
assert(~net.Initialized && height(net.Connections) == 3);
net = initialize(net);
assert(net.Initialized);
assert(isequal(net.Layers(2).Weights, W));
assert(isequal(size(net.Layers(4).Weights), [2 4]));
Y = predict(net, dlarray(ones(3,5),'CB'));
assert(isequal(size(Y), [2 5]));
same = initialize(net);
assert(isequal(same.Layers(4).Weights, net.Layers(4).Weights));
raw = dlnetwork([imageInputLayer([4 4 1],Normalization="none",Name="in"); convolution2dLayer(3,2,Name="c")], Initialize=false);
assert(~raw.Initialized);
raw = initialize(raw, dlarray(zeros(4,4,1,2),'SSCB'));
assert(raw.Initialized && isequal(size(raw.Layers(2).Weights), [3 3 1 2]));
"#,
    )
    .unwrap_or_else(|error| panic!("dlnetwork edits and initialize: {error:?}"));
}

/// trainNetwork trains a layer graph with a skip branch joined by an
/// addition layer, validates on held-out data every ValidationFrequency
/// iterations and after the last one, records one training loss and
/// accuracy per iteration, and draws the training-progress figure.
#[test]
fn train_network_trains_a_dag_with_validation_and_progress_plot() {
    execute_source(
        r#"
rng(3);
[X, Y] = makeData(40);
[XV, YV] = makeData(12);
lgraph = layerGraph([imageInputLayer([6 6 1],Normalization="none",Name="in")
    convolution2dLayer(3,4,Padding="same",Name="c1")
    reluLayer(Name="r1")
    additionLayer(2,Name="add")
    fullyConnectedLayer(2,Name="fc")
    softmaxLayer(Name="sm")
    classificationLayer(Name="out")]);
lgraph = addLayers(lgraph, convolution2dLayer(1,4,Name="skip"));
lgraph = connectLayers(lgraph, "in", "skip");
lgraph = connectLayers(lgraph, "skip", "add/in2");
options = trainingOptions('sgdm', MaxEpochs=6, MiniBatchSize=10, InitialLearnRate=0.05, ...
    Verbose=false, ValidationData={XV,YV}, ValidationFrequency=4, Plots="training-progress");
[net, info] = trainNetwork(X, Y, lgraph, options);
assert(isequal(size(info.TrainingLoss), [1 24]), mat2str(size(info.TrainingLoss)));
assert(isequal(size(info.TrainingAccuracy), [1 24]));
assert(isequal(find(~isnan(info.ValidationLoss)), [1 4 8 12 16 20 24]), mat2str(info.ValidationLoss));
assert(mean(info.TrainingLoss(end-3:end)) < mean(info.TrainingLoss(1:4)), mat2str(info.TrainingLoss));
assert(info.FinalValidationLoss == info.ValidationLoss(end));
assert(info.FinalValidationAccuracy >= 90, sprintf('validation accuracy %g', info.FinalValidationAccuracy));
assert(isequal(info.BaseLearnRate, 0.05*ones(1,24)));
YPred = classify(net, XV);
assert(abs(100*mean(YPred == YV) - info.FinalValidationAccuracy) < 1e-9);
% This Linux test build has no plotting engine: training completes with a
% warning. Tests running in parallel draw figures in the same process, so the
% figure count is not checked here; the browser suite checks the two panels.

function [X, Y] = makeData(n)
    X = zeros(6,6,1,n);
    labels = mod(0:n-1,2)';
    for k = 1:n
        X(:,:,1,k) = 0.1*rand(6,6);
        if labels(k) == 1
            X(1:3,1:3,1,k) = X(1:3,1:3,1,k) + 1;
        else
            X(4:6,4:6,1,k) = X(4:6,4:6,1,k) + 1;
        end
    end
    Y = categorical(labels);
end
"#,
    )
    .unwrap_or_else(|error| panic!("trainNetwork DAG with validation: {error:?}"));
}

/// trainNetwork(imds,layers,options) and classify(net,imds) read every image
/// and the Labels of an imageDatastore.
#[test]
fn train_network_and_classify_read_an_image_datastore() {
    let directory = tempfile::tempdir().unwrap();
    let folder = directory.path().to_string_lossy().replace('\'', "''");
    let program = format!(
        r#"root = '{folder}';
mkdir(fullfile(root,'up')); mkdir(fullfile(root,'down'));
for k = 1:6
    imwrite(uint8([255*ones(3,6); zeros(3,6)]), fullfile(root,'up',sprintf('u%d.png',k)));
    imwrite(uint8([zeros(3,6); 255*ones(3,6)]), fullfile(root,'down',sprintf('d%d.png',k)));
end
imds = imageDatastore(root, IncludeSubfolders=true, LabelSource="foldernames");
layers = [imageInputLayer([6 6 1],Normalization="none")
    convolution2dLayer(3,2)
    reluLayer
    fullyConnectedLayer(2)
    softmaxLayer
    classificationLayer];
options = trainingOptions('sgdm', MaxEpochs=10, MiniBatchSize=4, InitialLearnRate=0.001, Verbose=false);
net = trainNetwork(imds, layers, options);
YPred = classify(net, imds);
assert(iscategorical(YPred) && numel(YPred) == 12);
"#
    );
    execute_source(&program).unwrap_or_else(|error| panic!("trainNetwork(imds): {error:?}"));
}

/// R2026a dlnetwork State: a batch normalization layer contributes
/// TrainedMean and TrainedVariance rows. `forward` returns them updated with
/// the mini-batch statistics; `net.State = state` writes them to the layer,
/// whose properties are their one copy.
#[test]
fn forward_returns_batch_norm_state_rows_and_state_assignment_updates_the_layer() {
    execute_source(
        r#"
        net = dlnetwork([imageInputLayer([4 4 1],Normalization="none",Name="in"); ...
            batchNormalizationLayer(Name="bn"); fullyConnectedLayer(2,Name="fc")]);
        s0 = net.State;
        assert(isequal(s0.Layer, ["bn";"bn"]) && isequal(s0.Parameter, ["TrainedMean";"TrainedVariance"]));
        assert(extractdata(s0.Value{1}) == 0 && extractdata(s0.Value{2}) == 1);
        data = reshape(1:128, 4, 4, 1, 8) / 128;
        X = dlarray(data, "SSCB");
        [Y,state] = forward(net,X);
        mu = extractdata(state.Value{1});
        v = extractdata(state.Value{2});
        assert(abs(mu - 0.1*mean(data(:))) < 1e-6, "running mean");
        assert(v > 0.9 && v < 1, "running variance");
        assert(net.Layers(2).TrainedMean == 0, "forward leaves the input network unchanged");
        net.State = state;
        assert(abs(net.Layers(2).TrainedMean - mu) < 1e-12 && abs(net.Layers(2).TrainedVariance - v) < 1e-12);
        s1 = net.State;
        assert(abs(extractdata(s1.Value{1}) - mu) < 1e-12);
        % predict normalizes with the trained statistics and returns them unchanged.
        [~,s2] = predict(net,X);
        assert(abs(extractdata(s2.Value{1}) - mu) < 1e-12);
        "#,
    )
    .unwrap();
}

/// R2026a trainingProgressMonitor properties and methods
/// (https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/deep.trainingprogressmonitor.html).
#[test]
fn training_progress_monitor_records_metrics_and_info() {
    execute_source(
        r#"
        monitor = trainingProgressMonitor;
        assert(monitor.Progress == 0 && ~monitor.Stop && monitor.Metrics == "" && monitor.XLabel == "");
        monitor.Info = ["LearningRate","Epoch","Iteration"];
        monitor.Metrics = ["TrainingLoss","ValidationLoss","TrainingAccuracy","ValidationAccuracy"];
        monitor.XLabel = "Iteration";
        groupSubPlot(monitor,"Loss",["TrainingLoss","ValidationLoss"]);
        groupSubPlot(monitor,"Accuracy",["TrainingAccuracy","ValidationAccuracy"]);
        yscale(monitor,"Loss","log")
        monitor.Status = "Running";
        for iteration = 1:3
            updateInfo(monitor, LearningRate=0.01, Epoch=string(1) + " of " + string(2), Iteration=string(iteration) + " of 3");
            recordMetrics(monitor,iteration, TrainingLoss=1/iteration, TrainingAccuracy=10*iteration, ...
                ValidationLoss=2/iteration, ValidationAccuracy=5*iteration);
            monitor.Progress = 100*iteration/3;
        end
        assert(isequal(monitor.MetricData.TrainingLoss, [1 1; 2 1/2; 3 1/3]));
        assert(isequal(monitor.InfoData.LearningRate, [0.01;0.01;0.01]));
        assert(isequal(monitor.InfoData.Iteration, ["1 of 3";"2 of 3";"3 of 3"]));
        assert(monitor.Progress == 100 && monitor.Status == "Running");
        alias = monitor; recordMetrics(alias, 4, TrainingLoss=0.2);
        assert(size(monitor.MetricData.TrainingLoss,1) == 4, "handle semantics");
        f = findobj('Type','figure','Name','Training Progress');
        assert(~isempty(f));
        threw = false;
        try, recordMetrics(monitor,5,Unknown=1); catch, threw = true; end
        assert(threw, "undeclared metric");
        threw = false;
        try, trainingProgressMonitor(Metrics="1bad"); catch, threw = true; end
        assert(threw, "invalid metric name");
        m2 = trainingProgressMonitor(Metrics=["TrainingLoss","ValidationLoss"], XLabel="Iteration", Visible="off");
        groupSubPlot(m2,"Loss",["TrainingLoss","ValidationLoss"]);
        yscale(m2,"Loss","log")
        recordMetrics(m2,1,TrainingLoss=0.5,ValidationLoss=0.6);
        assert(m2.Visible == "off");
        [XTrain,YTrain,anglesTrain] = digitTrain4DArrayData;
        assert(isequal(size(XTrain), [28 28 1 5000]) && isa(XTrain,'double'));
        assert(iscategorical(YTrain), "YTrain class " + class(YTrain));
        assert(isequal(size(YTrain), [5000 1]), "YTrain size " + mat2str(size(YTrain)));
        assert(isequal(size(anglesTrain), [5000 1]) && all(abs(anglesTrain) <= 45));
        % Dot assignment validates like the constructor.
        m3 = trainingProgressMonitor;
        threw = false; try, m3.Progress = 101; catch, threw = true; end
        assert(threw, "Progress range");
        threw = false; try, m3.Progress = "x"; catch, threw = true; end
        assert(threw, "Progress numeric");
        threw = false; try, m3.Metrics = "1bad"; catch, threw = true; end
        assert(threw, "Metrics names");
        threw = false; try, m3.Info = "a b"; catch, threw = true; end
        assert(threw, "Info names");
        threw = false; try, m3.Visible = "maybe"; catch, threw = true; end
        assert(threw, "Visible on/off");
        threw = false;
        try, m3.Stop = true; catch, threw = true; end
        assert(threw && ~m3.Stop, "Stop is read-only");
        threw = false;
        try, m3.MetricData = struct(); catch, threw = true; end
        assert(threw, "MetricData is read-only");
        % New Metrics and Info names appear in MetricData/InfoData at once.
        m3.Metrics = ["Loss","Accuracy"];
        m3.Info = "Epoch";
        assert(isequal(fieldnames(m3.MetricData), {'Loss';'Accuracy'}));
        assert(isequal(size(m3.MetricData.Loss), [0 2]) && isfield(m3.InfoData, 'Epoch'));
        % The heading shows Status, Progress and the latest Info values.
        m3.Status = "Running";
        updateInfo(m3, Epoch="1 of 2");
        m3.Progress = 25;
        f3 = gcf;
        sg = get(f3,'SGTitle');
        assert(~isempty(sg), "figure " + string(f3.Number) + " has no SGTitle");
        heading = get(sg,'String');
        heading = join(string(heading), newline);
        assert(contains(heading, "Status: Running") && contains(heading, "Progress: 25%") && contains(heading, "Epoch: 1 of 2"), heading);
        % The Stop button's callback sets Stop.
        % A headless session has no app host, so the window has no button there.
        stop = findobj(f3,'Tag','TrainingProgressStop');
        assert(numel(stop) <= 1, "at most one Stop button after redraws");
        if ~isempty(stop)
            cb = get(stop,'Callback');
            cb(stop, []);
            assert(m3.Stop, "Stop button sets Stop");
        end
        "#,
    )
    .unwrap();
}

/// mse, l1loss, l2loss and huber: weights, Reduction, NormalizationFactor,
/// TransitionPoint, error forms, and gradients through dlfeval/dlgradient.
#[test]
fn regression_losses_options_and_gradients() {
    execute_source(
        r#"
        Y = dlarray([1 -2 3; 0.5 4 -1],'CB');
        T = [0 0 0; 0 0 0];
        d = extractdata(Y) - T;
        % Reductions and normalizations.
        assert(extractdata(l2loss(Y,T)) == sum(d(:).^2)/3);
        assert(extractdata(l2loss(Y,T,NormalizationFactor="all-elements")) == sum(d(:).^2)/6);
        assert(extractdata(l1loss(Y,T,NormalizationFactor="none")) == sum(abs(d(:))));
        u = l1loss(Y,T,Reduction="none");
        assert(isa(u,'dlarray') && isequal(size(u), [2 3]) && isequal(extractdata(u), abs(d)));
        % Weights: channel vector, mask-included normalization.
        w = [2; 1];
        assert(abs(extractdata(l1loss(Y,T,w)) - sum(sum(abs(d).*w))/3) < 1e-12);
        m = logical([1 0 1; 1 1 0]);
        mi = extractdata(l2loss(Y,T,Mask=m,NormalizationFactor="mask-included"));
        assert(isfinite(mi) && mi > 0, "mask-included normalization");
        assert(abs(extractdata(l2loss(Y,T,Mask=m,NormalizationFactor="none")) - sum(d(m).^2)) < 1e-12);
        % Huber transition point.
        delta = 2;
        h = (abs(d)<=delta).*0.5.*d.^2 + (abs(d)>delta).*(delta*abs(d) - 0.5*delta^2);
        assert(abs(extractdata(huber(Y,T,TransitionPoint=delta)) - sum(h(:))/3) < 1e-12);
        % mse is half the squared error over the observations.
        assert(abs(extractdata(mse(Y,T)) - sum(d(:).^2)/(2*3)) < 1e-12);
        % Unformatted data needs DataFormat; plain numeric data needs a dlarray.
        threw = false; try, l2loss(dlarray([1 2]),[0 0]); catch, threw = true; end
        assert(threw, "DataFormat required");
        assert(extractdata(l2loss(dlarray([1 2]),[0 0],DataFormat="CB")) == 2.5);
        threw = false; try, l2loss([1 2],[0 0],DataFormat="CB"); catch, threw = true; end
        assert(threw, "a dlarray operand is required");
        threw = false; try, mse(Y,T,Reduction="none"); catch, threw = true; end
        assert(threw, "mse has no Reduction option");
        threw = false; try, l1loss(Y,T,TransitionPoint=2); catch, threw = true; end
        assert(threw, "TransitionPoint is huber only");
        threw = false; try, l1loss(Y,T,NormalizationFactor="mask-included"); catch, threw = true; end
        assert(threw, "mask-included needs Mask");
        % Gradients.
        X = dlarray([0.5 -3; 2 0.25],'CB');
        T2 = [0 0; 0 0];
        x = extractdata(X);
        [g1,g2,g3,g4] = dlfeval(@grads,X,T2);
        assert(max(abs(extractdata(g1) - (x - T2)/2), [], 'all') < 1e-12, "mse gradient");
        assert(max(abs(extractdata(g2) - sign(x - T2)/2), [], 'all') < 1e-12, "l1loss gradient");
        assert(max(abs(extractdata(g3) - 2*(x - T2)/2), [], 'all') < 1e-12, "l2loss gradient");
        hd = (abs(x)<=1).*x + (abs(x)>1).*sign(x);
        assert(max(abs(extractdata(g4) - hd/2), [], 'all') < 1e-12, "huber gradient");
        % ctc: brute-force likelihood and a finite-difference gradient.
        P = [0.6 0.3 0.2; 0.3 0.5 0.3; 0.1 0.2 0.5];
        P = reshape(P,3,1,3);
        Yc = dlarray(P,"CBT");
        lab = [2 3];
        % Alignments of "2 3" over 3 frames with blank 1: 223 233 123 213 231.
        paths = [2 2 3; 2 3 3; 1 2 3; 2 1 3; 2 3 1];
        pr = 0;
        for i = 1:size(paths,1)
            pr = pr + P(paths(i,1),1,1)*P(paths(i,2),1,2)*P(paths(i,3),1,3);
        end
        lc = ctc(Yc,lab,true(3,1,3),true(1,2));
        assert(abs(extractdata(lc) + log(pr)) < 1e-12, "ctc likelihood");
        lb = ctc(dlarray(P([2 1 3],:,:),"CBT"),[1 3],true(3,1,3),true(1,2),BlankIndex=2);
        assert(abs(extractdata(lb) - extractdata(lc)) < 1e-12, "BlankIndex");
        assert(abs(extractdata(ctc(dlarray(P([2 3 1],:,:),"CBT"),[1 2],true(3,1,3),true(1,2),BlankIndex="last")) - extractdata(lc)) < 1e-12, "BlankIndex last");
        gc = dlfeval(@ctcgrad,Yc,lab);
        h = 1e-6; fd = zeros(3,1,3);
        for k = 1:9
            Pp = P; Pp(k) = Pp(k) + h;
            fd(k) = (extractdata(ctc(dlarray(Pp,"CBT"),lab,true(3,1,3),true(1,2))) - extractdata(lc))/h;
        end
        assert(max(abs(extractdata(gc) - fd), [], 'all') < 1e-4, "ctc gradient");
        threw = false; try, ctc(Yc,[1 3],true(3,1,3),true(1,2)); catch, threw = true; end
        assert(threw, "targets must not contain the blank");
        function g = ctcgrad(Y,lab)
            g = dlgradient(ctc(Y,lab,true(3,1,3),true(1,2)),Y);
        end
        function [g1,g2,g3,g4] = grads(X,T)
            g1 = dlgradient(mse(X,T),X);
            g2 = dlgradient(l1loss(X,T),X);
            g3 = dlgradient(l2loss(X,T),X);
            g4 = dlgradient(huber(X,T),X);
        end
        "#,
    )
    .unwrap();
}

/// adamupdate over a dlnetwork (its Learnables), a struct and a cell array:
/// each leaf takes the numeric Adam step, the network keeps its layers, and
/// the moment outputs follow the gradient container.
#[test]
fn adamupdate_updates_dlnetwork_learnables_and_containers() {
    execute_source(
        "net = dlnetwork([featureInputLayer(3) fullyConnectedLayer(2)]);\n\
         g = net.Learnables; g.Value = cellfun(@(v) dlarray(ones(size(v))), g.Value, 'UniformOutput', false);\n\
         [net2,m,v] = adamupdate(net,g,[],[],1);\n\
         assert(isa(net2,'dlnetwork') && istable(m) && istable(v));\n\
         assert(isequal(m.Layer, net.Learnables.Layer) && isequal(m.Parameter, net.Learnables.Parameter));\n\
         w0 = extractdata(net.Learnables.Value{1}); w1 = extractdata(net2.Learnables.Value{1});\n\
         assert(max(abs(w1(:) - (w0(:) - 0.001))) < 1e-9, 'first Adam step is lr*sign(g)');\n\
         assert(max(abs(extractdata(m.Value{1}(:)) - 0.1)) < 1e-12 && max(abs(extractdata(v.Value{1}(:)) - 0.001)) < 1e-12);\n\
         [net3,m,v] = adamupdate(net2,g,m,v,2,0.01);\n\
         w2 = extractdata(net3.Learnables.Value{1});\n\
         assert(max(abs(w2(:) - (w1(:) - 0.01))) < 1e-9, 'second step with learnRate 0.01');\n\
         p = struct('w', [1 2], 'b', {{3}});\n\
         gp = struct('w', [1 -1], 'b', {{2}});\n\
         [p2,mp,vp] = adamupdate(p,gp,[],[],1);\n\
         assert(isstruct(p2) && iscell(p2.b) && isstruct(mp) && isstruct(vp));\n\
         assert(max(abs(p2.w - [0.999 2.001])) < 1e-9 && abs(p2.b{1} - 2.999) < 1e-9);\n\
         threw = false; try, adamupdate(p,struct('w',[1 1]),[],[],1); catch, threw = true; end\n\
         assert(threw, 'mismatched containers');\n",
    )
    .unwrap();
}

/// A custom datastore derives from matlab.io.Datastore and
/// matlab.io.datastore.Subsettable (multiple inheritance), implements read,
/// hasdata, reset, numobservations and subsetByReadIndices, and inherits
/// readall, subset, partition, shuffle and numpartitions. minibatchqueue
/// reads it, and a datastore that is not subsettable is refused for the
/// "background" PreprocessingEnvironment.
#[test]
fn minibatchqueue_reads_a_subsettable_custom_datastore() {
    execute_source(doc_examples::MINIBATCHQUEUE_READS_A_SUBSETTABLE_CUSTOM_DATASTORE).unwrap();
}

/// minibatchqueue reads a custom datastore only as it needs mini-batches:
/// a datastore that is not subsettable as a stream of reads, a subsettable
/// one through subsetByReadIndices of the selected observations. preview of a
/// custom datastore returns the first eight rows from a copy.
#[test]
fn minibatchqueue_reads_custom_datastores_lazily() {
    execute_source(doc_examples::MINIBATCHQUEUE_READS_CUSTOM_DATASTORES_LAZILY).unwrap();
}

/// feval, arrayfun and cellfun call a method of a user class.
#[test]
fn builtins_call_user_class_methods() {
    execute_source(doc_examples::BUILTINS_CALL_USER_CLASS_METHODS).unwrap();
}

/// An indexing error through a variable that shadows a function (here
/// `single`, a dlarray) carries the statement's source location.
#[test]
fn shadowed_function_index_error_has_a_source_location() {
    let error =
        execute_source("single = dlarray(5);\nI = uint8(magic(4));\ny = single(I);\n").unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:IndexOutOfBounds"),
        "{error:?}"
    );
    assert!(error.span.is_some(), "{error:?}");
}

/// Custom layers (classes derived from nnet.layer.Layer) in a network:
/// predict and forward call their predict method between the built-in
/// layers, and a layer without nnet.layer.Formattable receives unformatted
/// data. (layerGraph wiring of custom-layer ports and the dlfeval refusal
/// are open; see lanes/deeplearning.md round 17.)
#[test]
fn custom_layers_run_their_predict_method_in_networks() {
    execute_source(
        r#"
probe = scaleLayer('probe', 3);
assert(isa(probe, 'nnet.layer.Layer') && probe.NumInputs == 1 && probe.NumOutputs == 1);
assert(isequal(probe.InputNames, {'in'}) && isequal(probe.OutputNames, {'out'}));
assert(isempty(probe.Description) && strcmp(probe.Type, 'Scale'));
layers = [featureInputLayer(3, Normalization="none", Name="in")
    scaleLayer('scale', 2)
    fullyConnectedLayer(2, Name="fc", Weights=[1 0 0; 0 1 1], Bias=[0; 0])];
assert(strcmp(class(layers(2)), 'scaleLayer'));
net = dlnetwork(layers);
assert(strcmp(class(net.Layers(2)), 'scaleLayer') && net.Layers(2).Factor == 2);
X = dlarray(single([1 2; 3 4; 5 6]), "CB");
Y = predict(net, X);
assert(strcmp(dims(Y), 'CB'));
assert(isequal(extractdata(Y), single([2 4; 16 20])), mat2str(extractdata(Y)));
text = evalc('net.Layers');
assert(~isempty(regexp(text, '2   ''scale''\s+Scale\s+scaleLayer', 'once')), text);
Y = forward(net, X);
assert(isequal(extractdata(Y), single([2 4; 16 20])));


classdef scaleLayer < nnet.layer.Layer
    properties
        Factor
    end
    methods
        function obj = scaleLayer(name, factor)
            obj.Name = name;
            obj.Type = 'Scale';
            obj.Factor = factor;
        end
        function Z = predict(obj, X)
            Z = obj.Factor * X;
        end
    end
end

"#,
    )
    .unwrap();
}

/// Tracing a network with custom layers under dlfeval is refused: the custom
/// layers run their predict method without a gradient tape.
#[test]
fn dlfeval_refuses_networks_with_custom_layers() {
    execute_source(
        r#"
layers = [featureInputLayer(3, Normalization="none", Name="in")
    scaleLayer('scale', 2)
    fullyConnectedLayer(2, Name="fc", Weights=[1 0 0; 0 1 1], Bias=[0; 0])];
net = dlnetwork(layers);
X = dlarray(single([1 2; 3 4; 5 6]), "CB");
refused = false;
try
    dlfeval(@(n, x) sum(forward(n, x), 'all'), net, X);
catch err
    refused = contains(err.message, 'networks with custom layers support inference only');
end
assert(refused);


classdef scaleLayer < nnet.layer.Layer
    properties
        Factor
    end
    methods
        function obj = scaleLayer(name, factor)
            obj.Name = name;
            obj.Factor = factor;
        end
        function Z = predict(obj, X)
            Z = obj.Factor * X;
        end
    end
end

"#,
    )
    .unwrap();
}
