#[path = "support/mod.rs"]
mod test_helpers;

use test_helpers::execute_source;

#[test]
fn standalone_softmax_matches_the_network_and_keeps_axes_and_tape_provenance() {
    execute_source(
        r#"
        n = single([1000 2; 1000 2]);
        assert(isequal(softmax(n), single([0.5 0.5; 0.5 0.5])));
        assert(isequal(softmax('output'), [0 1]) && softmax('fullderiv') == 1);
        assert(iscell(softmax('fpnames')) && isempty(softmax('fpnames')));
        layer = softmaxLayer(Name="prob");
        assert(layer.NumInputs == 1 && layer.NumOutputs == 1);
        assert(strcmp(layer.InputNames{1}, 'in') && strcmp(layer.OutputNames{1}, 'out'));
        % dlarray stores dimensions in S, C, B, T, U order, so 3-by-2 'BC'
        % data becomes 2-by-3 'CB' (channels down, observations across).
        x = dlarray(single([0 0; 0 0; 0 0]), 'BC');
        assert(strcmp(x.Format, 'CB') && isequal(size(x), [2 3]));
        [y, dx] = dlfeval(@softmaxGradient, x);
        assert(strcmp(y.Format, 'CB') && isequal(y.Data, single(0.5*ones(2,3))));
        assert(isequal(dx.Data, single([0.25 1 -0.5; -0.25 -1 0.5])));
        xraw = dlarray(x.Data);
        p = softmax(xraw, 'DataFormat', "CB");
        assert(strcmp(p.Format, '') && isequal(p.Data, y.Data));
        net = dlnetwork({inputLayer([NaN 2], "BC"); layer});
        pn = predict(net, x);
        assert(isequal(pn.Data, y.Data));
        function [y, dx] = softmaxGradient(x)
            y = x.softmax();
            dx = dlgradient(sum(y .* single([1 4 -2; 0 0 0]), 'all'), x);
        end
        "#,
    )
    .expect("standalone softmax, constructor, network and host reverse use one channel kernel");
}

#[test]
fn configured_input_with_dropout_preserves_axes_and_reuses_the_rng_mask_in_reverse() {
    execute_source(
        r#"
        input = inputLayer([2 NaN NaN], 'CBT', 'Name', 'stream');
        drop = dropoutLayer('Name', 'mask');
        net = dlnetwork([input; drop]);
        data = single(ones(2, 4, 8));
        x = dlarray(data, 'CBT');
        rng(173);
        expected = single(rand(2, 4, 8) >= 0.5) .* single(2);
        rng(173);
        [y, dx] = dlfeval(@runDropout, net, x);
        assert(strcmp(y.Format, 'CBT') && strcmp(class(y.Data), 'single'));
        assert(isequal(y.Data, expected) && isequal(dx.Data, expected));
        assert(isequal(size(dx.Data), [2 4 8]));
        rng(173);
        result = predict(net, x);
        assert(isequal(result.Data, data));
        assert(isequal(predict(net, data), data));
        assert(isequal(single(rand(2, 4, 8) >= 0.5) .* single(2), expected));
        zero = dlnetwork({input; dropoutLayer(0)});
        rng(173);
        identity = forward(zero, x);
        assert(isequal(identity.Data, data));
        assert(isequal(single(rand(2, 4, 8) >= 0.5) .* single(2), expected));
        rng(173);
        empty = forward(net, dlarray(zeros(2, 0, 8, 'single'), 'CBT'));
        assert(strcmp(empty.Format, 'CBT') && isempty(empty.Data));
        assert(isequal(single(rand(2, 4, 8) >= 0.5) .* single(2), expected));
        function [y, dx] = runDropout(net, x)
            y = forward(net, x);
            dx = dlgradient(sum(y, 'all'), x);
        end
        "#,
    )
    .expect("configured input and dropout share the network axes, random stream and tape");
}

#[test]
fn compiled_gru_uses_one_owned_state_and_differentiates_last_output() {
    execute_source(
        r#"
        gru = gruLayer(1, 'OutputMode', 'last', 'StateActivationFunction', 'relu', ...
            'InputWeights', single([0;0;1]), 'RecurrentWeights', single([0;0;0]), ...
            'Bias', single([0;0;0]), 'HiddenState', single(0.5), 'Name', 'memory');
        net = dlnetwork({sequenceInputLayer(1); gru});
        x = dlarray(single(reshape([1 1 2 2], 1, 2, 2)), 'CBT');
        [y, state] = forward(net, x);
        assert(strcmp(y.Format, 'CB') && isequal(y.Data, single([1.375 1.375])));
        assert(isequal(size(state.Value), [1 1]) && strcmp(state.Parameter(1), 'HiddenState'));
        assert(isequal(state.Value{1}.Data, single([1.375 1.375])));
        grad = dlfeval(@gruGradient, net, x);
        assert(isequal(grad.Data, single(reshape([0.25 0.25 0.5 0.5], 1, 2, 2))));
        function dx = gruGradient(net, x)
            dx = dlgradient(sum(forward(net, x), 'all'), x);
        end
        "#,
    )
    .expect("explicit hidden initialization, last output, State view, and BPTT");
}

#[test]
fn compiled_gru_binds_named_hidden_ports_and_differentiates_the_supplied_state() {
    execute_source(
        r#"
        gru = gruLayer(1, 'StateActivationFunction', 'relu', ...
            'InputWeights', single([0;0;1]), 'RecurrentWeights', single([0;0;0]), ...
            'Bias', single([0;0;0]), 'Name', 'memory', ...
            'HasStateInputs', true, 'HasStateOutputs', true);
        x = dlarray(single(reshape([1 1 2 2], 1, 2, 2)), 'CBT');
        h0 = dlarray(single([0.5 1.5]), 'CB');
        net = dlnetwork({sequenceInputLayer(1, 'Name', 'sequence'); gru}, x, h0);
        assert(strcmp(net.InputNames{1}, 'sequence'));
        assert(strcmp(net.InputNames{2}, 'memory/hidden'));
        assert(strcmp(net.OutputNames{1}, 'memory/out'));
        assert(strcmp(net.OutputNames{2}, 'memory/hidden'));
        [y, h, state] = forward(net, x, h0);
        assert(strcmp(y.Format, 'CBT') && strcmp(h.Format, 'CB'));
        assert(isequal(h.Data, single([1.375 1.625])));
        initialState = net.State;
        assert(isempty(state.Value) && isempty(initialState.Value));
        [predHidden, predSequence, predState] = predict(net, x, h0, 'Outputs', ["memory/hidden", "memory/out"]);
        assert(isequal(h.Data, predHidden.Data) && isequal(y.Data, predSequence.Data));
        assert(isempty(predState.Value));
        hiddenFirst = dlnetwork({sequenceInputLayer(1); gru}, x, h0, 'OutputNames', "memory/hidden");
        onlyHidden = forward(hiddenFirst, x, h0);
        assert(isequal(onlyHidden.Data, h.Data));
        [dx, dh0] = dlfeval(@hiddenGradient, net, x, h0);
        assert(isequal(dh0.Data, single([0.25 0.25])));
        assert(isequal(dx.Data, single(reshape([0.25 0.25 0.5 0.5], 1, 2, 2))));
        function [dx, dh0] = hiddenGradient(net, x, h0)
            h = forward(net, x, h0, 'Outputs', "memory/hidden");
            [dx, dh0] = dlgradient(sum(h, 'all'), x, h0);
        end
        "#,
    )
    .expect("named GRU outputs, external hidden input, and host tape use one recurrent trace");
}

#[test]
fn compiled_gru_initializes_one_implicit_channel_for_bt_inputs() {
    execute_source(
        r#"
        inp = inputLayer([NaN NaN], 'BT');
        gru = gruLayer(1, 'StateActivationFunction', 'relu', ...
            'InputWeightsInitializer', 'ones', 'RecurrentWeights', [0;0;0], ...
            'Bias', [0;0;0]);
        net = dlnetwork({inp; gru});
        x = dlarray([1 2;1 2], 'BT');
        y = forward(net, x);
        assert(net.Initialized && strcmp(y.Format, 'CBT'));
        assert(isequal(size(y.Data), [1 2 2]));
        assert(y.Data(1,1,2) > y.Data(1,1,1));
        "#,
    )
    .expect("a documented BT input uses one implicit channel in GRU initialization and execution");
}

#[test]
fn configured_input_with_dropout_passes_training_mask_to_the_supervised_loss() {
    execute_source(
        r#"
        input = inputLayer([NaN 1], 'BC');
        dense = fullyConnectedLayer(1, 'Weights', 1, 'Bias', 0);
        layers = [input; dropoutLayer(0.5); dense];
        opts = trainingOptions('adam', 'MaxEpochs', 1, 'MiniBatchSize', 64, 'Shuffle', 'never');
        rng(173);
        expected = 4 * sum(rand(64, 1) >= 0.5) / 64;
        rng(173);
        [trained, info] = trainnet(ones(64, 1), zeros(64, 1), layers, 'mse', opts);
        assert(info.TrainingLoss == expected);
        assert(~isequal(predict(trained, ones(64, 1)), ones(64, 1)));
        "#,
    )
    .expect("trainnet uses the sampled mask and updates canonical learnables through its trace");
}

#[test]
fn configured_input_rejects_mismatches_and_supports_unformatted_and_permuted_axes() {
    execute_source(
        r#"
        input = inputLayer([NaN 2], 'BC', 'Name', 'in');
        net = dlnetwork({input; dropoutLayer(0.25)});
        data = single(reshape(1:6, 2, 3));
        x = dlarray(data, 'CB');
        y = predict(net, x);
        assert(strcmp(y.Format, 'CB') && isequal(y.Data, data));
        raw = inputLayer([2 3]);
        unformatted = dlnetwork({raw; dropoutLayer(0)});
        d = dlarray(data);
        y2 = forward(unformatted, d);
        assert(strcmp(y2.Format, '') && isequal(y2.Data, data));
        "#,
    )
    .expect("inputLayer checks sizes in declared axes and preserves the supplied payload");
    let error = execute_source(
        "net = dlnetwork({inputLayer([2 NaN], 'CB'); dropoutLayer(0)}); forward(net, dlarray(ones(3, 2), 'CB'));",
    ).expect_err("fixed extent mismatch must fail");
    assert!(
        error
            .to_string()
            .contains("input extents do not match InputSize"),
        "{error}"
    );
}

#[test]
fn bracket_layer_vectors_retain_concrete_classes_and_execute_as_networks() {
    execute_source(
        r#"
        input = inputLayer([2 NaN], 'CB', Name="features");
        drop = dropoutLayer(0.25, 'Name', 'mask');
        soft = softmaxLayer('Name', 'probabilities');
        layers = [input; drop; soft];
        assert(isequal(size(layers), [3 1]));
        assert(strcmp(class(layers), 'nnet.cnn.layer.Layer'));
        assert(isa(layers, 'nnet.cnn.layer.Layer') && isa(drop, 'nnet.cnn.layer.Layer'));
        assert(strcmp(class(layers(2)), class(drop)) && layers(2).Probability == 0.25);
        same = layers([2 2]);
        assert(strcmp(class(same), class(drop)) && numel(same) == 2);
        mixed = layers([1 3]);
        assert(strcmp(class(mixed), class(layers)) && strcmp(class(mixed(2)), class(soft)));
        copy = mixed;
        copy(1) = soft;
        assert(strcmp(class(copy), class(soft)) && strcmp(class(mixed), class(layers)));
        copy(3) = drop;
        assert(strcmp(class(copy), class(layers)) && strcmp(class(copy(3)), class(drop)));
        copy(3) = [];
        assert(strcmp(class(copy), class(soft)) && numel(copy) == 2);
        row = [input drop soft];
        assert(isequal(size(row), [1 3]) && strcmp(class(row(2)), class(drop)));
        matrix = cat(1, row, row);
        assert(isequal(size(matrix), [2 3]) && strcmp(class(matrix(1, 2)), class(drop)));
        net = dlnetwork(layers);
        assert(isequal(size(net.Layers), [3 1]) && strcmp(class(net.Layers), class(layers)));
        assert(strcmp(class(net.Layers(2)), class(drop)) && net.Layers(2).Probability == 0.25);
        y = predict(net, dlarray(single(zeros(2, 3)), 'CB'));
        assert(isequal(y.Data, single(0.5 * ones(2, 3))));
        "#,
    )
    .expect("homogeneous and heterogeneous Layer selections share the object-array owner");
    let error = execute_source("a = [dropoutLayer, dlarray(1)];")
        .expect_err("an unrelated object must not enter a Layer array");
    assert!(error.to_string().contains("Layer family"), "{error}");
    execute_source("net = dlnetwork([inputLayer([2 NaN], 'CB'); dropoutLayer]); net.Layers(2) = dropoutLayer(0.25);")
        .expect_err("the canonical Layers property remains read-only");
}

#[test]
fn compiled_nested_gradient_targets_preserve_native_leaf_values_and_requested_prefix() {
    execute_source(
        r#"
        x = dlarray(single([1 2 3]), 'CB');
        [loss, gradients] = dlfeval(@nestedGradients, x);
        assert(loss.Data == single(14));
        assert(iscell(gradients) && isequal(size(gradients), [1 2]));
        inner = gradients{1};
        first = inner{1};
        second = gradients{2};
        assert(strcmp(class(first.Data), 'single'));
        assert(strcmp(class(second.Data), 'single'));
        assert(strcmp(first.Format, 'CB'));
        assert(isequal(first.Data, single([2 4 6])));
        assert(isequal(second.Data, single([2 4 6])));
        function [loss, gradients] = nestedGradients(x)
            loss = sum(x .* x, 'all');
            targets = {{x}, x};
            gradients = dlgradient(loss, targets, uint8(9));
        end
        "#,
    )
    .expect(
        "compiled nested target traversal preserves class/format and ignores unrequested targets",
    );
}

#[test]
fn compiled_temporal_pooling_preserves_axes_precision_and_state_output() {
    execute_source(
        r#"
        net = dlnetwork({sequenceInputLayer(2); globalAveragePooling1dLayer(); regressionLayer()});
        data = single(reshape(1:24, 2, 3, 4));
        x = dlarray(data, 'CBT');
        [y, state] = forward(net, x);
        assert(strcmp(class(y.Data), 'single'));
        assert(strcmp(y.Format, 'CB'));
        assert(isequal(y.Data, single([10 12 14; 11 13 15])));
        assert(strcmp(class(state), 'table'));
        assert(isempty(state.Value));
        [raw, nextState] = predict(net, data);
        assert(strcmp(class(raw), 'single'));
        assert(isequal(raw, single([10 11; 12 13; 14 15])));
        assert(strcmp(class(nextState), 'table'));
        assert(isempty(nextState.Value));
        "#,
    )
    .expect("compiled public forward/predict use their distinct semantic axis presentations");
}

#[test]
fn compiled_prediction_reverse_inverts_rank_changing_output_presentation() {
    execute_source(
        r#"
        net = dlnetwork({sequenceInputLayer(2); globalAveragePooling1dLayer()});
        x = dlarray(single(reshape(1:24, 2, 3, 4)));
        [loss, gradient] = dlfeval(@weightedPrediction, net, x);
        assert(strcmp(class(loss.Data), 'single'), 'weighted loss must retain single');
        assert(strcmp(class(gradient.Data), 'single'), 'prediction gradient must retain single');
        assert(loss.Data == single(275), 'weighted prediction loss must equal 275');
        expected = repmat(single([1 2 3; 4 5 6]) / single(4), 1, 1, 4);
        assert(isequal(size(gradient.Data), [2 3 4]), 'prediction gradient must restore CBT geometry');
        assert(isequal(gradient.Data, expected), 'prediction gradient must invert the presentation permutation');
        function [loss, gradient] = weightedPrediction(net, x)
            prediction = predict(net, x);
            assert(strcmp(prediction.Format, ''), 'unformatted prediction must remain unformatted');
            weights = dlarray(single([1 4; 2 5; 3 6]));
            loss = sum(prediction .* weights, 'all');
            gradient = dlgradient(loss, x);
        end
        "#,
    )
    .expect("compiled public callback retains the source CBT adjoint behind a BC prediction");
}

#[test]
fn batch_normalization_predicts_with_trained_statistics_and_dlnetwork_initializes_constructed_layers(
) {
    // R2026a batchNormalizationLayer: prediction uses TrainedMean and
    // TrainedVariance; dlnetwork initializes Scale (ones), Offset (zeros),
    // TrainedMean (zeros) and TrainedVariance (ones), and the documented
    // Glorot initializer for constructed convolution and fully connected layers.
    execute_source(
        r#"
        layers = [imageInputLayer([4 4 2], Normalization="none", Name="in")
            convolution2dLayer(3, 3, Name="conv")
            batchNormalizationLayer(Name="bn")
            reluLayer(Name="relu")
            fullyConnectedLayer(5, Name="fc")
            softmaxLayer(Name="sm")];
        net = dlnetwork(layers);
        assert(iscell(net.InputNames) && strcmp(net.InputNames{1}, 'in'));
        assert(iscell(net.OutputNames) && strcmp(net.OutputNames{1}, 'sm'));
        L = net.Learnables;
        assert(height(L) == 6);
        assert(isequal(L.Layer', ["conv" "conv" "bn" "bn" "fc" "fc"]));
        assert(isequal(L.Parameter', ["Weights" "Bias" "Offset" "Scale" "Weights" "Bias"]));
        W = extractdata(L.Value{1});
        assert(isequal(size(W), [3 3 2 3]) && any(W(:) ~= 0));
        assert(all(abs(W(:)) <= sqrt(6 / (9*2 + 9*3)) + 1e-6));
        assert(isequal(size(extractdata(L.Value{3})), [1 1 3]) && all(extractdata(L.Value{3}) == 0));
        assert(all(extractdata(L.Value{4}) == 1));
        bn = net.Layers(3);
        assert(isequal(size(bn.TrainedMean), [1 1 3]) && all(bn.TrainedMean(:) == 0));
        assert(all(bn.TrainedVariance(:) == 1));
        X = dlarray(rand(4, 4, 2, 3, 'single'), 'SSCB');
        Y = predict(net, X);
        assert(strcmp(dims(Y), 'CB') && isequal(size(Y), [5 3]));
        y = extractdata(Y);
        assert(isa(y, 'single') && ~isa(y, 'dlarray'));
        assert(max(abs(sum(y, 1) - 1)) < 1e-5);

        % Trained statistics: y = Scale.*(x - mean)./sqrt(var + eps) + Offset.
        bn2 = batchNormalizationLayer(Name="bn", TrainedMean=reshape([1 -2], 1, 1, 2), ...
            TrainedVariance=reshape([4 9], 1, 1, 2), Scale=reshape([2 1], 1, 1, 2), ...
            Offset=reshape([0.5 -1], 1, 1, 2), Epsilon=1e-5);
        net2 = dlnetwork([imageInputLayer([2 1 2], Normalization="none", Name="in"); bn2]);
        x = reshape([3 5 1 4], 2, 1, 2);
        z = extractdata(predict(net2, dlarray(x, 'SSC')));
        want = reshape([2*(3-1)/sqrt(4+1e-5)+0.5, 2*(5-1)/sqrt(4+1e-5)+0.5, ...
            (1+2)/sqrt(9+1e-5)-1, (4+2)/sqrt(9+1e-5)-1], 2, 1, 2);
        assert(max(abs(z(:) - want(:))) < 1e-12);
        assert(isempty(dims(dlarray(1:3))) && ischar(dims(dlarray(1:3))));
        "#,
    )
    .expect("batch normalization inference and constructed-layer initialization");
}

#[test]
fn traced_sum_along_a_dimension_records_its_own_adjoint() {
    // R2026a dlarray.sum: sum(X) reduces the first non-singleton dimension,
    // also inside dlfeval.
    execute_source(
        r#"
        x = dlarray([1 2 3; 4 5 6]);
        [s, g] = dlfeval(@f, x);
        assert(extractdata(s) == 1*5 + 2*7 + 3*9);
        assert(isequal(extractdata(g), [1 2 3; 1 2 3]));
        function [s, g] = f(x)
            y = sum(x);
            s = sum(y .* [1 2 3], 'all');
            g = dlgradient(s, x);
        end
        "#,
    )
    .expect("traced sum along a dimension");
}

#[test]
fn same_padding_is_resolved_from_the_input_size_with_the_extra_cell_after() {
    // R2026a convolution2dLayer and maxPooling2dLayer: Padding="same" keeps
    // PaddingMode 'same' on the layer; at prediction the output has
    // ceil(inputSize/Stride) elements and an odd total padding puts the
    // extra row at the bottom and the extra column at the right.
    execute_source(
        r#"
        x = reshape(1:20, 5, 4);
        W3 = reshape([1 -2 3 0.5 1 -1 2 0 1], 3, 3);
        conv = convolution2dLayer(3, 1, Padding="same", Name="conv", Weights=W3, Bias=0.25);
        assert(strcmp(conv.PaddingMode, 'same') && isequal(conv.PaddingSize, [0 0 0 0]));
        net = dlnetwork([imageInputLayer([5 4 1], Normalization="none", Name="in"); conv]);
        y = extractdata(predict(net, dlarray(x, 'SSC')));
        assert(isequal(size(y), [5 4]));
        want = conv2(x, rot90(W3, 2), 'same') + 0.25;
        assert(max(abs(y(:) - want(:))) < 1e-12);

        % Even filter: total padding 1, all of it after.
        W2 = [1 2; -1 3];
        net = dlnetwork([imageInputLayer([5 4 1], Normalization="none", Name="in")
            convolution2dLayer([2 2], 1, Padding="same", Name="c2", Weights=W2, Bias=0)]);
        y = extractdata(predict(net, dlarray(x, 'SSC')));
        xp = zeros(6, 5); xp(1:5, 1:4) = x;
        want = zeros(5, 4);
        for i = 1:5
            for j = 1:4
                want(i, j) = sum(W2 .* xp(i:i+1, j:j+1), 'all');
            end
        end
        assert(isequal(size(y), [5 4]) && max(abs(y(:) - want(:))) < 1e-12);

        % Stride 2: output ceil([5 4]/2) = [3 2]; height padding [1 1], width [0 1].
        net = dlnetwork([imageInputLayer([5 4 1], Normalization="none", Name="in")
            convolution2dLayer(3, 1, Stride=2, Padding="same", Name="c3", Weights=W3, Bias=0)]);
        y = extractdata(predict(net, dlarray(x, 'SSC')));
        xp = zeros(7, 5); xp(2:6, 1:4) = x;
        want = zeros(3, 2);
        for i = 1:3
            for j = 1:2
                want(i, j) = sum(W3 .* xp(2*i-1:2*i+1, 2*j-1:2*j+1), 'all');
            end
        end
        assert(isequal(size(y), [3 2]) && max(abs(y(:) - want(:))) < 1e-12);

        % Max pooling 2x2, stride 2: output [3 2]; the last row pools one row.
        pool = maxPooling2dLayer(2, Stride=2, Padding="same", Name="pool");
        assert(strcmp(pool.PaddingMode, 'same'));
        net = dlnetwork([imageInputLayer([5 4 1], Normalization="none", Name="in"); pool]);
        y = extractdata(predict(net, dlarray(-x, 'SSC')));
        xp = -inf(6, 4); xp(1:5, 1:4) = -x;
        want = zeros(3, 2);
        for i = 1:3
            for j = 1:2
                want(i, j) = max(xp(2*i-1:2*i, 2*j-1:2*j), [], 'all');
            end
        end
        assert(isequal(y, want));
        "#,
    )
    .expect("'same' padding in the host executor");
}
