//! R2026a doc examples of the closed deep-learning APIs, as self-checking
//! scripts. The native VM suite (`deep_learning_builtins.rs`) and the browser
//! suite (`runmat-wasm/tests/deep_learning_browser.rs`) run the same text.
//! Each script captures the command-window display with `evalc` and asserts
//! the documented output; random values are checked by property instead.

/// The helper every script appends: `expectDisplay(code, lines)` evaluates
/// `code` and requires the captured text to contain the joined lines.
pub const DISPLAY_CHECK: &str = "function expectDisplay(code, lines)\n\
    text = evalc(code);\n\
    want = strjoin(lines, newline);\n\
    assert(contains(text, want), sprintf('display mismatch for %s:\\n%s', code, text));\n\
end\n";

/// (doc page, script)
pub const DOC_EXAMPLES: &[(&str, &str)] = &[
    (
        // The imread/imresize steps of importONNXNetwork and importONNXLayers
        // examples 2-3 (R2026a): a 384x512 RGB uint8 image resized to the
        // 227x227 squeezenet input, displayed with imshow.
        "imresize",
        "I = uint8(mod(reshape(0:384*512*3-1, 384, 512, 3), 251));\n\
         imwrite(I, 'peppers_fixture.png');\n\
         I = imread('peppers_fixture.png');\n\
         assert(isa(I,'uint8') && isequal(size(I), [384 512 3]));\n\
         J = imresize(I,[227 227]);\n\
         assert(isa(J,'uint8') && isequal(size(J), [227 227 3]));\n\
         imshow(J);\n\
         A = magic(8);\n\
         assert(isequal(imresize(A,0.5,'nearest'), A(2:2:end,2:2:end)));\n\
         assert(max(abs(imresize(A,1) - A), [], 'all') < 1e-12);\n\
         C = imresize(ones(6,4)*7, [3 NaN], Method='bilinear');\n\
         assert(isequal(size(C), [3 2]) && max(abs(C(:) - 7)) < 1e-12);\n\
         B = imresize(A, 0.5);\n\
         assert(isequal(size(B), [4 4]) && all(isfinite(B(:))));\n\
         assert(max(abs(imresize(ones(9,5)*3, [4 11]) - 3), [], 'all') < 1e-12);\n",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.inputlayer.html
        "inputLayer",
        "expectDisplay('inputSize = [64 3 NaN]; inputFormat = \"SCB\"; layer = inputLayer(inputSize,inputFormat)', { ...\n\
             '  InputLayer with properties:', '', ...\n\
             '           Name: ''''', ...\n\
             '      InputSize: [64 3 NaN]', ...\n\
             '    InputFormat: ''SCB'''});\n\
         layers = [\n\
             inputLayer([64 3 NaN],\"SCB\")\n\
             convolution1dLayer(5,32)\n\
             batchNormalizationLayer\n\
             reluLayer\n\
             fullyConnectedLayer(10)\n\
             softmaxLayer];\n\
         assert(isequal(size(layers), [6 1]));\n\
         assert(isa(layers(3), 'nnet.cnn.layer.BatchNormalizationLayer'));\n\
         expectDisplay('inputSize = [64 3 NaN NaN]; inputFormat = \"SCBT\"; layer = inputLayer(inputSize,inputFormat)', { ...\n\
             '  InputLayer with properties:', '', ...\n\
             '           Name: ''''', ...\n\
             '      InputSize: [64 3 NaN NaN]', ...\n\
             '    InputFormat: ''SCBT'''});\n\
         layers = [\n\
             inputLayer([64 3 NaN NaN],\"SCBT\")\n\
             convolution1dLayer(5,32)\n\
             batchNormalizationLayer\n\
             reluLayer\n\
             globalAveragePooling1dLayer\n\
             flattenLayer\n\
             lstmLayer(100,OutputMode=\"last\")\n\
             fullyConnectedLayer(10)\n\
             softmaxLayer];\n\
         assert(isequal(size(layers), [9 1]));\n\
         assert(isa(layers(6), 'nnet.cnn.layer.FlattenLayer'));\n\
         assert(strcmp(layers(7).OutputMode, 'last'));\n",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.dropoutlayer.html
        "dropoutLayer",
        "expectDisplay('layer = dropoutLayer(''Name'',''drop1'')', { ...\n\
             '  DropoutLayer with properties:', '', ...\n\
             '           Name: ''drop1''', '', ...\n\
             '   Hyperparameters', ...\n\
             '    Probability: 0.5000'});\n\
         expectDisplay(['layers = [ ...' newline ...\n\
             '    imageInputLayer([28 28 1])' newline ...\n\
             '    convolution2dLayer(5,20)' newline ...\n\
             '    reluLayer' newline ...\n\
             '    dropoutLayer' newline ...\n\
             '    fullyConnectedLayer(10)' newline ...\n\
             '    softmaxLayer]'], { ...\n\
             '  6×1 Layer array with layers:', '', ...\n\
             '     1   ''''   Image Input       28×28×1 images with ''zerocenter'' normalization', ...\n\
             '     2   ''''   2-D Convolution   20 5×5 convolutions with stride [1  1] and padding [0  0  0  0]', ...\n\
             '     3   ''''   ReLU              ReLU', ...\n\
             '     4   ''''   Dropout           50% dropout', ...\n\
             '     5   ''''   Fully Connected   Fully connected layer with output size 10', ...\n\
             '     6   ''''   Softmax           Softmax'});\n\
         layer = dropoutLayer;\n\
         assert(strcmp(layer.Description, '50% dropout'));\n\
         assert(strcmp(dropoutLayer(0.25).Description, '25% dropout'));\n\
         assert(strcmp(dropoutLayer('Description', 'mine').Description, 'mine'));\n",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.grulayer.html
        "gruLayer",
        "expectDisplay('layer = gruLayer(100,Name=\"gru1\")', { ...\n\
             '  GRULayer with properties:', '', ...\n\
             '                       Name: ''gru1'''});\n\
         text = evalc('layer = gruLayer(100,Name=\"gru1\")');\n\
         assert(contains(text, '             NumHiddenUnits: 100'));\n\
         assert(contains(text, '              ResetGateMode: ''after-multiplication'''));\n\
         assert(contains(text, '   Learnable Parameters') && contains(text, '   State Parameters'));\n\
         expectDisplay(['inputSize = 12; numHiddenUnits = 100; numClasses = 9;' newline ...\n\
             'layers = [ ...' newline ...\n\
             '    sequenceInputLayer(inputSize)' newline ...\n\
             '    gruLayer(numHiddenUnits)' newline ...\n\
             '    fullyConnectedLayer(numClasses)' newline ...\n\
             '    softmaxLayer]'], { ...\n\
             '  4×1 Layer array with layers:', '', ...\n\
             '     1   ''''   Sequence Input    Sequence input with 12 channels', ...\n\
             '     2   ''''   GRU               GRU with 100 hidden units', ...\n\
             '     3   ''''   Fully Connected   Fully connected layer with output size 9', ...\n\
             '     4   ''''   Softmax           Softmax'});\n",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.softmax.html
        "softmax",
        "numCategories = 10;\n\
         observations = 2;\n\
         X = rand(numCategories,observations);\n\
         X = dlarray(X,'CB');\n\
         Y = softmax(X);\n\
         totalProb = sum(Y,1);\n\
         assert(isa(totalProb, 'dlarray'));\n\
         assert(isequal(size(totalProb), [1 2]));\n\
         assert(max(abs(totalProb.Data - 1)) < 1e-12);\n\
         text = evalc('Y = softmax(X)');\n\
         assert(contains(text, sprintf('  10(C) x 2(B) dlarray\\n\\n')));\n\
         text = evalc('totalProb = sum(Y,1)');\n\
         assert(contains(text, sprintf('  1(C) x 2(B) dlarray\\n\\n')), text);\n\
         assert(isequal(size(sum(Y,2)), [10 1]));\n\
         text = evalc('rowTotals = sum(Y,2)');\n\
         assert(contains(text, '  10(C) x 1(B) dlarray'), text);\n\
         assert(isequal(size(sum(Y)), [1 2]));\n\
         Y2 = softmax(dlarray(rand(4,3)),'DataFormat','CB');\n\
         assert(isequal(size(Y2), [4 3]));\n\
         text = evalc('Y2');\n\
         assert(contains(text, '  4×3 dlarray'), text);\n\
         S2 = sum(Y2,1); s = S2.Data;\n\
         assert(max(abs(s - 1)) < 1e-12);\n",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importcaffelayers.html
        // (model files from deep_learning_fixtures.rs)
        "importCaffeLayers",
        "protofile = 'digitsnet.prototxt';\n\
         expectDisplay('protofile = ''digitsnet.prototxt''; layers = importCaffeLayers(protofile)', { ...\n\
             '  1×7 Layer array with layers:', '', ...\n\
             '     1   ''testdata''   Image Input             28×28×1 images with ''none'' normalization', ...\n\
             '     2   ''conv1''      2-D Convolution         20 5×5 convolutions with stride [1  1] and padding [0  0  0  0]', ...\n\
             '     3   ''relu1''      ReLU                    ReLU', ...\n\
             '     4   ''pool1''      2-D Max Pooling         2×2 max pooling with stride [2  2] and padding [0  0  0  0]', ...\n\
             '     5   ''ip1''        Fully Connected         Fully connected layer with output size 10', ...\n\
             '     6   ''loss''       Softmax                 Softmax', ...\n\
             '     7   ''output''     Classification Output   crossentropyex with ''class1'', ''class2'', and 8 other classes'});\n\
         layers = importCaffeLayers(protofile, 'InputSize', [28 28 1]);\n\
         assert(isequal(size(layers), [1 7]));\n",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importcaffenetwork.html
        "importCaffeNetwork",
        "protofile = 'digitsnet.prototxt';\n\
         datafile = 'digits_iter_10000.caffemodel';\n\
         expectDisplay('protofile = ''digitsnet.prototxt''; datafile = ''digits_iter_10000.caffemodel''; net = importCaffeNetwork(protofile,datafile)', { ...\n\
             '  SeriesNetwork with properties:', '', ...\n\
             '         Layers: [7×1 nnet.cnn.layer.Layer]', ...\n\
             '     InputNames: {''testdata''}', ...\n\
             '    OutputNames: {''ClassificationOutput''}'});\n\
         net = importCaffeNetwork(protofile,datafile);\n\
         assert(iscellstr(net.InputNames) && iscellstr(net.OutputNames));\n\
         assert(isequal(size(net.Layers), [7 1]));\n\
         I = rand(28,28,'single');\n\
         label = classify(net,I);\n\
         assert(iscategorical(label) && isscalar(label));\n\
         net2 = importCaffeNetwork(protofile,datafile,'Classes',string(0:9),'InputSize',[28 28 1]);\n\
         C = net2.Layers(end).Classes;\n\
         assert(iscategorical(C), class(C));\n\
         assert(numel(C) == 10, num2str(numel(C)));\n\
         L = net2.Layers;\n\
         text = evalc('L');\n\
         assert(contains(text, 'crossentropyex with ''0'', ''1'', and 8 other classes'), text);\n",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importonnxnetwork.html
        // Example 1 (simplenet.onnx from deep_learning_fixtures.rs) and
        // example 4 (digitsMIMO.onnx, "Import ONNX Network with Multiple
        // Outputs"). Examples 2-3 need squeezenet and peppers.png.
        "importONNXNetwork",
        "expectDisplay('modelfile = \"simplenet.onnx\"; net = importONNXNetwork(modelfile)', { ...\n\
             '  DAGNetwork with properties:', '', ...\n\
             '         Layers: [9×1 nnet.cnn.layer.Layer]', ...\n\
             '    Connections: [8×2 table]', ...\n\
             '     InputNames: {''imageinput''}', ...\n\
             '    OutputNames: {''ClassificationLayer_softmax1002''}'});\n\
         net = importONNXNetwork(\"simplenet.onnx\");\n\
         assert(isa(net.Layers(3), 'nnet.cnn.layer.BatchNormalizationLayer'));\n\
         assert(isequal(size(net.Layers(3).TrainedMean), [1 1 8]));\n\
         label = classify(net, rand(28,28,1,'single'));\n\
         assert(iscategorical(label) && isscalar(label));\n\
         dlnet = importONNXNetwork(\"simplenet.onnx\", TargetNetwork=\"dlnetwork\");\n\
         text = evalc('dlnet');\n\
         assert(contains(text, '  dlnetwork with properties:'), text);\n\
         assert(contains(text, '     Learnables: [6×3 table]'), text);\n\
         assert(contains(text, '     InputNames: {''imageinput''}'), text);\n\
         assert(contains(text, '    Initialized: 1'), text);\n\
         prob = predict(dlnet, dlarray(rand(28,28,1,2,'single'),'SSCB'));\n\
         assert(strcmp(dims(prob), 'CB') && isequal(size(prob), [10 2]));\n\
         assert(max(abs(sum(extractdata(prob),1) - 1)) < 1e-5);\n\
         expectDisplay('modelfile = \"digitsMIMO.onnx\"; net = importONNXNetwork(modelfile)', { ...\n\
             '  DAGNetwork with properties:', '', ...\n\
             '         Layers: [19×1 nnet.cnn.layer.Layer]', ...\n\
             '    Connections: [19×2 table]', ...\n\
             '     InputNames: {''input''}', ...\n\
             '    OutputNames: {''ClassificationLayer_sm_1''  ''RegressionLayer_fc_1_Flatten''}'});\n\
         net = importONNXNetwork(\"digitsMIMO.onnx\");\n\
         assert(isa(net.Layers(18), 'nnet.cnn.layer.ClassificationOutputLayer'));\n\
         assert(isa(net.Layers(19), 'nnet.cnn.layer.RegressionOutputLayer'));\n\
         figure;\n\
         plot(net)\n\
         title('digitsMIMO Network Architecture')\n\
         X = rand(28,28,1,3,'single');\n\
         [scores, angles] = predict(net, X);\n\
         assert(isequal(size(scores), [3 10]) && isequal(size(angles), [3 1]));\n\
         assert(max(abs(sum(scores,2) - 1)) < 1e-5);\n\
         [labels, angles2] = predict(net, X, ReturnCategorical=true);\n\
         assert(iscategorical(labels) && isequal(size(labels), [3 1]));\n\
         assert(isequal(angles2, angles));\n\
         [~, best] = max(scores, [], 2);\n\
         assert(isequal(double(labels), best));\n\
         only = predict(net, X);\n\
         assert(isequal(only, scores));\n\
         dlnet = importONNXNetwork(\"digitsMIMO.onnx\", TargetNetwork=\"dlnetwork\");\n\
         assert(isequal(dlnet.OutputNames, {'fc_1', 'sm'}));\n\
         [Y1, Y2] = predict(dlnet, dlarray(X,'SSCB'));\n\
         assert(isequal(size(Y1), [1 3]) && isequal(size(Y2), [10 3]));\n\
         assert(max(max(abs(extractdata(Y2) - scores.'))) < 1e-5, 'dlnetwork and DAGNetwork scores differ');\n\
         assert(max(abs(extractdata(Y1) - angles.')) < 1e-4, 'dlnetwork and DAGNetwork angles differ');\n",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/assemblenetwork.html
        // "Assemble Network from Layers", then the LayerGraph form and the
        // empty-parameter and unset-Classes failures. The page names the
        // unnamed layers by type ('sequenceinput', 'classoutput'); RunMat
        // still names them layer_1..layer_N (open, all network builders).
        "assembleNetwork",
        "numChannels = 3;\n\
         numHiddenUnits = 100;\n\
         numClasses = 10;\n\
         layers = [\n\
             sequenceInputLayer(numChannels)\n\
             lstmLayer(numHiddenUnits,OutputMode=\"last\")\n\
             fullyConnectedLayer(numClasses)\n\
             softmaxLayer\n\
             classificationLayer];\n\
         layers(2).InputWeights = rand(4*numHiddenUnits,numChannels);\n\
         layers(2).RecurrentWeights = rand(4*numHiddenUnits,numHiddenUnits);\n\
         layers(2).Bias = rand(4*numHiddenUnits,1);\n\
         layers(3).Weights = rand(numClasses,numHiddenUnits);\n\
         layers(3).Bias = rand(numClasses,1);\n\
         classNames = string(1:10);\n\
         layers(5).Classes = classNames;\n\
         text = evalc('net = assembleNetwork(layers)');\n\
         want = strjoin({'  SeriesNetwork with properties:', '', ...\n\
             '         Layers: [5×1 nnet.cnn.layer.Layer]'}, newline);\n\
         assert(contains(text, want), text);\n\
         assert(numel(net.InputNames) == 1 && numel(net.OutputNames) == 1);\n\
         assert(isa(net, 'SeriesNetwork'));\n\
         X = reshape(mod(0:20, 7) / 7 - 0.4, 3, 7);\n\
         W = layers(2).InputWeights; R = layers(2).RecurrentWeights; b = layers(2).Bias;\n\
         h = zeros(numHiddenUnits, 1); c = zeros(numHiddenUnits, 1); n = numHiddenUnits;\n\
         for t = 1:size(X, 2)\n\
             z = W*X(:, t) + R*h + b;\n\
             ig = 1 ./ (1 + exp(-z(1:n))); fg = 1 ./ (1 + exp(-z(n+1:2*n)));\n\
             gg = tanh(z(2*n+1:3*n)); og = 1 ./ (1 + exp(-z(3*n+1:4*n)));\n\
             c = fg .* c + ig .* gg; h = og .* tanh(c);\n\
         end\n\
         y = layers(3).Weights*h + layers(3).Bias; y = exp(y - max(y)); y = y / sum(y);\n\
         Y = predict(net, X);\n\
         assert(isequal(size(Y), [1 numClasses]) && max(abs(double(Y(:)) - y)) < 1e-4, mat2str(double(Y)));\n\
         Y2 = predict(net, {X; X(:, 1:4)});\n\
         assert(isequal(size(Y2), [2 numClasses]) && max(abs(Y2(1, :) - Y)) < 1e-5);\n\
         dense = [featureInputLayer(3); fullyConnectedLayer(2); softmaxLayer; classificationLayer(Classes=[\"a\" \"b\"])];\n\
         dense(2).Weights = [1 0 0; 0 1 0];\n\
         dense(2).Bias = [0; 0];\n\
         dnet = assembleNetwork(dense);\n\
         scores = predict(dnet, [2 0 5; 0 3 1]);\n\
         assert(isequal(size(scores), [2 2]) && max(abs(sum(scores, 2) - 1)) < 1e-5 && scores(1,1) > scores(1,2) && scores(2,2) > scores(2,1));\n\
         assert(isequal(string(classify(dnet, [2 0 5; 0 3 1])), [\"a\"; \"b\"]));\n\
         dag = assembleNetwork(layerGraph(layers));\n\
         assert(isa(dag, 'DAGNetwork') && numel(dag.OutputNames) == 1);\n\
         bare = layers;\n\
         bare(3) = fullyConnectedLayer(numClasses, Name='fc');\n\
         try\n\
             assembleNetwork(bare);\n\
             error('test:accepted', 'empty weights were accepted');\n\
         catch err\n\
             assert(contains(err.message, 'fc') && contains(err.message, 'Weights'), err.message);\n\
         end\n\
         auto = layers;\n\
         auto(5) = classificationLayer;\n\
         try\n\
             assembleNetwork(auto);\n\
             error('test:accepted', 'auto Classes were accepted');\n\
         catch err\n\
             assert(contains(err.message, 'Classes'), err.message);\n\
         end\n",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importonnxlayers.html
        // Example 1 (simplenet.onnx). Examples 2-3 need squeezenet; example 4
        // (lstmNet.onnx) is in SESSION_DOC_EXAMPLES.
        "importONNXLayers",
        "expectDisplay('modelfile = \"simplenet.onnx\"; lgraph = importONNXLayers(modelfile)', { ...\n\
             '  LayerGraph with properties:', '', ...\n\
             '         Layers: [9×1 nnet.cnn.layer.Layer]', ...\n\
             '    Connections: [8×2 table]', ...\n\
             '     InputNames: {''imageinput''}', ...\n\
             '    OutputNames: {''ClassificationLayer_softmax1002''}'});\n",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importkeraslayers.html
        "importKerasLayers",
        "expectDisplay('modelfile = ''digitsDAGnet.h5''; layers = importKerasLayers(modelfile)', { ...\n\
             '  LayerGraph with properties:', '', ...\n\
             '         Layers: [13×1 nnet.cnn.layer.Layer]', ...\n\
             '    Connections: [13×2 table]', ...\n\
             '     InputNames: {''input_1''}', ...\n\
             '    OutputNames: {''ClassificationLayer_activation_1''}'});\n\
         layers = importKerasLayers('digitsDAGnet.h5','ImportWeights',true);\n\
         weights = layers.Layers(2).Weights;\n\
         assert(isequal(size(weights), [7 7 1 20]));\n\
         assert(isa(layers.Layers(2), 'nnet.cnn.layer.Convolution2DLayer'));\n\
         assert(isa(layers.Layers(6), 'nnet.cnn.layer.MaxPooling2DLayer'));\n\
         assert(isa(layers.Layers(10), 'nnet.cnn.layer.DepthConcatenationLayer'));\n\
         expectDisplay('layers = importKerasLayers(''digitsDAGnet.json'', ''ImportWeights'',true, ''WeightFile'',''digitsDAGnet.weights.h5'', ''OutputLayerType'',''classification'')', { ...\n\
             '  LayerGraph with properties:', '', ...\n\
             '         Layers: [13×1 nnet.cnn.layer.Layer]', ...\n\
             '    Connections: [13×2 table]', ...\n\
             '     InputNames: {''input_1''}', ...\n\
             '    OutputNames: {''ClassificationLayer_activation_1''}'});\n\
         layers = importKerasLayers('digitsDAGnet.h5');\n\
         conv = layers.Layers(2);\n\
         figure; plot(layers);\n\
         assert(numel(findobj(gca,'Type','text')) == 13);\n\
         assert(numel(findobj(gca,'Type','line')) == 2);\n\
         assert(strcmp(conv.PaddingMode, 'same') && isequal(conv.PaddingSize, [0 0 0 0]));\n\
         assert(strcmp(layers.Layers(6).PaddingMode, 'same'));\n\
         text = evalc('layers = importKerasLayers(''digitsDAGnetwithPReLU.h5'',''ImportWeights'',true);');\n\
         assert(contains(text, 'Layer ''p_re_lu_1'' is a PReLU layer with a vector-valued parameter.'));\n\
         assert(contains(text, 'Layer ''p_re_lu_2'' is a PReLU layer with a vector-valued parameter.'));\n\
         assert(numel(layers.Layers) == 13 && strcmp(layers.Layers(4).Name, 'p_re_lu_1'));\n\
         tempLayer = layers.Layers(4);\n\
         assert(isa(tempLayer, 'nnet.keras.layer.PreluLayer'));\n\
         assert(isa(tempLayer.RawAlpha, 'single') && isequal(size(tempLayer.RawAlpha), [20 1]));\n\
         assert(isscalar(tempLayer.Alpha) && abs(tempLayer.Alpha - mean(tempLayer.RawAlpha)) < 1e-7);\n\
         displayed = evalc('tempLayer');\n\
         assert(contains(displayed, strjoin({'  PreluLayer with properties:', '', ...\n\
             '        Name: ''p_re_lu_1'''}, newline)), displayed);\n\
         assert(contains(displayed, 'RawAlpha: [20×1 single]'), displayed);\n\
         tempLayer.Alpha = reshape(tempLayer.RawAlpha,[1,1,numel(tempLayer.RawAlpha)]);\n\
         assert(isequal(size(tempLayer.Alpha), [1 1 20]));\n\
         layers = replaceLayer(layers,'p_re_lu_1', tempLayer);\n\
         assert(isequal(size(layers.Layers(4).Alpha), [1 1 20]));\n\
         assert(isequal(layers.Layers(4).Alpha(:), layers.Layers(4).RawAlpha));\n\
         assert(height(layers.Connections) == 13);\n\
         displayed = evalc('layers.Layers(4)');\n\
         assert(contains(displayed, strjoin({'  PreluLayer with properties:', '', ...\n\
             '        Name: ''p_re_lu_1'''}, newline)), displayed);\n\
         assert(~isempty(regexp(displayed, '   Learnable Parameters\\n       Alpha: \\[1.1.20 single\\]', 'once')), displayed);\n\
         % Example 3 (Import Keras Network Layers and Train Network). The\n\
         % DigitDataset ships only with MATLAB (toolboxdir('nnet')), so this\n\
         % fixture writes a folder of the same shape: label folders '0'..'9'\n\
         % of 28-by-28 grayscale PNG images, 12 per label, each label a bar\n\
         % at its own rows. numTrainFiles is 8 of the 12 (750 of 1000 in the\n\
         % doc); every other line is the doc example's.\n\
         digitDatasetPath = fullfile(pwd,'DigitDataset');\n\
         for d = 0:9\n\
             mkdir(fullfile(digitDatasetPath,num2str(d)));\n\
             for k = 1:12\n\
                 img = zeros(28,28,'uint8');\n\
                 img(3+2*d:8+2*d, 4+mod(k,5):20+mod(k,5)) = 255;\n\
                 imwrite(img, fullfile(digitDatasetPath,num2str(d),sprintf('image%d.png',100*d+k)));\n\
             end\n\
         end\n\
         modelfile = 'digitsDAGnet.h5';\n\
         layers = importKerasLayers(modelfile);\n\
         imds = imageDatastore(digitDatasetPath, ...\n\
             'IncludeSubfolders',true, ...\n\
             'LabelSource','foldernames');\n\
         numTrainFiles = 8;\n\
         [imdsTrain,imdsValidation] = splitEachLabel(imds,numTrainFiles,'randomize');\n\
         options = trainingOptions('sgdm', ...\n\
             'MaxEpochs',10, ...\n\
             'InitialLearnRate',0.001, ...\n\
             'ValidationData',imdsValidation, ...\n\
             'ValidationFrequency',30, ...\n\
             'Verbose',false, ...\n\
             'Plots','training-progress');\n\
         net = trainNetwork(imdsTrain,layers,options);\n\
         YPred = classify(net,imdsValidation);\n\
         YValidation = imdsValidation.Labels;\n\
         accuracy = sum(YPred == YValidation)/numel(YValidation);\n\
         assert(isa(net, 'DAGNetwork') && numel(net.Layers) == 13);\n\
         assert(numel(imdsTrain.Files) == 80 && numel(imdsValidation.Files) == 40);\n\
         assert(iscategorical(YPred) && isequal(size(YPred), [40 1]));\n\
         assert(iscategorical(YValidation) && isequal(size(YValidation), [40 1]));\n\
         assert(isscalar(accuracy) && accuracy >= 0 && accuracy <= 1);\n\
         assert(isequal(size(net.Layers(2).Weights), [7 7 1 20]));\n\
",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importkerasnetwork.html
        "importKerasNetwork",
        "expectDisplay('modelfile = ''digitsDAGnet.h5''; net = importKerasNetwork(modelfile)', { ...\n\
             '  DAGNetwork with properties:', '', ...\n\
             '         Layers: [13×1 nnet.cnn.layer.Layer]', ...\n\
             '    Connections: [13×2 table]', ...\n\
             '     InputNames: {''input_1''}', ...\n\
             '    OutputNames: {''ClassificationLayer_activation_1''}'});\n\
         expectDisplay('net = importKerasNetwork(''digitsDAGnet.json'',''WeightFile'',''digitsDAGnet.weights.h5'', ''OutputLayerType'',''classification'')', { ...\n\
             '  DAGNetwork with properties:', '', ...\n\
             '         Layers: [13×1 nnet.cnn.layer.Layer]', ...\n\
             '    Connections: [13×2 table]', ...\n\
             '     InputNames: {''input_1''}', ...\n\
             '    OutputNames: {''ClassificationLayer_activation_1''}'});\n\
         classNames = {'0','1','2','3','4','5','6','7','8','9'};\n\
         net = importKerasNetwork('digitsDAGnet.h5','Classes',classNames);\n\
         imwrite(uint8(reshape(mod(0:783,256),28,28)), 'image4009.png');\n\
         I = imread('image4009.png');\n\
         label = classify(net,I);\n\
         assert(iscategorical(label) && isscalar(label));\n\
         assert(ismember(char(label), classNames));\n\
         figure; plot(net);\n\
         assert(numel(findobj(gca,'Type','text')) == 13);\n\
         title('DAG Network Architecture');\n\
         figure; imshow(I);\n\
         title(['Classification result: ' char(label)]);\n\
         text = evalc('net = importKerasNetwork(''digitsDAGnet.h5'')');\n\
         assert(contains(text, ['Warning: Saved Keras networks do not include classes. Classes will be set to ' ...\n\
             'categorical(1:N), where N is the number of classes in the classification output layer of the network.']));\n\
         % categories() is not available yet; char(categorical) gives the names.\n\
         assert(isequal(cellstr(char(net.Layers(end).Classes))', {'1','2','3','4','5','6','7','8','9','10'}));\n\
         text = evalc('net = importKerasNetwork(''digitsDAGnet.h5'',''Classes'',classNames);');\n\
         assert(~contains(text, 'Warning'));\n\
         net = importKerasNetwork('digitsDAGnetwithPReLU.h5','Classes',classNames);\n\
         label = classify(net,I);\n\
         assert(iscategorical(label) && ismember(char(label), classNames));\n\
",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.io.datastore.imagedatastore.html
        // MATLAB's toolbox images ship only with MATLAB: the script writes
        // files with the same names and folders first.
        "imageDatastore",
        "root = fullfile(pwd,'mlroot');\n\
         mkdir(fullfile(root,'toolbox','matlab','demos')); mkdir(fullfile(root,'toolbox','matlab','imagesci'));\n\
         imwrite(uint8(magic(8)), fullfile(root,'toolbox','matlab','demos','example.tif'));\n\
         imwrite(uint8(repmat(reshape(1:24,4,6),[1 1 3])), fullfile(root,'toolbox','matlab','imagesci','corn.tif'));\n\
         imwrite(uint8(ones(6,8)), fullfile(root,'toolbox','matlab','imagesci','skip.png'));\n\
         text = evalc(['imds = imageDatastore(fullfile(root,\"toolbox\",\"matlab\"),' ...\n\
             '\"IncludeSubfolders\",true,\"FileExtensions\",\".tif\",\"LabelSource\",\"foldernames\")']);\n\
         assert(contains(text, strjoin({'imds =', '  ImageDatastore with properties:', '', '                       Files: {'}, newline)), text);\n\
         text = evalc('imds');\n\
         assert(contains(text, fullfile(root,'toolbox','matlab','demos','example.tif')), text);\n\
         assert(contains(text, strjoin({ ...\n\
             '                      Labels: [demos; imagesci]', ...\n\
             '    AlternateFileSystemRoots: {}', ...\n\
             '                    ReadSize: 1', ...\n\
             '      SupportedOutputFormats: [\"png\"    \"jpg\"    \"jpeg\"    \"tif\"    \"tiff\"]', ...\n\
             '         DefaultOutputFormat: \"png\"', ...\n\
             '                     ReadFcn: @readDatastoreImage'}, newline)), text);\n\
         assert(numel(imds.Files) == 2 && isequal(cellstr(char(imds.Labels)), {'demos';'imagesci'}));\n\
         assert(iscell(imds.Folders) && strcmp(imds.Folders{1}, fullfile(root,'toolbox','matlab')));\n\
         imwrite(uint8(repmat(80,10,12,3)), 'street1.jpg'); imwrite(uint8(repmat(90,10,12,3)), 'street2.jpg');\n\
         imwrite(uint8(repmat(reshape(1:20,4,5),[1 1 3])), 'peppers.png'); copyfile(fullfile(root,'toolbox','matlab','imagesci','corn.tif'), 'corn.tif');\n\
         imds = imageDatastore([\"street1.jpg\",\"street2.jpg\",\"peppers.png\",\"corn.tif\"]);\n\
         assert(numel(imds.Files) == 4 && endsWith(imds.Files{3}, 'peppers.png'));\n\
         assert(iscell(imds.Labels) && isempty(imds.Labels));\n\
         imshow(preview(imds));\n\
         for i = 2:3\n\
             img = readimage(imds,i);\n\
         end\n\
         assert(isequal(img, uint8(repmat(reshape(1:20,4,5),[1 1 3]))));\n\
         imgs = readall(imds);\n\
         imshow(imgs{3})\n\
         assert(iscell(imgs) && isequal(size(imgs), [4 1]) && isequal(imgs{3}, img));\n\
         [data, info] = read(imds);\n\
         assert(isequal(size(data), [10 12 3]) && endsWith(info.Filename, 'street1.jpg') && info.FileSize > 0);\n\
         imds.ReadSize = 2;\n\
         batch = read(imds);\n\
         assert(iscell(batch) && numel(batch) == 2 && hasdata(imds));\n\
         read(imds);\n\
         assert(~hasdata(imds));\n\
         reset(imds);\n\
         assert(hasdata(imds));\n\
",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.io.datastore.imagedatastore.spliteachlabel.html
        "splitEachLabel",
        "mkdir('folder1'); mkdir('folder2');\n\
         names1 = [\"cloudCombined.png\",\"example.tif\",\"landOcean.jpg\",\"ngc6543a.jpg\",\"corn.tif\",\"street1.jpg\"];\n\
         names2 = [\"street2.jpg\",\"peppers.png\"];\n\
         for k = 1:6, imwrite(uint8(k*ones(4,4)), fullfile('folder1',names1(k))); end\n\
         for k = 1:2, imwrite(uint8(100+k*ones(4,4)), fullfile('folder2',names2(k))); end\n\
         imds = imageDatastore([fullfile('folder1',names1), fullfile('folder2',names2)], ...\n\
             LabelSource=\"foldernames\", FileExtensions=[\".jpg\",\".png\",\".tif\"]);\n\
         assert(isequal(cellstr(char(imds.Labels)), [repmat({'folder1'},6,1); repmat({'folder2'},2,1)]));\n\
         [imds60,imds40] = splitEachLabel(imds,0.6);\n\
         assert(numel(imds60.Files) == 4 && numel(imds40.Files) == 4);\n\
         assert(isequal(imds60.Files, imds.Files([1 2 3 7])) && isequal(imds40.Files, imds.Files([4 5 6 8])));\n\
         [imds1,imds2] = splitEachLabel(imds,1);\n\
         assert(isequal(imds1.Files, imds.Files([1 7])) && numel(imds2.Files) == 6);\n\
         [imds60, imds10, imds30] = splitEachLabel(imds,0.6,0.1);\n\
         assert(numel(imds60.Files) == 4 && numel(imds10.Files) == 0 && numel(imds30.Files) == 4);\n\
         [imds1, imds2, imds3] = splitEachLabel(imds,1,1);\n\
         assert(isequal(imds1.Files, imds.Files([1 7])) && isequal(imds2.Files, imds.Files([2 8])) && numel(imds3.Files) == 4);\n\
         [imds1, imds2] = splitEachLabel(imds,1,'randomized');\n\
         assert(numel(imds1.Files) == 2 && numel(imds2.Files) == 6);\n\
         assert(sum(imds1.Labels == 'folder1') == 1 && sum(imds1.Labels == 'folder2') == 1);\n\
         assert(isempty(intersect(string(imds1.Files), string(imds2.Files))));\n\
         [imds60, imds40] = splitEachLabel(imds,0.6,'Include','folder1');\n\
         assert(isequal(imds60.Files, imds.Files(1:3)) && isequal(imds40.Files, imds.Files(4:6)));\n\
         [e60, e40] = splitEachLabel(imds,0.6,'Exclude','folder2');\n\
         assert(isequal(e60.Files, imds60.Files) && isequal(e40.Files, imds40.Files));\n\
         text = evalc('imds40');\n\
         assert(contains(text, '  ImageDatastore with properties:') && contains(text, 'Labels: [folder1; folder1; folder1]'), text);\n\
         counts = countEachLabel(imds);\n\
         assert(isequal(counts.Count, [6;2]) && isequal(cellstr(char(counts.Label)), {'folder1';'folder2'}));\n\
",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.mse.html
        "mse",
        r#"height = 6;
width = 6;
channels = 1;
observations = 1;
Y = rand(height,width,channels,observations);
Y = dlarray(Y,'SSCB');
targets = ones(height,width,channels,observations);
loss = mse(Y,targets);
d = extractdata(Y) - targets;
assert(isa(loss,'dlarray') && isscalar(loss) && abs(extractdata(loss) - sum(d(:).^2)/2) < 1e-12, "mse loss");
"#,
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.l1loss.html
        "l1loss",
        r#"numResponses = 10;
numObservations = 12;
Y = rand(numResponses,numObservations);
dlY = dlarray(Y,'CB');
assert(isequal(size(dlY), [10 12]) && isequal(dims(dlY), 'CB'));
targets = rand(numResponses,numObservations);
assert(isequal(size(targets), [10 12]));
loss = l1loss(dlY,targets);
d = Y - targets;
assert(isa(loss,'dlarray') && isscalar(loss) && abs(extractdata(loss) - sum(abs(d),'all')/numObservations) < 1e-10, "l1loss loss");
numResponses = 10;
numObservations = 12;
maxSequenceLength = 15;
sequenceLengths = randi(maxSequenceLength,[1 numObservations]);
Y = cell(numObservations,1);
targets = cell(numObservations,1);
for i = 1:numObservations
    Y{i} = rand(numResponses,sequenceLengths(i));
    targets{i} = rand(numResponses,sequenceLengths(i));
end
total = 0;
for i = 1:numObservations
    d = Y{i} - targets{i};
    total = total + sum(abs(d),'all');
end
[Y,mask] = padsequences(Y,2);
targets = padsequences(targets,2);
dlY = dlarray(Y,"CTB");
targets = dlarray(targets,"CTB");
mask = dlarray(mask,"CTB");
assert(isequal(size(dlY), [10 12 max(sequenceLengths)]) && isequal(size(targets), size(dlY)) && isequal(size(mask), size(dlY)), "padded sizes " + mat2str(size(dlY)) + " " + mat2str(size(mask)) + " max " + max(sequenceLengths));
loss = l1loss(dlY,targets,Mask=mask);
assert(isa(loss,'dlarray') && isscalar(loss) && abs(extractdata(loss) - total/numObservations) < 1e-9, sprintf("%g vs %g, size %s, dims %s: ", extractdata(loss), total/numObservations, mat2str(size(dlY)), dims(dlY)) + "l1loss masked loss");
"#,
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.l2loss.html
        "l2loss",
        r#"numResponses = 10;
numObservations = 12;
Y = rand(numResponses,numObservations);
dlY = dlarray(Y,'CB');
assert(isequal(size(dlY), [10 12]) && isequal(dims(dlY), 'CB'));
targets = rand(numResponses,numObservations);
assert(isequal(size(targets), [10 12]));
loss = l2loss(dlY,targets);
d = Y - targets;
assert(isa(loss,'dlarray') && isscalar(loss) && abs(extractdata(loss) - sum(d.^2,'all')/numObservations) < 1e-10, "l2loss loss");
numResponses = 10;
numObservations = 12;
maxSequenceLength = 15;
sequenceLengths = randi(maxSequenceLength,[1 numObservations]);
Y = cell(numObservations,1);
targets = cell(numObservations,1);
for i = 1:numObservations
    Y{i} = rand(numResponses,sequenceLengths(i));
    targets{i} = rand(numResponses,sequenceLengths(i));
end
total = 0;
for i = 1:numObservations
    d = Y{i} - targets{i};
    total = total + sum(d.^2,'all');
end
[Y,mask] = padsequences(Y,2);
targets = padsequences(targets,2);
dlY = dlarray(Y,"CTB");
targets = dlarray(targets,"CTB");
mask = dlarray(mask,"CTB");
assert(isequal(size(dlY), [10 12 max(sequenceLengths)]) && isequal(size(targets), size(dlY)) && isequal(size(mask), size(dlY)), "padded sizes " + mat2str(size(dlY)) + " " + mat2str(size(mask)) + " max " + max(sequenceLengths));
loss = l2loss(dlY,targets,Mask=mask);
assert(isa(loss,'dlarray') && isscalar(loss) && abs(extractdata(loss) - total/numObservations) < 1e-9, sprintf("%g vs %g, size %s, dims %s: ", extractdata(loss), total/numObservations, mat2str(size(dlY)), dims(dlY)) + "l2loss masked loss");
"#,
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.huber.html
        "huber",
        r#"numResponses = 10;
numObservations = 12;
Y = rand(numResponses,numObservations);
dlY = dlarray(Y,'CB');
assert(isequal(size(dlY), [10 12]) && isequal(dims(dlY), 'CB'));
targets = rand(numResponses,numObservations);
assert(isequal(size(targets), [10 12]));
loss = huber(dlY,targets);
d = Y - targets;
assert(isa(loss,'dlarray') && isscalar(loss) && abs(extractdata(loss) - sum((abs(d)<=1).*0.5.*d.^2 + (abs(d)>1).*(abs(d)-0.5),'all')/numObservations) < 1e-10, "huber loss");
numResponses = 10;
numObservations = 12;
maxSequenceLength = 15;
sequenceLengths = randi(maxSequenceLength,[1 numObservations]);
Y = cell(numObservations,1);
targets = cell(numObservations,1);
for i = 1:numObservations
    Y{i} = rand(numResponses,sequenceLengths(i));
    targets{i} = rand(numResponses,sequenceLengths(i));
end
total = 0;
for i = 1:numObservations
    d = Y{i} - targets{i};
    total = total + sum((abs(d)<=1).*0.5.*d.^2 + (abs(d)>1).*(abs(d)-0.5),'all');
end
[Y,mask] = padsequences(Y,2);
targets = padsequences(targets,2);
dlY = dlarray(Y,"CTB");
targets = dlarray(targets,"CTB");
mask = dlarray(mask,"CTB");
assert(isequal(size(dlY), [10 12 max(sequenceLengths)]) && isequal(size(targets), size(dlY)) && isequal(size(mask), size(dlY)), "padded sizes " + mat2str(size(dlY)) + " " + mat2str(size(mask)) + " max " + max(sequenceLengths));
loss = huber(dlY,targets,'Mask',mask);
assert(isa(loss,'dlarray') && isscalar(loss) && abs(extractdata(loss) - total/numObservations) < 1e-9, sprintf("%g vs %g, size %s, dims %s: ", extractdata(loss), total/numObservations, mat2str(size(dlY)), dims(dlY)) + "huber masked loss");
"#,
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.ctc.html
        "ctc",
        r#"numObservations = 2;
numClasses = 10;
targets = cell(numObservations,1);
targets{1} = [2 3 5 7 9 2 3 5 3 2 3];
targets{2} = [2 3 3 3 4 4 4 6 8 8 8 10 3];
[targets,targetsMask] = padsequences(targets,2,'PaddingValue',2);
Y = cell(numObservations,1);
Y{1} = rand(numClasses,11);
Y{2} = rand(numClasses,13 + 6);
[Y,YMask] = padsequences(Y,2);
Y = dlarray(Y,"CTB");
YMask = dlarray(YMask,"CTB");
Y = softmax(Y);
targets = squeeze(targets);
targetsMask = squeeze(targetsMask);
targets = dlarray(targets,"TB");
targetsMask = dlarray(targetsMask,"TB");
loss = ctc(Y,targets,YMask,targetsMask);
assert(isa(loss,'dlarray') && isscalar(loss) && isfinite(extractdata(loss)) && extractdata(loss) > 0, "ctc loss");
% Observation 1 has exactly as many frames as labels and no repeats: one alignment.
p = extractdata(Y);
t1 = [2 3 5 7 9 2 3 5 3 2 3];
logp1 = 0;
for s = 1:11
    logp1 = logp1 + log(p(t1(s),1,s));
end
assert(numel(size(p)) == 3 && size(p,2) == 2);
% The suites run every example in one workspace, so names stay clear of
% functions the later examples call (importTensorFlowNetwork calls single).
oneAlignment = ctc(dlarray(p(:,1,1:11),"CBT"),dlarray(t1',"TB"),true(10,1,11),true(1,11));
assert(abs(extractdata(oneAlignment) + logp1) < 1e-9, "single-alignment ctc");
"#,
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/minibatchqueue.html
        // Example 3, "Use minibatchqueue in Custom Training Loop", on the first
        // 512 images of the digitTrain4DArrayData fixture for 2 epochs (the
        // doc uses 5000 images and 10 epochs).
        "minibatchqueue",
        MINIBATCHQUEUE_EXAMPLE_3,
    ),
];

/// (doc page, script) for examples that load classes from files on the
/// path. importTensorFlowNetwork writes its generated custom layers to
/// +Namespace and constructs them, which needs a session's source loader:
/// the native runmat-core suite and the browser suite run these.
#[allow(dead_code)]
pub const SESSION_DOC_EXAMPLES: &[(&str, &str)] = &[
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importonnxlayers.html
        // Example 4, "Import ONNX Model as Layer Graph with Placeholder
        // Layers" (lstmNet.onnx from deep_learning_fixtures.rs). It writes
        // the generated +lstmNet/Flatten_To_SoftmaxLayer1005.m, so it runs in
        // a session.
        "importONNXLayers",
        "modelfile = \"lstmNet.onnx\";\n\
         text = evalc('lgraph = importONNXLayers(modelfile)');\n\
         want = {'Warning: Unable to import some ONNX operators, because they are not supported. They have been replaced by placeholder layers. To find these layers, call the function findPlaceholderLayers on the returned object.', ...\n\
             'Unable to create an output layer for the ONNX network output ''softmax1001'' because its data format is unknown', ...\n\
             strjoin({'  LayerGraph with properties:', '', ...\n\
                 '         Layers: [6×1 nnet.cnn.layer.Layer]', ...\n\
                 '    Connections: [5×2 table]', ...\n\
                 '     InputNames: {''sequenceinput''}', ...\n\
                 '    OutputNames: {1×0 cell}'}, newline)};\n\
         for k = 1:numel(want)\n\
             assert(contains(text, want{k}), sprintf('missing %s in:\\n%s', want{k}, text));\n\
         end\n\
         rows = {{'1','sequenceinput','Sequence Input','Sequence input with 12 dimensions'}, ...\n\
             {'2','lstm1000','LSTM','LSTM with 100 hidden units'}, ...\n\
             {'3','fc_MatMul','Fully Connected','9 fully connected layer'}, ...\n\
             {'4','fc_Add','Elementwise Affine','Applies an elementwise scaling followed by an addition to the input.'}, ...\n\
             {'5','Flatten_To_SoftmaxLayer1005','lstmNet.Flatten_To_SoftmaxLayer1005','lstmNet.Flatten_To_SoftmaxLayer1005'}, ...\n\
             {'6','OutputLayer_softmax1001','PLACEHOLDER LAYER','Placeholder for ''added_outputLayer'' ONNX operator'}};\n\
         text = evalc('lgraph.Layers');\n\
         assert(contains(text, '6×1 Layer array with layers:'), text);\n\
         lines = strsplit(text, newline);\n\
         for k = 1:numel(rows)\n\
             r = rows{k};\n\
             hit = lines(contains(lines, ['''' r{2} '''']));\n\
             assert(numel(hit) == 1 && strcmp(strtok(hit{1}), r{1}) && contains(hit{1}, r{3}) && contains(hit{1}, r{4}), sprintf('missing row %s in:\\n%s', r{2}, text));\n\
         end\n\
         text = evalc('placeholderLayers = findPlaceholderLayers(lgraph)');\n\
         want = {'  PlaceholderLayer with properties:', ...\n\
             strjoin({'        Name: ''OutputLayer_softmax1001''', '    ONNXNode: [1×1 struct]', '     Weights: []'}, newline), ...\n\
             strjoin({'   Learnable Parameters', '    No properties.', '', '   State Parameters', '    No properties.'}, newline)};\n\
         for k = 1:numel(want)\n\
             assert(contains(text, want{k}), sprintf('missing %s in:\\n%s', want{k}, text));\n\
         end\n\
         [found, indices] = findPlaceholderLayers(lgraph);\n\
         assert(isequal(indices, 6) && isa(found, 'nnet.onnx.layer.PlaceholderLayer'));\n\
         assert(strcmp(found.ONNXNode.op_type, 'added_outputLayer'));\n\
         H = 100; C = 12;\n\
         ramp = @(n, s) (mod(0:n-1, 13) - 6) * s;\n\
         W = reshape(ramp(4*H*C, 0.01), C, 4*H)';\n\
         gates = [1:H, 2*H+1:3*H, 3*H+1:4*H, H+1:2*H];\n\
         assert(max(abs(double(lgraph.Layers(2).InputWeights) - W(gates, :)), [], 'all') < 1e-6);\n\
         B = ramp(8*H, 0.01); B = B(1:4*H) + B(4*H+1:end);\n\
         assert(max(abs(double(lgraph.Layers(2).Bias) - B(gates)')) < 1e-6);\n\
         assert(strcmp(lgraph.Layers(2).OutputMode, 'last'));\n\
         try\n\
             assembleNetwork(lgraph);\n\
             error('assembleNetwork accepted a placeholder layer');\n\
         catch err\n\
             assert(contains(err.message, 'placeholder'), err.message);\n\
         end\n\
         outputLayer = classificationLayer('Name','OutputLayer_softmax1001');\n\
         lgraph = replaceLayer(lgraph,'OutputLayer_softmax1001',outputLayer);\n\
         text = evalc('lgraph.Layers');\n\
         assert(~isempty(regexp(text, '\\s6\\s+''OutputLayer_softmax1001''\\s+Classification Output\\s+crossentropyex', 'once')), text);\n\
         lgraph1 = importONNXLayers(\"lstmNet.onnx\",OutputLayerType=\"classification\");\n\
         text = evalc('findPlaceholderLayers(lgraph1)');\n\
         assert(contains(text, '  0×1 Layer array with properties:'), text);\n\
         lgraph2 = importONNXLayers(\"lstmNet.onnx\",OutputDataFormats=\"BC\");\n\
         [found, indices] = findPlaceholderLayers(lgraph2);\n\
         assert(isempty(found) && isequal(size(indices), [0 1]));\n\
         assert(isa(lgraph2.Layers(end), 'nnet.cnn.layer.ClassificationOutputLayer'));\n",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importtensorflownetwork.html
        // Examples 1 and 2. digitsDAGnet.zip is a SavedModel folder of the
        // same structure (fixture). The DigitDataset ships only with MATLAB
        // (toolboxdir('nnet')): the script writes image4009.png into a
        // local DigitDataset/5 folder first.
        "importTensorFlowNetwork",
        "mkdir(fullfile(pwd,'DigitDataset','5'));\n\
         imwrite(uint8(reshape(mod(0:783,256),28,28)), fullfile(pwd,'DigitDataset','5','image4009.png'));\n\
         digitDatasetPath = fullfile(pwd,'DigitDataset');\n\
         if ~exist('digitsDAGnet','dir')\n\
             unzip('digitsDAGnet.zip')\n\
         end\n\
         modelFolder = './digitsDAGnet';\n\
         assert(exist(fullfile(modelFolder,'variables'),'dir') == 7);\n\
         listing = dir(modelFolder);\n\
         assert(exist(fullfile(modelFolder,'saved_model.pb'),'file') == 2, strjoin({listing.name}, ', '));\n\
         classNames = {'0','1','2','3','4','5','6','7','8','9'};\n\
         text = evalc('net = importTensorFlowNetwork(modelFolder,''OutputLayerType'',''classification'',''Classes'',classNames)');\n\
         want = {'Warning: ''importTensorFlowNetwork'' is not recommended and will be removed in a future release. To import TensorFlow models, use importNetworkFromTensorFlow function.', ...\n\
             strjoin({'Importing the saved model...', 'Translating the model, this may take a few minutes...', ...\n\
                 'Finished translation. Assembling network...', 'Import finished.'}, newline), ...\n\
             '  DAGNetwork with properties:', ...\n\
             '         Layers: [13×1 nnet.cnn.layer.Layer]', ...\n\
             '    Connections: [13×2 table]', ...\n\
             '     InputNames: {''input_1''}', ...\n\
             '    OutputNames: {''ClassificationLayer_activation_1''}'};\n\
         for k = 1:numel(want)\n\
             assert(contains(text, want{k}), sprintf('missing %s in:\\n%s', want{k}, text));\n\
         end\n\
         assert(isa(net,'DAGNetwork'));\n\
         % The suite runs every example in one session; MATLAB runs each\n\
         % example in a fresh session, so a new figure stands in for that.\n\
         figure;\n\
         plot(net)\n\
         nodes = numel(findobj(gca,'Type','text'));\n\
         assert(nodes == 13, sprintf('plot(net) drew %d layer labels', nodes));\n\
         title('DAG Network Architecture')\n\
         I = imread(fullfile(digitDatasetPath,'5','image4009.png'));\n\
         assert(isequal(size(I), [28 28]));\n\
         assert(isequal(net.Layers(1).InputSize, [28 28 1]));\n\
         label = classify(net,I);\n\
         assert(iscategorical(label) && isscalar(label) && ismember(char(label), classNames));\n\
         imshow(I)\n\
         title(['Classification result ' char(label)])\n\
         text = evalc('net = importTensorFlowNetwork(modelFolder,''TargetNetwork'',''dlnetwork'')');\n\
         want = {'Import finished.', '  dlnetwork with properties:', ...\n\
             '         Layers: [12×1 nnet.cnn.layer.Layer]', ...\n\
             '    Connections: [12×2 table]', ...\n\
             '     Learnables: [6×3 table]', ...\n\
             '          State: [0×3 table]', ...\n\
             '     InputNames: {''input_1''}', ...\n\
             '    OutputNames: {''activation_1''}', ...\n\
             '    Initialized: 1'};\n\
         for k = 1:numel(want)\n\
             assert(contains(text, want{k}), sprintf('missing %s in:\\n%s', want{k}, text));\n\
         end\n\
         assert(isa(net,'dlnetwork'));\n\
         netInputSize = net.Layers(1).InputSize;\n\
         assert(isequal(netInputSize, [28 28 1]));\n\
         I_dlarray = dlarray(single(I),'SSCB');\n\
         prob = predict(net,I_dlarray);\n\
         [~,label] = max(prob);\n\
         assert(isequal(size(prob), [10 1]) && abs(sum(extractdata(prob)) - 1) < 1e-5);\n\
         imshow(I)\n\
         title(['Classification result ' classNames{label}])\n\
         assert(strcmp(classNames{label}, char(classify(importTensorFlowNetwork(modelFolder, ...\n\
             'OutputLayerType','classification','Classes',classNames,'Verbose',false), I))));\n\
",
    ),
];

/// importTensorFlowNetwork example 3, run apart from examples 1-2 because it
/// writes three generated layers (the session suite counts them).
#[allow(dead_code)]
pub const SESSION_DOC_EXAMPLES_NOISE: &[(&str, &str)] = &[
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importtensorflownetwork.html
        // Example 3, "Import TensorFlow Network with Autogenerated Custom
        // Layers". digitsDAGnetwithnoise.zip is a SavedModel folder with
        // keras_metadata.pb (fixture). The importer writes the generated
        // layers to +digitsDAGnetwithnoise; findCustomLayers is the doc's
        // helper. The class numbers differ from the doc's (3826, 3766, 3791).
        "importTensorFlowNetwork",
        "if ~exist(fullfile(pwd,'DigitDataset','5','image4009.png'),'file')\n\
             mkdir(fullfile(pwd,'DigitDataset','5'));\n\
             imwrite(uint8(reshape(mod(0:783,256),28,28)), fullfile(pwd,'DigitDataset','5','image4009.png'));\n\
         end\n\
         digitDatasetPath = fullfile(pwd,'DigitDataset');\n\
         if ~exist('digitsDAGnetwithnoise','dir')\n\
             unzip('digitsDAGnetwithnoise.zip')\n\
         end\n\
         modelFolder = './digitsDAGnetwithnoise';\n\
         classNames = {'0','1','2','3','4','5','6','7','8','9'};\n\
         text = evalc('net = importTensorFlowNetwork(modelFolder,''OutputLayerType'',''classification'',''Classes'',classNames);');\n\
         want = {'Warning: ''importTensorFlowNetwork'' is not recommended and will be removed in a future release. To import TensorFlow models, use importNetworkFromTensorFlow function.', ...\n\
             strjoin({'Importing the saved model...', 'Translating the model, this may take a few minutes...', ...\n\
                 'Finished translation. Assembling network...', 'Import finished.'}, newline)};\n\
         for k = 1:numel(want)\n\
             assert(contains(text, want{k}), sprintf('missing %s in:\\n%s', want{k}, text));\n\
         end\n\
         assert(isa(net,'DAGNetwork') && exist('+digitsDAGnetwithnoise','dir') == 7);\n\
         ind = findCustomLayers(net.Layers,'+digitsDAGnetwithnoise');\n\
         assert(isequal(size(ind), [1 3]) && all(ind > 0));\n\
         text = evalc('net.Layers(ind)');\n\
         assert(contains(text, '3×1 Layer array with layers:'), text);\n\
         rows = {'1   ''concatenate_1''\\s+Concatenate\\s+digitsDAGnetwithnoise\\.kConcatenate1Layer\\d{4}', ...\n\
             '2   ''gaussian_noise_1''\\s+GaussianNoise\\s+digitsDAGnetwithnoise\\.kGaussianNoise1Layer\\d{4}', ...\n\
             '3   ''gaussian_noise_2''\\s+GaussianNoise\\s+digitsDAGnetwithnoise\\.kGaussianNoise2Layer\\d{4}'};\n\
         for k = 1:numel(rows)\n\
             assert(~isempty(regexp(text, rows{k}, 'once')), sprintf('missing row %s in:\\n%s', rows{k}, text));\n\
         end\n\
         figure;\n\
         plot(net)\n\
         title('DAG Network Architecture')\n\
         I = imread(fullfile(digitDatasetPath,'5','image4009.png'));\n\
         label = classify(net,I);\n\
         assert(iscategorical(label) && isscalar(label) && ismember(char(label), classNames));\n\
         imshow(I)\n\
         title(['Classification result ' char(label)])\n\
         % GaussianNoise passes its input through at inference, so the\n\
         % network scores the image as digitsDAGnet does.\n\
         if ~exist('digitsDAGnet','dir')\n\
             unzip('digitsDAGnet.zip')\n\
         end\n\
         reference = importTensorFlowNetwork('./digitsDAGnet','OutputLayerType','classification', ...\n\
             'Classes',classNames,'Verbose',false);\n\
         scores = predict(net, single(I));\n\
         assert(isequal(size(scores), [1 10]) && max(abs(scores - predict(reference, single(I)))) < 1e-5);\n\
         layer = net.Layers(ind(2));\n\
         assert(isequal(layer.stddev, 0.1) && strcmp(layer.Type, 'GaussianNoise'));\n\
         function indices = findCustomLayers(layers,Namespace)\n\
         s = what(['.' filesep Namespace]);\n\
         indices = zeros(1,length(s.m));\n\
         for i = 1:length(layers)\n\
             for j = 1:length(s.m)\n\
                 if strcmpi(class(layers(i)),[Namespace(2:end) '.' s.m{j}(1:end-2)])\n\
                     indices(j) = i;\n\
                 end\n\
             end\n\
         end\n\
         end\n\
",
    ),
];

const MINIBATCHQUEUE_EXAMPLE_3: &str =
        "[XTrain,YTrain] = digitTrain4DArrayData;\n\
         XTrain = XTrain(:,:,:,1:512); YTrain = YTrain(1:512);\n\
         dsX = arrayDatastore(XTrain,IterationDimension=4);\n\
         dsY = arrayDatastore(YTrain);\n\
         dsTrain = combine(dsX,dsY);\n\
         classes = categories(YTrain);\n\
         numClasses = numel(classes);\n\
         net = dlnetwork;\n\
         layers = [\n\
             imageInputLayer([28 28 1],Mean=mean(XTrain,4))\n\
             convolution2dLayer(5,20)\n\
             batchNormalizationLayer\n\
             reluLayer\n\
             convolution2dLayer(3,20,Padding=1)\n\
             batchNormalizationLayer\n\
             reluLayer\n\
             fullyConnectedLayer(numClasses)\n\
             softmaxLayer];\n\
         net = addLayers(net,layers);\n\
         net = initialize(net);\n\
         numEpochs = 2;\n\
         miniBatchSize = 128;\n\
         plots = \"training-progress\";\n\
         mbq = minibatchqueue(dsTrain,...\n\
             MiniBatchSize=miniBatchSize,...\n\
             PartialMiniBatch=\"discard\",...\n\
             MiniBatchFcn=@preprocessMiniBatch,...\n\
             MiniBatchFormat=[\"SSCB\",\"\"]);\n\
         averageGrad = [];\n\
         averageSqGrad = [];\n\
         numObservationsTrain = numel(YTrain);\n\
         numIterationsPerEpoch = floor(numObservationsTrain / miniBatchSize);\n\
         numIterations = numEpochs * numIterationsPerEpoch;\n\
         if plots == \"training-progress\"\n\
             monitor = trainingProgressMonitor(...\n\
                 Metrics=\"Loss\",...\n\
                 Info=\"Epoch\",...\n\
                 XLabel=\"Iteration\");\n\
         end\n\
         iteration = 0;\n\
         epoch = 0;\n\
         while epoch < numEpochs && ~monitor.Stop\n\
             epoch = epoch + 1;\n\
             shuffle(mbq);\n\
             while hasdata(mbq) && ~monitor.Stop\n\
                 iteration = iteration + 1;\n\
                 [X,Y] = next(mbq);\n\
                 [loss,gradients,state] = dlfeval(@modelLoss,net,X,Y);\n\
                 net.State = state;\n\
                 [net,averageGrad,averageSqGrad] = adamupdate(net,gradients,averageGrad,averageSqGrad,iteration);\n\
                 if plots == \"training-progress\"\n\
                     recordMetrics(monitor,iteration,Loss=loss);\n\
                     updateInfo(monitor,Epoch=epoch + \" of \" + numEpochs);\n\
                     monitor.Progress = 100 * iteration/numIterations;\n\
                 end\n\
             end\n\
         end\n\
         assert(iteration == numIterations && monitor.Progress == 100);\n\
         losses = monitor.MetricData.Loss;\n\
         assert(isequal(size(losses), [numIterations 2]) && losses(end,2) < losses(1,2), 'loss falls');\n\
         assert(isequal(monitor.InfoData.Epoch(end), \"2 of 2\"));\n\
         assert(isequal(net.State.Parameter, [\"TrainedMean\";\"TrainedVariance\";\"TrainedMean\";\"TrainedVariance\"]));\n\
         assert(any(net.Layers(3).TrainedMean(:) ~= 0), 'running statistics follow the State');\n\
         assert(~isempty(findobj('Type','figure','Name','Training Progress')));\n\
         function [loss,gradients,state] = modelLoss(net,X,Y)\n\
             [YPred,state] = forward(net,X);\n\
             loss = crossentropy(YPred,Y);\n\
             gradients = dlgradient(loss,net.Learnables);\n\
         end\n\
         function [X,Y] = preprocessMiniBatch(XCell,YCell)\n\
             X = cat(4,XCell{1:end});\n\
             Y = cat(2,YCell{1:end});\n\
             Y = onehotencode(Y,1);\n\
         end\n\
";

/// minibatchqueue over custom datastores (lazy reads, streams, preview).
/// Native: `minibatchqueue_reads_custom_datastores_lazily`; browser:
/// `behavior_scripts_execute_in_browser`.
pub const MINIBATCHQUEUE_READS_CUSTOM_DATASTORES_LAZILY: &str = r#"
ds = PairDatastore(7);
q = minibatchqueue(ds, MiniBatchSize=3, OutputAsDlarray=false, OutputEnvironment="cpu");
assert(ds.Reads == 1, 'construction reads once to learn the variables');
[x, y] = next(q);
assert(isequal(x(:), [1; 2; 3]) && isequal(y(:), [10; 20; 30]));
assert(ds.Reads == 2, sprintf('reads after one batch: %d', ds.Reads));
assert(hasdata(q));
[x, ~] = next(q);
assert(isequal(x(:), [4; 5; 6]));
[x, ~] = next(q);
assert(isequal(x(:), 7));
assert(~hasdata(q));
reset(q);
assert(hasdata(q));
[x, ~] = next(q);
assert(isequal(x(:), [1; 2; 3]));
q = minibatchqueue(ds, MiniBatchSize=3, PartialMiniBatch="discard", OutputAsDlarray=false);
next(q); next(q);
assert(~hasdata(q));
try
    shuffle(q);
    error('test:refused', 'shuffle of a stream was accepted');
catch err
    assert(contains(err.message, 'Subsettable'), err.message);
end
try
    partition(q, 2, 1);
    error('test:refused', 'partition of a stream was accepted');
catch err
    assert(contains(err.message, 'Subsettable'), err.message);
end
reset(ds);
read(ds);
p = preview(ds);
assert(iscell(p) && isequal(size(p), [2 2]) && isequal(p{1,1}, 1));
x = read(ds);
assert(isequal(x{1,1}, 3), 'preview does not move the read position');

s = CountingSquares(10);
q = minibatchqueue(s, MiniBatchSize=4, OutputAsDlarray=false);
b = next(q);
assert(isequal(b(:), [1; 4; 9; 16]));
assert(s.Subsets == 2, sprintf('subsets read: %d', s.Subsets));
q2 = partition(q, 2, 2);
b = next(q2);
assert(isequal(b(:), [36; 49; 64; 81]));
shuffle(q);
b = next(q);
assert(numel(b) == 4 && all(ismember(b(:), (1:10)'.^2)));
big = PairDatastore(20, 12);
p = preview(big);
assert(isequal(size(p), [8 2]));

classdef PairDatastore < matlab.io.Datastore
    properties
        N
        Block = 2
        Cursor = 1
        Reads = 0
    end
    methods
        function ds = PairDatastore(n, block)
            ds.N = n;
            if nargin > 1
                ds.Block = block;
            end
        end
        function tf = hasdata(ds)
            tf = ds.Cursor <= ds.N;
        end
        function data = read(ds)
            last = min(ds.Cursor + ds.Block - 1, ds.N);
            k = (ds.Cursor:last)';
            data = [num2cell(k), num2cell(10 * k)];
            ds.Cursor = last + 1;
            ds.Reads = ds.Reads + 1;
        end
        function reset(ds)
            ds.Cursor = 1;
        end
        function p = progress(ds)
            p = (ds.Cursor - 1) / ds.N;
        end
    end
end

classdef CountingSquares < matlab.io.Datastore & matlab.io.datastore.Subsettable
    properties
        Values
        Cursor = 1
        Subsets = 0
    end
    methods
        function ds = CountingSquares(n)
            ds.Values = (1:n)'.^2;
        end
        function tf = hasdata(ds)
            tf = ds.Cursor <= numel(ds.Values);
        end
        function data = read(ds)
            data = ds.Values(ds.Cursor);
            ds.Cursor = ds.Cursor + 1;
        end
        function reset(ds)
            ds.Cursor = 1;
        end
        function n = numobservations(ds)
            n = numel(ds.Values);
        end
    end
    methods (Access = protected)
        function sub = subsetByReadIndices(ds, indices)
            ds.Subsets = ds.Subsets + 1;
            sub = CountingSquares(0);
            sub.Values = ds.Values(indices);
        end
    end
end
"#;

/// A subsettable custom datastore and a stream datastore read by readall,
/// subset, partition, shuffle and minibatchqueue. Native:
/// `minibatchqueue_reads_a_subsettable_custom_datastore`; browser and core
/// session: the custom class script tests.
pub const MINIBATCHQUEUE_READS_A_SUBSETTABLE_CUSTOM_DATASTORE: &str = r#"
ds = SquareDatastore(5);
assert(isa(ds, 'matlab.io.Datastore') && isa(ds, 'matlab.io.datastore.Subsettable'));
assert(isequal(readall(ds), (1:5)'.^2));
assert(numpartitions(ds) == 5);
assert(isequal(readall(subset(ds, [2 4])), [4; 16]));
assert(isequal(readall(partition(ds, 2, 2)), [16; 25]));
shuffled = readall(shuffle(ds));
assert(isequal(sort(shuffled), (1:5)'.^2));
q = minibatchqueue(ds, MiniBatchSize=2, OutputAsDlarray=false, OutputEnvironment="cpu");
b = next(q);
assert(numel(b) == 2 && isequal(b(:), [1; 4]));
q = minibatchqueue(ds, MiniBatchSize=2, OutputAsDlarray=false, PreprocessingEnvironment="background");
assert(hasdata(q));
counter = CountDatastore();
q = minibatchqueue(counter, MiniBatchSize=3, OutputAsDlarray=false);
b = next(q);
assert(isequal(b(:), [1; 2; 3]));
try
    minibatchqueue(counter, PreprocessingEnvironment="background");
    error('test:refused', 'a datastore that is not subsettable was accepted');
catch err
    assert(contains(err.message, 'Subsettable'), err.message);
end

classdef SquareDatastore < matlab.io.Datastore & matlab.io.datastore.Subsettable
    properties
        Values
        Cursor = 1
    end
    methods
        function ds = SquareDatastore(n)
            ds.Values = (1:n)'.^2;
        end
        function tf = hasdata(ds)
            tf = ds.Cursor <= numel(ds.Values);
        end
        function data = read(ds)
            data = ds.Values(ds.Cursor);
            ds.Cursor = ds.Cursor + 1;
        end
        function reset(ds)
            ds.Cursor = 1;
        end
        function n = numobservations(ds)
            n = numel(ds.Values);
        end
    end
    methods (Access = protected)
        function sub = subsetByReadIndices(ds, indices)
            sub = SquareDatastore(0);
            sub.Values = ds.Values(indices);
        end
    end
end

classdef CountDatastore < matlab.io.Datastore
    properties
        Cursor = 1
    end
    methods
        function tf = hasdata(ds)
            tf = ds.Cursor <= 4;
        end
        function data = read(ds)
            data = ds.Cursor;
            ds.Cursor = ds.Cursor + 1;
        end
        function reset(ds)
            ds.Cursor = 1;
        end
    end
end
"#;

/// Builtins that call methods of a user class: feval by method name,
/// arrayfun and cellfun over objects with a method handle. Shared by the
/// core session and browser tests of builtin-to-user-method calls.
pub const BUILTINS_CALL_USER_CLASS_METHODS: &str = r#"
c = Counter(4);
assert(feval('twice', c) == 8);
objs = [Counter(1), Counter(2), Counter(3)];
assert(isequal(arrayfun(@twice, objs), [2 4 6]));
assert(isequal(cellfun(@twice, {Counter(5), Counter(6)}), [10 12]));
h = @twice;
assert(h(Counter(7)) == 14);

classdef Counter
    properties
        Value = 0
    end
    methods
        function obj = Counter(v)
            obj.Value = v;
        end
        function y = twice(obj)
            y = 2 * obj.Value;
        end
    end
end
"#;

/// bertTokenizer and its methods: the R2026a doc examples
/// (https://www.mathworks.com/help/textanalytics/ref/berttokenizer.html and
/// the encode, decode, encodeTokens and subwordTokenize pages). The pages
/// load BERT-Base with `bert`; these scripts build a tokenizer whose
/// vocabulary holds the same subwords, so the codes are positions in it.
/// `decode` captures its display with a script-level `evalc`, because the
/// documented code reads `tokenizer` and `tokenCodes` from the script
/// workspace, which `expectDisplay`'s function workspace cannot see.
pub const BERT_TOKENIZER_EXAMPLES: &[(&str, &str)] = &[
    (
        "bertTokenizer",
        "expectDisplay('vocabulary = [\"math\" \"science\" \"engineering\" \"[PAD]\" \"[CLS]\" \"[UNK]\" \"[SEP]\"]; tokenizer = bertTokenizer(vocabulary)', { ...\n\
             '  bertTokenizer with properties:', '', ...\n\
             '        IgnoreCase: 1', ...\n\
             '      StripAccents: 1', ...\n\
             '      PaddingToken: \"[PAD]\"', ...\n\
             '       PaddingCode: 4', ...\n\
             '        StartToken: \"[CLS]\"', ...\n\
             '         StartCode: 5', ...\n\
             '      UnknownToken: \"[UNK]\"', ...\n\
             '       UnknownCode: 6', ...\n\
             '    SeparatorToken: \"[SEP]\"', ...\n\
             '     SeparatorCode: 7', ...\n\
             '       ContextSize: 512', ...\n\
             '         NumTokens: 7'});\n\
         t = bertTokenizer({'a','[PAD]','[CLS]','[UNK]','[SEP]','<s>'}, IgnoreCase=false, StripAccents=false, ContextSize=64, StartToken=\"<s>\");\n\
         assert(~t.IgnoreCase && ~t.StripAccents && t.ContextSize == 64 && t.StartCode == 6);\n\
         try\n\
             bertTokenizer([\"a\" \"[PAD]\" \"[CLS]\" \"[SEP]\"]);\n\
             error('expected a missing-token error');\n\
         catch err\n\
             assert(strcmp(err.identifier, 'RunMat:bertTokenizer:InvalidVocabulary'), err.identifier);\n\
         end\n\
         try\n\
             bertTokenizer([\"a\" \"a\" \"[PAD]\" \"[CLS]\" \"[UNK]\" \"[SEP]\"]);\n\
             error('expected a repeated-entry error');\n\
         catch err\n\
             assert(contains(err.message, 'repeated'), err.message);\n\
         end\n",
    ),
    (
        "encode",
        "vocabulary = [\"[PAD]\" \"[UNK]\" \"[CLS]\" \"[SEP]\" \"bid\" \"##ire\" \"##ction\" \"##al\" \"en\" \"##code\" \"##r\" \"representations\" \"from\" \"transformers\"];\n\
         tokenizer = bertTokenizer(vocabulary);\n\
         str = \"Bidirectional Encoder Representations from Transformers\";\n\
         [tokenCodes,segments] = encode(tokenizer,str);\n\
         assert(isequal(tokenCodes, {[3 5 6 7 8 9 10 11 12 13 14 4]}));\n\
         assert(isequal(segments, {ones(1,12)}));\n\
         [c, s] = tokenizer.encode([\"from\"; \"transformers\"], [\"bid\"; \"from\"]);\n\
         assert(isequal(size(c), [2 1]) && isequal(c{2}, [3 14 4 13 4]) && isequal(s{1}, [1 1 1 2 2]));\n\
         c = encode(tokenizer, 'from xyz', AddSpecialTokens=false);\n\
         assert(isequal(c, {[13 2]}));\n",
    ),
    (
        "decode",
        "vocabulary = [\"[PAD]\" \"[UNK]\" \"[CLS]\" \"[SEP]\" \"bid\" \"##ire\" \"##ction\" \"##al\" \"en\" \"##code\" \"##r\" \"representations\" \"from\" \"transformers\"];\n\
         tokenizer = bertTokenizer(vocabulary);\n\
         tokenCodes = [3 5 6 7 8 9 10 11 12 13 14 4];\n\
         text = evalc('str = decode(tokenizer,tokenCodes)');\n\
         assert(contains(text, '\"[CLS] bidirectional encoder representations from transformers [SEP]\"'), text);\n\
         assert(str == \"[CLS] bidirectional encoder representations from transformers [SEP]\");\n\
         assert(decode(tokenizer, int32([13 14])) == \"from transformers\");\n\
         s = decode(tokenizer, encode(tokenizer, [\"from\" \"bid\"]));\n\
         assert(isequal(s, [\"[CLS] from [SEP]\" \"[CLS] bid [SEP]\"]));\n\
         try\n\
             decode(tokenizer, 99);\n\
             error('expected an out-of-range error');\n\
         catch err\n\
             assert(strcmp(err.identifier, 'RunMat:decode:InvalidInput'), err.identifier);\n\
         end\n",
    ),
    (
        "subwordTokenize",
        "vocabulary = [\"[PAD]\" \"[UNK]\" \"[CLS]\" \"[SEP]\" \"bid\" \"##ire\" \"##ction\" \"##al\" \"en\" \"##code\" \"##r\" \"representations\" \"from\" \"transformers\"];\n\
         tokenizer = bertTokenizer(vocabulary);\n\
         str = \"Bidirectional Encoder Representations from Transformers\";\n\
         subwords = subwordTokenize(tokenizer,str);\n\
         assert(isequal(subwords, {[\"[CLS]\" \"bid\" \"##ire\" \"##ction\" \"##al\" \"en\" \"##code\" \"##r\" \"representations\" \"from\" \"transformers\" \"[SEP]\"]}));\n\
         subwords = subwordTokenize(tokenizer, \"from\", \"bid\", AddSpecialTokens=false);\n\
         assert(isequal(subwords, {[\"from\" \"bid\"]}));\n\
         words = wordTokenize(tokenizer, {'Hello, World!'; 'Résumé'});\n\
         assert(isequal(words{1}, [\"hello\" \",\" \"world\" \"!\"]) && isequal(words{2}, \"resume\"));\n",
    ),
    (
        "encodeTokens",
        "vocabulary = [\"[PAD]\" \"[UNK]\" \"[CLS]\" \"[SEP]\" \"bid\" \"##ire\" \"##ction\" \"##al\" \"en\" \"##code\" \"##r\" \"representations\" \"from\" \"transformers\"];\n\
         tokenizer = bertTokenizer(vocabulary);\n\
         tokens = [\"Bidirectional\" \"Encoder\" \"Representations\" \"from\" \"Transformers\"];\n\
         [tokenCodes,segments] = encodeTokens(tokenizer,tokens);\n\
         assert(isequal(tokenCodes, {[3 5 6 7 8 9 10 11 12 13 14 4]}));\n\
         assert(isequal(segments, {ones(1,12)}));\n\
         [c, s, idx] = encodeTokens(tokenizer, [\"from\" \"Bidirectional\"], [\"transformers\"]);\n\
         assert(isequal(c{1}, [3 13 5 6 7 8 4 14 4]) && isequal(s{1}, [1 1 1 1 1 1 1 2 2]));\n\
         assert(isequaln(idx, [NaN 1 2 2 2 2 NaN 1 NaN]));\n\
         c = encodeTokens(tokenizer, tokenizedDocument([\"from bid\"; \"transformers\"]), AddSpecialTokens=false);\n\
         assert(isequal(c, {[13 5]; 14}));\n",
    ),
];

/// Examples 2-3 of importONNXNetwork and importONNXLayers (R2026a): export
/// the pretrained squeezenet to ONNX, import it back as a DAGNetwork, a
/// LayerGraph, or a dlnetwork, and classify a 227x227 RGB image. The pages
/// export "squeezeNet.onnx" and import "squeezenet.onnx", which name one file
/// only on case-insensitive file systems; these scripts use one spelling.
/// The suites install the SqueezeNet fixture files (deep_learning_fixtures.rs,
/// `squeezenet_model_files`) in the model folder first; the fixture's conv10
/// bias makes "bell pepper" the top class of every image.
#[allow(dead_code)]
pub const SQUEEZENET_DOC_EXAMPLES: &[(&str, &str)] = &[
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importonnxnetwork.html
        "importONNXNetwork",
        "squeezeNet = squeezenet;\n\
         assert(numel(squeezeNet.Layers) == 68, num2str(numel(squeezeNet.Layers)));\n\
         exportONNXNetwork(squeezeNet,\"squeezenet.onnx\");\n\
         ClassNames = squeezeNet.Layers(end).Classes;\n\
         modelfile = \"squeezenet.onnx\";\n\
         net = importONNXNetwork(modelfile,OutputLayerType=\"classification\",Classes=ClassNames);\n\
         text = evalc('net');\n\
         assert(contains(text, 'DAGNetwork with properties:'), text);\n\
         assert(contains(text, '     InputNames: {''data''}'), text);\n\
         assert(contains(text, '    OutputNames: {''ClassificationLayer_prob''}'), text);\n\
         fprintf('squeezenet import: %d layers, %d connections\\n', numel(net.Layers), height(net.Connections));\n\
         assert(numel(net.Layers) == 70 && height(net.Connections) == 77, 'expected 70 layers and 77 connections');\n\
         assert(strcmp(net.Layers(1).Normalization, 'none'));\n\
         assert(strcmp(net.Layers(2).Name, 'data_Sub'), net.Layers(2).Name);\n\
         assert(isequal(size(net.Layers(2).Offset), [227 227 3]));\n\
         assert(max(abs(net.Layers(2).Offset(:) + squeezeNet.Layers(1).Mean(:))) < 1e-4);\n\
         assert(strcmp(net.Layers(end-2).Name, 'prob_flatten'), net.Layers(end-2).Name);\n\
         I = uint8(mod(reshape(0:384*512*3-1, 384, 512, 3), 251));\n\
         imwrite(I, 'peppers_fixture.png');\n\
         I = imread('peppers_fixture.png');\n\
         I = imresize(I,[227 227]);\n\
         label = classify(net,I);\n\
         assert(label == \"bell pepper\", char(label));\n\
         [~, s0] = classify(squeezeNet, I);\n\
         [~, s1] = classify(net, I);\n\
         assert(max(abs(s0 - s1)) < 1e-5, 'exported scores differ');\n\
         dlnet = importONNXNetwork(modelfile,TargetNetwork=\"dlnetwork\");\n\
         assert(isa(dlnet,'dlnetwork'));\n\
         assert(isequal(size(dlnet.Learnables), [52 3]), mat2str(size(dlnet.Learnables)));\n\
         assert(isequal(size(dlnet.State), [0 3]), mat2str(size(dlnet.State)));\n\
         assert(isequal(dlnet.InputNames, {'data'}));\n\
         X = dlarray(single(I),\"SSCB\");\n\
         prob = predict(dlnet,X);\n\
         [~,label] = max(prob);\n\
         assert(ClassNames(label) == \"bell pepper\", char(ClassNames(label)));\n",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importonnxlayers.html
        "importONNXLayers",
        "squeezeNet = squeezenet;\n\
         exportONNXNetwork(squeezeNet,\"squeezenet.onnx\");\n\
         ClassNames = squeezeNet.Layers(end).Classes;\n\
         modelfile = \"squeezenet.onnx\";\n\
         lgraph = importONNXLayers(modelfile,OutputLayerType=\"classification\");\n\
         assert(numel(lgraph.Layers) == 70 && height(lgraph.Connections) == 77, 'expected 70 layers and 77 connections');\n\
         text = evalc('lgraph');\n\
         assert(contains(text, 'LayerGraph with properties:'), text);\n\
         assert(contains(text, '     InputNames: {''data''}'), text);\n\
         assert(contains(text, '    OutputNames: {''ClassificationLayer_prob''}'), text);\n\
         cLayer = lgraph.Layers(end);\n\
         cLayer.Classes = ClassNames;\n\
         lgraph = replaceLayer(lgraph,lgraph.Layers(end).Name,cLayer);\n\
         net = assembleNetwork(lgraph);\n\
         I = uint8(mod(reshape(0:384*512*3-1, 384, 512, 3), 251));\n\
         I = imresize(I,[227 227]);\n\
         label = classify(net,I);\n\
         assert(label == \"bell pepper\", char(label));\n\
         lgraph = importONNXLayers(modelfile,TargetNetwork=\"dlnetwork\");\n\
         assert(isa(lgraph,'nnet.cnn.LayerGraph'), class(lgraph));\n\
         assert(isempty(lgraph.OutputNames));\n\
         dlnet = dlnetwork(lgraph);\n\
         prob = predict(dlnet,dlarray(single(I),\"SSCB\"));\n\
         [~,label] = max(prob);\n\
         assert(ClassNames(label) == \"bell pepper\", char(ClassNames(label)));\n",
    ),
];
