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
        // Example 1 (simplenet.onnx from deep_learning_fixtures.rs). Examples 2-4
        // need squeezenet, peppers.png and multi-output import (open).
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
         assert(max(abs(sum(extractdata(prob),1) - 1)) < 1e-5);\n",
    ),
    (
        // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importonnxlayers.html
        // Example 1 (simplenet.onnx). Examples 2-4 need squeezenet,
        // replaceLayer/assembleNetwork and placeholder layers (open).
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
         % Member sizes print as [20x1 single]; MATLAB prints [20×1 single] (general display item).\n\
         assert(~isempty(regexp(displayed, 'RawAlpha: \\[20.1 single\\]', 'once')), displayed);\n\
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
];
