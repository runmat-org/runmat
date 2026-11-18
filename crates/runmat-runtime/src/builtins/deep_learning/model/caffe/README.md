# Caffe import prerequisites

The two names remain unavailable. The reader in this directory is a private, test-compiled prerequisite; it does not construct or execute a network.

- `importCaffeLayers(protofile)` and `importCaffeLayers(protofile,'InputSize',sz)` consume a deployment `.prototxt`. A sequential result is a Layer vector; branches require a LayerGraph that retains the real connections.
- `importCaffeNetwork(protofile,datafile)` and its name-value form consume deployment text and a `.caffemodel`. The result is a SeriesNetwork or DAGNetwork. `InputSize` supplies missing image geometry, `AverageImage` specifies zero-center normalization, and `Classes` sets the output labels. The reference also describes the deprecated `ClassNames` option.
- Import must apply inference-phase layer rules, preserve in-place blob and branch connectivity, and map Caffe BGR input to MATLAB RGB. The input layer is an ImageInputLayer, not an unformatted or feature-input substitute.

The Caffe 1.0 V2 checkpoint preflight reads named layers and their BlobProto parameters. It borrows one packed single- or double-precision data field per blob, checks positive dimensions, and requires the byte extent to match the shape exactly. The encoded input is limited to 64 MiB, with at most 4,096 layers, 16 blobs per layer, and eight dimensions per blob. V1 layer records, legacy four-field blob dimensions, and split or unpacked parameter data are not admitted. Gradients and architecture metadata in the checkpoint do not become weights or graph controls.

A future public importer must use the caller's captured filesystem and path resolution authority, admit its buffers under the caller's host memory policy, parse and validate the deployment text, match weights to selected layers and exact parameter shapes, and publish through the existing layer collection and network construction paths. That work needs canonical image input, common 2-D kernels, and graph planning for branches. Do not load a mean file or other referenced resource without separate scoped admission. File discovery, support-package handling, code generation, and provider qualification remain open.

References: [MathWorks: layer import](https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importcaffelayers.html), [MathWorks: network import](https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importcaffenetwork.html), and [BVLC Caffe 1.0 protobuf schema](https://raw.githubusercontent.com/BVLC/caffe/1.0/src/caffe/proto/caffe.proto).
