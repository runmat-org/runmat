use crate::*;

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Datastore owner",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/builtins/datastores.rs"),
};

const EVIDENCE: BuiltinDocumentationEvidence = BuiltinDocumentationEvidence {
    implementation: &[SOURCE],
    verification: &[BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::IntegrationTest,
        label: "Datastore and mini-batch queue doc examples",
        location: "crates/runmat-vm/tests/deep_learning_builtins.rs",
    }],
    notes: &[],
};

/// Writes two labeled folders of 8-by-8 grayscale PNG images.
macro_rules! setup {
    () => {
        "root = tempname; mkdir(root); mkdir(fullfile(root,'cat')); mkdir(fullfile(root,'dog'));\nfor k = 1:3\n  imwrite(uint8(k*ones(8,8)), fullfile(root,'cat',sprintf('c%d.png',k)));\n  imwrite(uint8(100+k*ones(8,8)), fullfile(root,'dog',sprintf('d%d.png',k)));\nend\n"
    };
}

const fn example(
    id: &'static str,
    title: &'static str,
    program: &'static str,
    assertions: &'static str,
) -> BuiltinExample {
    BuiltinExample {
        id,
        title,
        program,
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: assertions },
    }
}

pub(super) const IMAGE_DATASTORE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("imageDatastore"),
    slug: Some("imagedatastore"),
    summary: "Create a datastore for a collection of image files.",
    description: "`imds = imageDatastore(location)` lists the image files at `location`: a folder, a file name, or a list of them, with `*` wildcards. Files are listed in sorted order within each folder. `IncludeSubfolders=true` also lists the files in every subfolder. `LabelSource='foldernames'` sets `Labels` to a categorical vector of the name of the folder that holds each file. `FileExtensions` limits the listed files to the given extensions; the default lists every extension that `imread` reads.",
    keywords: &["datastore", "image", "labels", "deep learning", "training data"],
    related: &["augmentedImageDatastore", "splitEachLabel", "combine", "transform", "minibatchqueue", "imread"],
    sections: &[
        BuiltinDocumentationSection { heading: "Reading", paragraphs: &[
            "`read(imds)` returns the next image and advances the datastore. With `ReadSize` greater than 1 it returns a cell column of up to `ReadSize` images. The second output is a struct with `Filename`, `FileSize` and `Label` (when the datastore has labels). `hasdata(imds)` reports whether another read is available, `reset(imds)` restarts at the first file, and `readall(imds)` returns every image in a cell column. `readimage(imds,i)` reads file `i` and `preview(imds)` reads the first file without moving the datastore.",
            "`ReadFcn` is the function that reads one file; the default is `@readDatastoreImage`. A custom `ReadFcn` receives the file name and returns the image.",
        ]},
        BuiltinDocumentationSection { heading: "Labels and subsets", paragraphs: &[
            "`countEachLabel(imds)` returns a table of each label and its number of files. `splitEachLabel` divides the files of each label between new datastores. `shuffle(imds)` returns a new datastore with the files (and their labels) in random order. `subset(imds,indices)` and `partition(imds,n,index)` return new datastores with part of the files; `numpartitions(imds)` is the number of files.",
            "`imageDatastore` is a handle object: copies of `imds` share the read position.",
        ]},
    ],
    examples: &[example(
        "folders",
        "Label images by folder name",
        concat!(setup!(), "imds = imageDatastore(root, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');\nimg = read(imds);\ncounts = countEachLabel(imds);"),
        "assert(numel(imds.Files) == 6); assert(isequal(size(img), [8 8])); assert(isequal(counts.Count, [3;3])); assert(isequal(cellstr(char(imds.Labels(4))), {'dog'}));",
    )],
    example_exemption: None,
    faqs: &[],
    links: &[SOURCE],
    media: &[],
    evidence: EVIDENCE,
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Stable),
};

pub(super) const AUGMENTED_IMAGE_DATASTORE: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("augmentedImageDatastore"),
    slug: Some("augmentedimagedatastore"),
    summary: "Resize and preprocess batches of images for training and prediction.",
    description: "`auimds = augmentedImageDatastore(outputSize,imds)` reads the images of an image datastore and resizes each one to `outputSize` (`[height width]`; a third element is ignored). `augmentedImageDatastore(outputSize,X,Y)` and `(outputSize,X)` take the images from the 4-D array `X` (height-by-width-by-channels-by-observations) with responses `Y`. `read` returns a table of up to `MiniBatchSize` (default 128) observations with the variable `input`, holding one image per row, and `response` when the source has labels or responses.",
    keywords: &["augmentation", "resize", "datastore", "deep learning", "mini-batch"],
    related: &["imageDatastore", "minibatchqueue", "trainNetwork"],
    sections: &[
        BuiltinDocumentationSection { heading: "Options", paragraphs: &[
            "`OutputSizeMode` is `'resize'` (default; bilinear interpolation with antialiasing), `'centercrop'` (the center `outputSize` window) or `'randcrop'` (a random window). `ColorPreprocessing` is `'none'` (default), `'gray2rgb'` (replicate a one-channel image to three channels) or `'rgb2gray'` (convert a three-channel image with `rgb2gray`). Images that already have the required number of channels are not converted.",
            "`DataAugmentation` accepts `'none'`. `DispatchInBackground` is stored and applies to training and prediction only. `NumObservations` is the number of observations in one epoch.",
        ]},
    ],
    examples: &[example(
        "resize",
        "Resize images from a datastore",
        concat!(setup!(), "imds = imageDatastore(root, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');\nauimds = augmentedImageDatastore([4 4], imds);\nA = read(auimds);"),
        "assert(height(A) == 6); assert(isequal(size(A.input{1}), [4 4])); assert(isequal(string(A.Properties.VariableNames), [\"input\",\"response\"]));",
    )],
    ..IMAGE_DATASTORE
};

pub(super) const COMBINE: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("combine"),
    slug: Some("combine"),
    summary: "Combine datastores.",
    description: "`dsnew = combine(ds1,...,dsN)` returns a `CombinedDatastore` whose `read` reads one observation from each underlying datastore and concatenates the results horizontally into a cell row (a table result is split into one cell per variable). The underlying datastores are copied; reading `dsnew` does not move them. `combine(...,ReadOrder='sequential')` returns a `SequentialDatastore` that reads every observation of `ds1`, then of `ds2`, and so on; each read returns a 1-by-1 cell.",
    keywords: &["datastore", "combine", "concatenate", "sequential"],
    related: &["imageDatastore", "arrayDatastore", "transform", "minibatchqueue"],
    sections: &[],
    examples: &[example(
        "pair",
        "Pair images with a transformed copy",
        concat!(setup!(), "imds = imageDatastore(fullfile(root,'cat'));\nimds2 = transform(imds, @(x) 2*x);\nds = combine(imds, imds2);\ndata = read(ds);"),
        "assert(iscell(data)); assert(isequal(size(data), [1 2])); assert(isequal(data{2}, 2*data{1}));",
    )],
    ..IMAGE_DATASTORE
};

pub(super) const TRANSFORM: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("transform"),
    slug: Some("transform"),
    summary: "Transform the data read from a datastore.",
    description: "`dsnew = transform(ds,@fcn)` returns a `TransformedDatastore` whose `read` returns `fcn(read(ds))`. With `IncludeInfo=true`, `fcn` takes and returns the data and the info struct. The underlying datastore is copied.",
    keywords: &["datastore", "transform", "preprocess"],
    related: &["combine", "imageDatastore"],
    sections: &[],
    examples: &[example(
        "double",
        "Scale each image",
        concat!(setup!(), "imds = imageDatastore(fullfile(root,'cat'));\nds = transform(imds, @(x) x + 1);\nimg = read(ds);"),
        "assert(isequal(img, uint8(2*ones(8,8))));",
    )],
    ..IMAGE_DATASTORE
};

pub(super) const SPLIT_EACH_LABEL: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("splitEachLabel"),
    slug: Some("spliteachlabel"),
    summary: "Split the files of each label between new image datastores.",
    description: "`[imds1,imds2] = splitEachLabel(imds,p)` assigns, for each label, the first `p` files (an integer) or the fraction `p` of them, rounded down, to `imds1` and the rest to `imds2`. `splitEachLabel(imds,p1,...,pN)` returns `N+1` datastores. `'randomized'` draws the files of each label at random. `Include` or `Exclude` limits the split to some labels. Files of the outputs are ordered by label, then by their order in `imds`.",
    keywords: &["datastore", "labels", "split", "training", "validation"],
    related: &["imageDatastore", "countEachLabel"],
    sections: &[],
    examples: &[example(
        "split",
        "Hold out one image per label",
        concat!(setup!(), "imds = imageDatastore(root, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');\n[train, test] = splitEachLabel(imds, 2);"),
        "assert(numel(train.Files) == 4); assert(numel(test.Files) == 2);",
    )],
    ..IMAGE_DATASTORE
};

pub(super) const READ_DATASTORE_IMAGE: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("readDatastoreImage"),
    slug: Some("readdatastoreimage"),
    summary: "Read one image file for an image datastore.",
    description: "`img = readDatastoreImage(filename)` reads the image in `filename` as `imread` does. It is the default `ReadFcn` of `imageDatastore`.",
    keywords: &["datastore", "image", "read"],
    related: &["imageDatastore", "imread"],
    sections: &[],
    examples: &[example(
        "read",
        "Read one image",
        concat!(setup!(), "img = readDatastoreImage(fullfile(root,'cat','c1.png'));"),
        "assert(isequal(img, uint8(ones(8,8))));",
    )],
    ..IMAGE_DATASTORE
};

pub(super) const METHOD: BuiltinDocumentation = BuiltinDocumentation {
    title: None,
    slug: None,
    sections: &[],
    examples: &[],
    example_exemption: Some(
        "The imageDatastore, augmentedImageDatastore and combine references document the shared datastore methods.",
    ),
    ..IMAGE_DATASTORE
};
