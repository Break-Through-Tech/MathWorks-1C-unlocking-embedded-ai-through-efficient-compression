%% quantization_matlab.m
% INT8 quantization of the same trained 1D CNN with MATLAB's dlquantizer,
% to compare with the Python INT8 model (static post-training quantization,
% qnnpack backend: 100% test accuracy, 59.3 KB file, 3.6x smaller).
%
% Steps:
%   1. Rebuild the Python CNN in MATLAB from original_reference_seed42.mat
%      and check it gives the same answers as Python.
%   2. Calibrate INT8 ranges on the 393 training windows.
%   3. Quantize, then measure validation and test accuracy, how often the
%      INT8 model agrees with the original, parameter memory, and latency.
%
% Requirements: MATLAB R2024a or later, Deep Learning Toolbox, and the
% Deep Learning Toolbox Model Compression Library add-on (MATLAB Online
% works). Reads the same files as projection_matlab.m (see its header) and
% writes results/matlab/quantization_matlab.csv (or quantization_matlab.csv
% next to itself if only this folder was uploaded).
%
% ExecutionEnvironment "MATLAB" simulates INT8 arithmetic inside MATLAB, so
% accuracy is meaningful but latency is not an INT8 speed-up measurement.
% Parameter memory comes from estimateNetworkMetrics; compare it with the
% Python numbers as a ratio (original / INT8), not as absolute file sizes.

folder = fileparts(mfilename("fullpath"));
[dataDir, outDir] = findFolders(folder);
classNames = ["Normal" "InnerRaceFault" "OuterRaceFault"];

%% Load data and the exported network
p = load(fullfile(folder, "original_reference_seed42.mat"));
[Xtrain, ~] = loadSplit(dataDir, "train", p, classNames);
[Xval, Tval] = loadSplit(dataDir, "val", p, classNames);
[Xtest, Ttest] = loadSplit(dataDir, "test", p, classNames);

net = buildNetwork();
net = loadWeights(net, p, false);

%% Check the MATLAB network gives the same answers as Python
err = max(abs(predictProbs(net, Xval) - p.python_val_probabilities), [], "all");
if err > 1e-3
    netFlipped = loadWeights(net, p, true);
    errFlipped = max(abs(predictProbs(netFlipped, Xval) - p.python_val_probabilities), [], "all");
    if errFlipped > 1e-3
        error("MATLAB rebuild does not match Python (max prob diff %.3g, flipped %.3g).", ...
            err, errFlipped);
    end
    net = netFlipped;
    err = errFlipped;
end
fprintf("MATLAB rebuild matches Python: max |probability difference| = %.2e\n", err);

%% Calibrate and quantize
dq = dlquantizer(net, ExecutionEnvironment="MATLAB");
% Releases differ in which sequence layout calibrate accepts, so try each.
calLayouts = {
    "datastore, each window 5000 x 1 (time x channel)", arrayDatastore(Xtrain.', IterationDimension=2)
    "numeric 5000 x 1 x N (time x channel x batch)",    permute(Xtrain, [2 3 1])
    "numeric 1 x 5000 x N (channel x time x batch)",    permute(Xtrain, [3 2 1])
    "numeric 1 x N x 5000 (channel x batch x time)",    permute(Xtrain, [3 1 2])
    "numeric N x 5000 (batch x time)",                   Xtrain};
calResults = [];
for i = 1:size(calLayouts, 1)
    try
        calResults = calibrate(dq, calLayouts{i, 2});
        fprintf("Calibrated with %s.\n", calLayouts{i, 1});
        break
    catch e
        fprintf("Calibration with %s failed: %s\n", calLayouts{i, 1}, e.message);
        dq = dlquantizer(net, ExecutionEnvironment="MATLAB");
    end
end
if isempty(calResults)
    error("Calibration failed for every data layout; see the messages above.");
end
fprintf("Calibrated %d quantizable values on %d training windows.\n", height(calResults), size(Xtrain, 1));
qNet = quantize(dq);

details = quantizationDetails(qNet);
fprintf("Quantized layers: %s\n", strjoin(string(details.QuantizedLayerNames), ", "));

%% Measure both networks
rows = [measureRow("Original (FP32)", net, net, Xval, Tval, Xtest, Ttest, classNames)
        measureRow("MATLAB INT8 (dlquantizer)", qNet, net, Xval, Tval, Xtest, Ttest, classNames)];
rows.memory_ratio = rows.parameter_memory_mb(1) ./ rows.parameter_memory_mb;
rows.matlab_release = repmat(string(version("-release")), height(rows), 1);

outPath = fullfile(outDir, "quantization_matlab.csv");
writetable(rows, outPath);
disp(rows);
fprintf("Wrote %s\n", outPath);
fprintf("Python INT8 for comparison: test accuracy 1.0000, 3.6x smaller file (214.8 KB -> 59.3 KB).\n");


%% ------------------------------------------------------------------------
function [dataDir, outDir] = findFolders(folder)
    % Inside the repository data/ and results/ sit next to matlab/;
    % otherwise everything is expected in this script's folder.
    root = fileparts(folder);
    if isfile(fullfile(root, "data", "train.mat"))
        dataDir = fullfile(root, "data");
        outDir = fullfile(root, "results", "matlab");
        if ~isfolder(outDir)
            mkdir(outDir);
        end
    else
        dataDir = folder;
        outDir = folder;
    end
end

function [X, T] = loadSplit(folder, split, p, classNames)
    s = load(fullfile(folder, split + ".mat"));
    data = s.(split + "Data");
    labels = string(s.(split + "Labels"));
    X = single((data - p.train_mean) ./ p.train_std);   % N x 5000, standardized
    T = categorical(labels(:), classNames);
end

function net = buildNetwork()
    % Same architecture as src/cnn_1D/cnn_model.py (BearingCNN).
    filterSizes = [15 9 7 5];
    numFilters = [16 32 64 96];
    layers = sequenceInputLayer(1, MinLength=5000, Name="input");
    for b = 1:4
        layers = [layers
            convolution1dLayer(filterSizes(b), numFilters(b), Padding="same", Name="conv" + b)
            batchNormalizationLayer(Name="bn" + b)
            reluLayer(Name="relu" + b)
            maxPooling1dLayer(4, Stride=4, Name="pool" + b)]; %#ok<AGROW>
    end
    layers = [layers
        globalAveragePooling1dLayer(Name="gap")
        dropoutLayer(0.2, Name="drop")
        fullyConnectedLayer(3, Name="fc")
        softmaxLayer(Name="softmax")];
    net = dlnetwork(layers);
end

function net = loadWeights(net, p, flipKernels)
    learnables = net.Learnables;
    for i = 1:height(learnables)
        layer = string(learnables.Layer(i));
        parameter = string(learnables.Parameter(i));
        value = p.(layer + "_" + parameter);
        if flipKernels && startsWith(layer, "conv") && parameter == "Weights"
            value = flip(value, 1);
        end
        learnables.Value{i} = dlarray(single(reshape(value, size(learnables.Value{i}))));
    end
    net.Learnables = learnables;

    state = net.State;
    for i = 1:height(state)
        value = p.(string(state.Layer(i)) + "_" + string(state.Parameter(i)));
        state.Value{i} = dlarray(single(reshape(value, size(state.Value{i}))));
    end
    net.State = state;
end

function P = predictProbs(net, X)
    Y = predict(net, dlarray(X, "BTC"));   % 3 x N
    P = double(extractdata(Y))';
end

function labels = predictLabels(net, X, classNames)
    [~, index] = max(predictProbs(net, X), [], 2);
    labels = categorical(classNames(index)', classNames);
end

function mb = parameterMemoryMB(net)
    metrics = estimateNetworkMetrics(net);
    names = string(metrics.Properties.VariableNames);
    column = names(startsWith(names, "ParameterMemory"));
    mb = sum(metrics.(column(1)));
end

function row = measureRow(method, net, reference, Xval, Tval, Xtest, Ttest, classNames)
    file = string(tempname) + ".mat";
    save(file, "net");
    info = dir(file);
    delete(file);

    threads = maxNumCompThreads(1);
    sample = dlarray(Xval(1, :), "BTC");
    predict(net, sample);                                % warm-up
    latency = 1000 * timeit(@() predict(net, sample));
    maxNumCompThreads(threads);

    testLabels = predictLabels(net, Xtest, classNames);
    agreement = mean(testLabels == predictLabels(reference, Xtest, classNames));

    row = table(string(method), mean(predictLabels(net, Xval, classNames) == Tval), ...
        mean(testLabels == Ttest), sum(testLabels == Ttest), agreement, ...
        parameterMemoryMB(net), info.bytes / 1e6, latency, ...
        VariableNames=["method" "val_accuracy" "test_accuracy" "test_correct" ...
        "test_agreement_with_fp32" "parameter_memory_mb" "mat_size_mb" "latency_ms"]);
    fprintf("%-28s val %.4f | test %.4f (%d/102) | agrees %.4f | params %.4f MB | %.3f ms\n", ...
        method, row.val_accuracy, row.test_accuracy, row.test_correct, agreement, ...
        row.parameter_memory_mb, latency);
end
