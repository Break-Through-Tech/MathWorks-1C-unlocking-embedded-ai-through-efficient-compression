%% projection_matlab.m
% Projection Part 2: compare our Python projection with MATLAB's built-in
% compressNetworkUsingProjection on the same trained 1D CNN.
%
% Python projection (src/cnn_1D/cnn_project.py) splits conv3 and conv4
% using an SVD of their WEIGHTS. MATLAB's projection runs training data
% through the network and uses PCA of each layer's ACTIVATIONS (neuronPCA),
% so it knows which directions the data actually uses. To compare the two
% fairly, each MATLAB model is compressed to about the same number of
% learnables as the matching Python model, then fine-tuned with the same
% settings (Adam, lr 1e-4, 15 epochs, batch 32, best validation loss kept).
%
% Requirements: MATLAB R2024a or later, Deep Learning Toolbox, and the
% Deep Learning Toolbox Model Compression Library add-on (MATLAB Online
% works).
%
% Steps:
%   1. Put the repository (or at least its matlab/ and data/ folders) in
%      MATLAB Online, e.g. by uploading them or cloning the repository.
%   2. Open matlab/ and run this script. It reads the exported weights from
%      matlab/original_reference_seed42.mat and the data from data/, and
%      writes results/matlab/projection_matlab.csv.
%   If only this folder is uploaded, put train.mat, val.mat, and test.mat
%   next to the script; the CSV is then written here as well.
%
% original_reference_seed42.mat was made by export_for_matlab.py (also in
% this folder). Only re-run that if the source model changes.
%
% MATLAB latency and file sizes are measured differently from Python's
% (timeit on predict, and a .mat file instead of a .pth), so compare
% them within this table, not against results/experiments.csv.

folder = fileparts(mfilename("fullpath"));
[dataDir, outDir] = findFolders(folder);
classNames = ["Normal" "InnerRaceFault" "OuterRaceFault"];

% Python projected models (conv3 + conv4, fraction of rank kept) and their
% total parameter counts, from results/projection_final.csv.
rankKept     = [0.5   0.25  0.1   0.05 0.02];
pythonParams = [34947 20355 11651 8707 6883];

fineTuneEpochs = 15;
fineTuneLR = 1e-4;
miniBatch = 32;
projectLayers = ["conv3" "conv4"];

%% Load data and the exported network
p = load(fullfile(folder, "original_reference_seed42.mat"));
[Xtrain, Ttrain] = loadSplit(dataDir, "train", p, classNames);
[Xval, Tval] = loadSplit(dataDir, "val", p, classNames);
[Xtest, Ttest] = loadSplit(dataDir, "test", p, classNames);

net = buildNetwork();
net = loadWeights(net, p, false);

%% Check the MATLAB network gives the same answers as Python
err = max(abs(predictProbs(net, Xval) - p.python_val_probabilities), [], "all");
if err > 1e-3
    % MATLAB and PyTorch could differ in kernel orientation; try flipped.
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
fprintf("Learnables: %d (Python: %d)\n", countLearnables(net), p.parameters);

%% Activation statistics from the training split
dsTrain = arrayDatastore(Xtrain, IterationDimension=1);
mbq = minibatchqueue(dsTrain, MiniBatchSize=miniBatch, ...
    MiniBatchFcn=@(x) cat(1, x{:}), MiniBatchFormat="BTC", ...
    PartialMiniBatch="return");   % batch x 5000 time steps, 1 channel
npca = neuronPCA(net, mbq);

%% Dense baseline, measured in this session
rows = measureRow("Dense (no compression)", NaN, NaN, NaN, net, net, Xval, Tval, Xtest, Ttest, classNames);

%% Project to each Python size, fine-tune, measure
for i = 1:numel(rankKept)
    fprintf("\n--- Matching Python %g%% rank (%d params) ---\n", 100 * rankKept(i), pythonParams(i));
    [netProjected, goal] = projectToSize(net, npca, pythonParams(i), projectLayers);
    fprintf("LearnablesReductionGoal %.3f -> %d learnables\n", goal, countLearnables(netProjected));

    rng(42);
    netTuned = fineTune(netProjected, Xtrain, Ttrain, Xval, Tval, ...
        fineTuneEpochs, fineTuneLR, miniBatch);

    rows = [rows; measureRow("MATLAB projection (activation PCA)", rankKept(i), ...
        pythonParams(i), goal, netProjected, netTuned, Xval, Tval, Xtest, Ttest, classNames)]; %#ok<AGROW>
end

rows.matlab_release = repmat(string(version("-release")), height(rows), 1);
outPath = fullfile(outDir, "projection_matlab.csv");
writetable(rows, outPath);
disp(rows);
fprintf("Wrote %s\n", outPath);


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

function n = countLearnables(net)
    n = sum(cellfun(@numel, net.Learnables.Value));
end

function [best, bestGoal] = projectToSize(net, npca, target, layerNames)
    % Bisect LearnablesReductionGoal until the projected network has about
    % `target` learnables in total.
    lo = 0; hi = 0.999;
    best = []; bestGoal = NaN; lastError = [];
    for iteration = 1:14
        goal = (lo + hi) / 2;
        try
            candidate = compressNetworkUsingProjection(net, npca, ...
                LearnablesReductionGoal=goal, LayerNames=layerNames, ...
                VerbosityLevel="off");
        catch e
            lastError = e;
            hi = goal;
            continue
        end
        n = countLearnables(candidate);
        if n > target
            lo = goal;
        else
            hi = goal;
        end
        if isempty(best) || abs(n - target) < abs(countLearnables(best) - target)
            best = candidate;
            bestGoal = goal;
        end
    end
    if isempty(best)
        rethrow(lastError);
    end
end

function net = fineTune(net, Xtrain, Ttrain, Xval, Tval, epochs, lr, miniBatch)
    args = {"adam", "InitialLearnRate", lr, "MaxEpochs", epochs, ...
        "MiniBatchSize", miniBatch, "Shuffle", "every-epoch", ...
        "ValidationData", {Xval, Tval}, ...
        "ValidationFrequency", ceil(size(Xtrain, 1) / miniBatch), ...
        "InputDataFormats", "BTC", "Verbose", false, "Plots", "none"};
    try
        options = trainingOptions(args{:}, "OutputNetwork", "best-validation");
    catch
        options = trainingOptions(args{:}, "OutputNetwork", "best-validation-loss");
    end
    net = trainnet(Xtrain, Ttrain, net, "crossentropy", options);
end

function acc = accuracyOf(net, X, T, classNames)
    [~, index] = max(predictProbs(net, X), [], 2);
    acc = mean(categorical(classNames(index)', classNames) == T);
end

function row = measureRow(method, keep, pythonParams, goal, netBefore, net, ...
        Xval, Tval, Xtest, Ttest, classNames)
    file = string(tempname) + ".mat";
    save(file, "net");
    info = dir(file);
    delete(file);

    threads = maxNumCompThreads(1);
    sample = dlarray(Xval(1, :), "BTC");
    predict(net, sample);                                % warm-up
    latency = 1000 * timeit(@() predict(net, sample));
    maxNumCompThreads(threads);

    row = table(string(method), keep, pythonParams, goal, countLearnables(net), ...
        info.bytes / 1e6, accuracyOf(netBefore, Xval, Tval, classNames), ...
        accuracyOf(net, Xval, Tval, classNames), accuracyOf(net, Xtest, Ttest, classNames), ...
        latency, ...
        VariableNames=["method" "python_rank_kept" "python_params" ...
        "learnables_reduction_goal" "learnables" "mat_size_mb" ...
        "val_acc_before_finetune" "val_accuracy" "test_accuracy" "latency_ms"]);
    fprintf("%-36s learnables %6d | val %.2f -> %.2f | test %.4f | %.4f MB | %.3f ms\n", ...
        method, row.learnables, row.val_acc_before_finetune, row.val_accuracy, ...
        row.test_accuracy, row.mat_size_mb, latency);
end
