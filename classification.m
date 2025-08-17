% classification.m - Flower classification using CNN
% COMP3007/COMP4106 Computer Vision Coursework

%% Setup and data loading
clear all; close all; clc;

% Define paths to the data
datasetPath = '17flowers';
% Display important information
categories = dir(datasetPath);
categories = categories([categories.isdir]); % Only get directories
categories = categories(3:end); % Remove . and .. directories
numClasses = numel(categories);
fprintf('Number of categories: %d\n', numClasses);

% Create imageDatastore for loading and organizing images
imds = imageDatastore(fullfile(datasetPath, {categories.name}), ...
    'LabelSource', 'foldernames');

% Display a sample image
testImage = readimage(imds, 1);
figure;
imshow(testImage);
title('Sample image from dataset');
fprintf('Sample image loaded successfully\n');

% Display dataset information
fprintf('Number of images: %d\n', numel(imds.Files));
classCounts = countEachLabel(imds);
disp(classCounts);

% Resize all images to 256x256 (as required)
imds.ReadFcn = @(filename) imresize(imread(filename), [256 256]);

% Split the data into training and validation sets (80% training, 20% validation)
[trainingSet, validationSet] = splitEachLabel(imds, 0.8, 'randomized');
fprintf('Training images: %d\n', numel(trainingSet.Files));
fprintf('Validation images: %d\n', numel(validationSet.Files));

%% Create data augmentation
% Add data augmentation to increase dataset variety
augmenter = imageDataAugmenter('RandRotation', [-20, 20], ...
                              'RandXTranslation', [-10, 10], ...
                              'RandYTranslation', [-10, 10], ...
                              'RandXScale', [0.9, 1.1], ...
                              'RandYScale', [0.9, 1.1], ...
                              'RandXReflection', true);

% Create augmented image datastore
augImds = augmentedImageDatastore([256 256 3], trainingSet, 'DataAugmentation', augmenter);

%% Define an improved CNN Architecture
net_layers = [
    imageInputLayer([256 256 3])
    
    % First convolutional block
    convolution2dLayer(3, 32, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    convolution2dLayer(3, 32, 'Padding', 'same') % Additional conv layer
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    
    % Second convolutional block
    convolution2dLayer(3, 64, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    convolution2dLayer(3, 64, 'Padding', 'same') % Additional conv layer
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    
    % Third convolutional block
    convolution2dLayer(3, 128, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    convolution2dLayer(3, 128, 'Padding', 'same') % Additional conv layer
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    
    % Fourth convolutional block
    convolution2dLayer(3, 256, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    convolution2dLayer(3, 256, 'Padding', 'same') % Additional conv layer
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    
    % Fully connected layers
    fullyConnectedLayer(512)
    batchNormalizationLayer
    reluLayer
    dropoutLayer(0.5)
    
    fullyConnectedLayer(256)
    batchNormalizationLayer
    reluLayer
    dropoutLayer(0.5)
    
    fullyConnectedLayer(numClasses)
    softmaxLayer
    classificationLayer];

%% Improved Training options
train_options = trainingOptions('sgdm', ...
    'InitialLearnRate', 0.001, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.1, ...
    'LearnRateDropPeriod', 10, ...
    'MaxEpochs', 30, ...
    'MiniBatchSize', 16, ...
    'L2Regularization', 0.0001, ... % Weight decay to prevent overfitting
    'Shuffle', 'every-epoch', ...
    'ValidationData', validationSet, ...
    'ValidationFrequency', 30, ...
    'Verbose', true, ...
    'Plots', 'training-progress', ...
    'ExecutionEnvironment', 'auto');

%% Train the network
fprintf('Training the network...\n');
net = trainNetwork(augImds, net_layers, train_options);
fprintf('Training completed successfully.\n');

% Evaluate the network
fprintf('Evaluating the network...\n');
YPred = classify(net, validationSet);
YValidation = validationSet.Labels;
accuracy = sum(YPred == YValidation)/numel(YValidation);
fprintf('Validation accuracy: %.2f%%\n', accuracy*100);

% Calculate per-class accuracies
classAccuracy = zeros(numClasses, 1);
for i = 1:numClasses
    className = categories(i).name;
    classIdx = YValidation == className;
    if sum(classIdx) > 0
        classAccuracy(i) = sum(YPred(classIdx) == className) / sum(classIdx);
    end
end

% Display per-class accuracies
fprintf('\nPer-class accuracy:\n');
for i = 1:numClasses
    fprintf('%s: %.2f%%\n', categories(i).name, classAccuracy(i)*100);
end

% Create a confusion matrix
figure;
confusionchart(YValidation, YPred);
title('Confusion Matrix for Validation Data');

% Save the network
save('classnet.mat', 'net');
fprintf('Network saved as "classnet.mat"\n');