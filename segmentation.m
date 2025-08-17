% segmentation.m - Flower segmentation using CNN
% COMP3007/COMP4106 Computer Vision Coursework

%% Setup and data loading
clear all; close all; clc;

% Define paths to the data
datasetPath = 'daffodilSeg';
imagesDir = fullfile(datasetPath, 'ImagesRsz256');
labelsDir = fullfile(datasetPath, 'LabelsRsz256');

% Display folder information
fprintf('Images directory: %s\n', imagesDir);
fprintf('Labels directory: %s\n', labelsDir);

% Get image and label files with the same names
imageFiles = dir(fullfile(imagesDir, '*.png'));
labelFiles = dir(fullfile(labelsDir, '*.png'));

% Check if we have matching files
fprintf('Number of images: %d\n', numel(imageFiles));
fprintf('Number of labels: %d\n', numel(labelFiles));

% Create datastores for images and pixel labels
imds = imageDatastore(fullfile(imagesDir, {imageFiles.name}));
classNames = ["background", "flower"];
labelIDs = [0 1]; % 0 for background, 1 for flower. Ignoring other values (2,3,4)

% Function to read and process label images
labelReader = @(filename) processLabelImage(filename, labelIDs);
pxds = pixelLabelDatastore(fullfile(labelsDir, {labelFiles.name}), classNames, labelIDs, ...
    'ReadFcn', labelReader);

% Display a sample image and its label
I = readimage(imds, 1);
C = readimage(pxds, 1);

figure;
subplot(1,2,1); imshow(I);
title('Sample Image');
subplot(1,2,2); imshow(label2rgb(C));
title('Sample Label (Ground Truth)');
fprintf('Sample image loaded successfully\n');

% Create a datastore that combines images and labels for training
ds = combine(imds, pxds);

% Split the data for training and validation (80% training, 20% validation)
numFiles = numel(imageFiles);
numTrainFiles = floor(0.8 * numFiles);
numValFiles = numFiles - numTrainFiles;

% Create training and validation partitions
indices = randperm(numFiles);
trainIndices = indices(1:numTrainFiles);
valIndices = indices(numTrainFiles+1:end);

% Create training and validation datastores
trainingData = subset(ds, trainIndices);
validationData = subset(ds, valIndices);

fprintf('Training images: %d\n', numTrainFiles);
fprintf('Validation images: %d\n', numValFiles);

%% Define Segmentation Network Architecture
% Create a simple U-Net style architecture for segmentation

% Define input size
inputSize = [256 256 3];  % RGB images of size 256x256

% Network layers for segmentation
segLayers = [
    % Input layer
    imageInputLayer(inputSize)
    
    % Encoder section (downsampling)
    convolution2dLayer(3, 32, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    
    convolution2dLayer(3, 64, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    
    % Bridge
    convolution2dLayer(3, 128, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    
    % Decoder section (upsampling)
    transposedConv2dLayer(4, 64, 'Stride', 2, 'Cropping', 'same')
    convolution2dLayer(3, 64, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    
    transposedConv2dLayer(4, 32, 'Stride', 2, 'Cropping', 'same')
    convolution2dLayer(3, 32, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    
    % Output classification layer
    convolution2dLayer(1, 2, 'Padding', 'same')  % 2 classes: background and flower
    softmaxLayer
    pixelClassificationLayer];

%% Training options
% Define training options for semantic segmentation
options = trainingOptions('sgdm', ...
    'InitialLearnRate', 0.001, ...
    'MaxEpochs', 15, ...
    'MiniBatchSize', 8, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', validationData, ...
    'ValidationFrequency', 10, ...
    'Verbose', true, ...
    'Plots', 'training-progress', ...
    'ExecutionEnvironment', 'auto');

%% Train the network
fprintf('Training the segmentation network...\n');
net = trainNetwork(trainingData, segLayers, options);
fprintf('Training completed successfully.\n');

%% Evaluate the network
% Perform semantic segmentation on a test image
testImage = readimage(imds, valIndices(1));
segResult = semanticseg(testImage, net);

% Calculate dice coefficient for validation set
diceResults = zeros(1, numValFiles);
for i = 1:numValFiles
    idx = valIndices(i);
    img = readimage(imds, idx);
    actualLabel = readimage(pxds, idx);
    predictedLabel = semanticseg(img, net);
    diceResults(i) = dicePixelClassificationAccuracy(actualLabel, predictedLabel);
end

fprintf('Mean Dice Coefficient: %.4f\n', mean(diceResults));

% Display segmentation result for a test image
figure;
subplot(1,3,1); imshow(testImage);
title('Test Image');
subplot(1,3,2); imshow(label2rgb(readimage(pxds, valIndices(1))));
title('Ground Truth');
subplot(1,3,3); imshow(label2rgb(segResult));
title('Predicted Segmentation');

%% Save the network
save('segmentnet.mat', 'net');
fprintf('Network saved as "segmentnet.mat"\n');

%% Helper function to process label images
function labelImage = processLabelImage(filename, labelIDs)
    % Read label image
    I = imread(filename);
    
    % Convert to single channel if needed
    if size(I,3) > 1
        I = I(:,:,1);  % Take first channel if multi-channel
    end
    
    % Create output label image
    labelImage = zeros(size(I), 'like', I);
    
    % Map the values:
    % 0 = background
    % 1 = flower
    % (values 2, 3, 4 are mapped to background)
    
    % Set flower pixels (value 1)
    labelImage(I == 1) = labelIDs(2);  % flower
    
    % All other values (0, 2, 3, 4) become background
    labelImage(I ~= 1) = labelIDs(1);  % background
    
    % Convert to categorical
    labelImage = categorical(labelImage, labelIDs, ["background", "flower"]);
end

%% Helper function to calculate Dice coefficient
function dice = dicePixelClassificationAccuracy(groundTruth, prediction)
    % Convert to numeric if categorical
    if iscategorical(groundTruth)
        groundTruth = double(groundTruth) - 1;
    end
    if iscategorical(prediction)
        prediction = double(prediction) - 1;
    end
    
    % Calculate Dice coefficient for the flower class (class 1)
    intersection = sum(sum(groundTruth == 1 & prediction == 1));
    flowerPixelsGT = sum(sum(groundTruth == 1));
    flowerPixelsPred = sum(sum(prediction == 1));
    
    % Avoid division by zero
    if (flowerPixelsGT + flowerPixelsPred) == 0
        dice = 1;  % Both are empty, perfect match
    else
        dice = 2 * intersection / (flowerPixelsGT + flowerPixelsPred);
    end
end