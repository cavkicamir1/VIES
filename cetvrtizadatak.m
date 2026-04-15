%% CNN za prepoznavanje geometrijskih oblika i prikaz predikcija 
clc; clear; close all; 
 
%% Folder dataset-a 
datasetFolder = fullfile(pwd, 'Shapes_Dataset'); 
 
% Učitavanje slika 
imds = imageDatastore(datasetFolder,'IncludeSubfolders',true,'LabelSource','foldernames'); 
 
% Promjena veličine slika na 64x64 
inputSize = [64 64 3]; 
imds.ReadFcn = @(x) imresize(imread(x), inputSize(1:2)); 
 
% Podjela na trening i test skup 
[imdsTrain, imdsTest] = splitEachLabel(imds, 0.8, 'randomized'); 
 
%% CNN arhitektura 
layers = [ 
    imageInputLayer(inputSize) 
 
    convolution2dLayer(3,8,'Padding','same') 
    batchNormalizationLayer 
    reluLayer 
    maxPooling2dLayer(2,'Stride',2) 
 
    convolution2dLayer(3,16,'Padding','same') 
    batchNormalizationLayer 
    reluLayer 
    maxPooling2dLayer(2,'Stride',2) 
 
    convolution2dLayer(3,32,'Padding','same') 
    batchNormalizationLayer 
    reluLayer 
 
    fullyConnectedLayer(numel(unique(imds.Labels))) 
    softmaxLayer 
    classificationLayer]; 
 
%% Opcije treniranja 
options = trainingOptions('adam', ... 
    'MaxEpochs',5, ... % povećati po potrebi 
    'MiniBatchSize',64, ... 
    'Shuffle','every-epoch', ... 
    'ValidationData',imdsTest, ... 
    'ValidationFrequency',30, ... 
    'Verbose',false, ... 
    'Plots','training-progress'); 
 
%% Treniranje mreže 
net = trainNetwork(imdsTrain, layers, options); 
 
%% Testiranje i tačnost 
YPred = classify(net, imdsTest); 
YTest = imdsTest.Labels; 
accuracy = sum(YPred == YTest)/numel(YTest); 
disp(['Tačnost na test skupu: ', num2str(accuracy*100), '%']); 
 
%% Prikaz nasumičnih 8 predikcija 
numExamples = 8; 
idx = randperm(numel(imdsTest.Files), numExamples); 
 
figure('Name','Predikcije CNN mreže'); 
for i = 1:numExamples 
    img = readimage(imdsTest, idx(i)); 
    subplot(2,4,i); 
    imshow(img); 
    title({['Pred: ', char(YPred(idx(i)))], ['Stvarno: ', char(YTest(idx(i)))]}, ... 
        'FontSize',10); 
end 
sgtitle('Nasumične predikcije CNN mreže');