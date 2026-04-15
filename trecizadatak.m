clc; clear; close all; 
 
%% 1. Parametri 
numImages = 200; 
imgSize = 20; 
 
%% 2. Generisanje RGB slika sa tankim linijama 
X = zeros(imgSize,imgSize,3,numImages); 
Y = categorical(zeros(numImages,1)); 
 
for i = 1:numImages 
    img = zeros(imgSize,imgSize,3); 
     
    if mod(i,2) == 0 
        % Horizontalna linija – PLAVA 
        img(10,:,3) = 1;          % B kanal 
        Y(i) = categorical(1);    % Klasa 1 
    else 
        % Vertikalna linija – CRVENA 
        img(:,10,1) = 1;          % R kanal 
        Y(i) = categorical(0);    % Klasa 0 
    end 
     
    % Blagi šum (realističniji ulaz) 
    %img = img + 0.05*randn(size(img)); 
    %img = max(min(img,1),0); 
     
    X(:,:,:,i) = img; 
end 
 
%% 3. Podjela na trening i test skup 
idx = randperm(numImages); 
trainIdx = idx(1:150); 
testIdx  = idx(151:end); 
 
XTrain = X(:,:,:,trainIdx); 
YTrain = Y(trainIdx); 
 
XTest  = X(:,:,:,testIdx); 
YTest  = Y(testIdx); 
 
%% 4. CNN arhitektura 
layers = [ 
    imageInputLayer([imgSize imgSize 3]) 
 
    convolution2dLayer(3,8,'Padding','same') 
    reluLayer 
 
    maxPooling2dLayer(2,'Stride',2) 
 
    convolution2dLayer(3,16,'Padding','same') 
    reluLayer 
 
    fullyConnectedLayer(2) 
    softmaxLayer 
    classificationLayer 
]; 
 
%% 5. Opcije treninga 
options = trainingOptions('adam', ... 
    'MaxEpochs',10, ... 
    'MiniBatchSize',16, ... 
    'Verbose',false); 
 
%% 6. Treniranje mreže 
net = trainNetwork(XTrain,YTrain,layers,options); 
 
%% 7. Testiranje 
YPred = classify(net,XTest); 
accuracy = sum(YPred == YTest)/numel(YTest)*100; 
 
fprintf('Tačnost CNN-a: %.2f %%\n', accuracy); 
 
%% 8. Vizualizacija test slika i predikcije 
figure; 
for i = 1:6 
    subplot(2,3,i); 
    imshow(XTest(:,:,:,i)); 
    title(['Predikcija: ' char(YPred(i))]); 
end 