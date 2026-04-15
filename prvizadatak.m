clc; clear; close all; 
%
% 1. Učitavanje teksta 
fid = fopen('sentences.txt','r'); 
C = textscan(fid,'%s','Delimiter','\n'); 
fclose(fid); 
sentences = C{1}; 
 
% 2. Ekstrakcija riječi 
allWords = []; 
for i = 1:length(sentences) 
    words = split(lower(sentences{i})); 
    allWords = [allWords; words]; 
end 
 
uniqueWords = unique(allWords); 
numWords = length(uniqueWords); 
 
% 3. Mapiranje riječi u indekse 
word2idx = containers.Map(uniqueWords,1:numWords); 
idx2word = uniqueWords; 
 
% 4. Kreiranje ulaza i izlaza 
% Ulaz: [student uci] → Izlaz: oblast 
X = []; 
Y = []; 
 
for i = 1:length(sentences) 
    words = split(lower(sentences{i})); 
    inputVec = zeros(numWords,1); 
    inputVec(word2idx(words{1})) = 1; 
    inputVec(word2idx(words{2})) = 1; 
     
    outputVec = zeros(numWords,1); 
    outputVec(word2idx(words{3})) = 1; 
     
    X = [X inputVec]; 
    Y = [Y outputVec]; 
end 
 
% 5. Neuronska mreža 
net = feedforwardnet(15); 
net.trainParam.epochs = 500; 
net = train(net,X,Y); 
 
% 6. Predikcija nove rečenice 
testInput = zeros(numWords,1); 
testInput(word2idx('student')) = 1; 
testInput(word2idx('uci')) = 1; 
 
prediction = net(testInput); 
[~,idx] = max(prediction); 
 
fprintf('Predložena nova rečenica:\n'); 
fprintf('student uci %s\n', idx2word{idx});