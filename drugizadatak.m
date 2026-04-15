clc; clear; close all; 
  
%% 1. Ucitavanje fajla 
fid = fopen('reviews.txt','r'); 
C = textscan(fid,'%s','Delimiter','\n'); 
fclose(fid); 
reviews = C{1}; 
N = length(reviews); 
  
%% 2. Lista pozitivnih i negativnih rijeci 
positiveWords = {'good','excellent','fantastic','love','great','happy','recommend','awesome','perfect'}; 
negativeWords = {'bad','poor','terrible','hate','awful','worst','disappointed'}; 
  
%% 3. Kreiranje ulaznih podataka 
X = zeros(2,N); % 2 ulaza: broj pozitivnih i negativnih rijeci 
Y = zeros(1,N); % ciljni izlaz: 0=negativno, 1=pozitivno   
for i = 1:N 
    text = lower(reviews{i}); 
    words = split(text); 
    posCount = sum(ismember(words,positiveWords)); 
    negCount = sum(ismember(words,negativeWords)); 
    X(:,i) = [posCount; negCount];      
    % Pravilo za cilj 
    if posCount > negCount 
        Y(i) = 1; 
    else 
        Y(i) = 0; 
    end 
end 
  
%% 4. Kreiranje i trening MLP 
net = feedforwardnet(5); % skriveni sloj sa 5 neurona 
net.trainParam.epochs = 500; 
net = train(net,X,Y); 
  
%% 5. Predikcija 
Y_pred = net(X); 
Y_class = double(Y_pred > 0.5);   
%% 6. Tacnost 
accuracy = sum(Y_class == Y)/N * 100; 
fprintf('Tacnost MLP: %.2f %%\n', accuracy); 
%% 7. Graf predikcija vs stvarno stanje 
figure; 
stem(1:N,Y,'k','LineWidth',2); hold on; 
stem(1:N,Y_class,'g--','LineWidth',1.5); 
xlabel('Recenzija'); ylabel('Klasa (0=neg,1=poz)'); 
title('Stvarno stanje vs predikcija MLP'); 
legend('Stvarna klasa','Predikcija MLP'); 
grid on; 