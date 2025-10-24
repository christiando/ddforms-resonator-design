clear
close all
clc

%% Load data

outputs = readtable('data\Parameterstudy_1538_points\Outputs.csv');

nData = height(outputs);
nVars = width(outputs);
nMod = max(cellfun(@(x) str2num(x(2)),outputs.Properties.VariableNames));
nVarsPerMod = nVars/nMod;
nModData = nData*nMod;

deformTable = outputs(:,contains(outputs.Properties.VariableNames,'_U'));
nDeform = width(deformTable);
nDeformPerMod = nDeform/nMod;

reactFTable = outputs(:,contains(outputs.Properties.VariableNames,'_RF'));
nReactF = width(reactFTable);
nReactFPerMod = nReactF/nMod;

%% 'Stack' data for different modes

deformStack = [];
reactFStack = [];

for iMod = 1:nMod
    
    deformI = deformTable{:,nDeformPerMod*(iMod-1)+1:nDeformPerMod*iMod};
    reactFI = reactFTable{:,nReactFPerMod*(iMod-1)+1:nReactFPerMod*iMod};
    
%     signVector = sign(deformI(:,22)); % Why does this help???
    signVector = sign(randn(size(deformI,1),1));

    deformI = deformI./sqrt(sum(deformI.^2,2)).*signVector;
    deformPerMode{iMod} = deformI;
    deformStack =[deformStack;deformI]; 

    reactFI = reactFI./sqrt(sum(reactFI.^2,2)).*signVector;
    reactFPerMode{iMod} = reactFI;
    reactFStack = [reactFStack;reactFI];
    
end

% %% Approach 1: 'symmetric K-means' (in the original space)
% 
% % 'Symmetrize' data to avoid problems with orientation
% deformStackSym = [deformStack;-deformStack];
% 
% % Clustering on 'symmetrized' data set
% silhouettes = evalclusters(deformStackSym,'kmeans','silhouette','Distance','cosine','KList',[12:2:12]);
% 
% % Check clustering quality
% figure
% plot(silhouettes)
% 
% % Check clustering symmmetry
% nClu = silhouettes.OptimalK;
% cluDeformCent = grpstats(deformStackSym,silhouettes.OptimalY);
% cluDeformCent = cluDeformCent./sqrt(sum(cluDeformCent.^2,2));
% cluDeformSimil = cluDeformCent*cluDeformCent';
% 
% figure
% imagesc(cluDeformSimil)
% colorbar
% 
% % Match opposite clusters
% cluDeformMatchTol = 1e-6;
% cluDeformMatch = (cluDeformSimil > -1-cluDeformMatchTol & cluDeformSimil < -1+cluDeformMatchTol);
% if any(sum(cluDeformMatch)~=1)
%     error('Clusters not matching within tolerance!');
% end
% 
% cluRem = 1:nClu;
% cluMap = [];
% 
% while ~isempty(cluRem)
%     cluMap = [cluMap; [cluRem(1),find(cluDeformMatch(cluRem(1),:))]];
%     cluRem(cluRem==cluMap(end,1)|cluRem==cluMap(end,2)) = [];
% end
% 
% % Merge and relabel the clusters
% nClu = size(cluMap,1);
% [cluInds,~] = find(silhouettes.OptimalY(1:nModData)'==cluMap(:,1)|silhouettes.OptimalY(1:nModData)'==cluMap(:,2));
% 
% % signVector = sign(any((silhouettes.OptimalY(1:nModData)'==cluMap(:,1)))-0.5)';
% % deformStack = deformStack.*signVector;
% % reactFStack = reactFStack.*signVector;
% % 
% % % Recompute cluster statistics
% % cluDeformCent = grpstats(deformStack,cluInds);
% % cluDeformCent = cluDeformCent./sqrt(sum(cluDeformCent.^2,2));
% % cluReactFCent = grpstats(reactFStack,cluInds);
% % cluReactFCent = cluReactFCent./sqrt(sum(cluReactFCent.^2,2));

%% Approach 2: Spectral clustering with squared inner product as similarity function

% Spectral clustering
nClu = 7;%6;
cluInds = spectralcluster((deformStack*deformStack').^2,nClu,'Distance','precomputed');

%% Reflect data to consistent orientation, compute cluster statistics

% Reflect data to consistent orientation
signVector = zeros(nModData,1);
for iClu = 1:nClu
    cluDeformI = deformStack(cluInds==iClu,:);
    [~,~,cluDeformICent] = svds(cluDeformI,1);
    signVector(cluInds==iClu) = sign(cluDeformI*cluDeformICent);
end

deformStack = deformStack.*signVector;
reactFStack = reactFStack.*signVector;

% Compute cluster statistics
cluDeformCent = grpstats(deformStack,cluInds);
cluDeformCent = cluDeformCent./sqrt(sum(cluDeformCent.^2,2));
cluReactFCent = grpstats(reactFStack,cluInds);
cluReactFCent = cluReactFCent./sqrt(sum(cluReactFCent.^2,2));

%% Perform PCA

% Linear version: k(x,y) = x'*y
[pcaCoeff,pcaScore] = pca(deformStack);

% % Nonlinear kernel version: k(x,y) = (x'*y)^2
% kernMat = (deformStack*deformStack').^2;
% kernMat = kernMat - mean(kernMat,1) - mean(kernMat,2) + mean(kernMat,'all');
% [kernEigVec,kernEigVal] = eigs(kernMat,[],nDeformPerMod);
% kpcaScore = kernEigVec*sqrt(kernEigVal);

%% Visualize the data and clustering

figure
hold on
scatter3(pcaScore(:,1),pcaScore(:,2),pcaScore(:,3),10,cluInds)
axis([-1 1 -1 1 -1 1])
caxis manual
caxis([min(cluInds) max(cluInds)]);
colorbar
view(3)

figure
for iMod = 1:nMod
    
    subplot(floor(sqrt(nMod)),ceil(nMod/floor(sqrt(nMod))),iMod)
    scatter3(pcaScore(nData*(iMod-1)+1:nData*iMod,1),pcaScore(nData*(iMod-1)+1:nData*iMod,2),pcaScore(nData*(iMod-1)+1:nData*iMod,3),10,cluInds(nData*(iMod-1)+1:nData*iMod))
    axis([-1 1 -1 1 -1 1])
    caxis manual
    caxis([min(cluInds) max(cluInds)]);
    colorbar

end

%% Plot mode shapes

% 'Dirty' reconstruction -> should put this info also in a table
inputs = readtable('data\Parameterstudy_1538_points\Inputs.csv');
cPtLoc = [zeros(nData,1),inputs.M_V9,zeros(nData,1),zeros(nData,1),inputs.M_V9,inputs.FD1,... %CP1,CP2
          inputs.M_H2+inputs.M_H3,inputs.M_V9,zeros(nData,1),inputs.M_H2+inputs.M_H3,inputs.M_V9,inputs.FD1,... %CP3,CP4
          inputs.M_H1+inputs.M_H2+inputs.M_H3,inputs.M_V9-inputs.M_V7-inputs.M_V8,zeros(nData,1),inputs.M_H1+inputs.M_H2+inputs.M_H3,inputs.M_V9-inputs.M_V7-inputs.M_V8,inputs.FD1,... %CP5,CP6
          inputs.M_H1+inputs.M_H2+inputs.M_H3,inputs.M_V9+inputs.M_V10-inputs.M_V7-inputs.M_V8,zeros(nData,1),inputs.M_H1+inputs.M_H2+inputs.M_H3,inputs.M_V9+inputs.M_V10-inputs.M_V7-inputs.M_V8,inputs.FD1]; %CP7,CP8
avgCPtLoc = mean(cPtLoc,1);

deformCPtLoc = avgCPtLoc + 3*cluDeformCent;

avgCPtLocStack = reshape(avgCPtLoc,3,length(avgCPtLoc)/3)';

figure
for iClu = 1:nClu
    
    deformCPtLocStack = reshape(deformCPtLoc(iClu,:),3,length(deformCPtLoc(iClu,:))/3)';
    
    subplot(floor(sqrt(nClu)),ceil(nClu/floor(sqrt(nClu))),iClu)
    hold on
    
    plot3(avgCPtLocStack([1 2 4 3 1],1),avgCPtLocStack([1 2 4 3 1],2),avgCPtLocStack([1 2 4 3 1],3),'bo-')
    plot3(avgCPtLocStack([5 6 8 7 5],1),avgCPtLocStack([5 6 8 7 5],2),avgCPtLocStack([5 6 8 7 5],3),'bo-')

    plot3(deformCPtLocStack([1 2 4 3 1],1),deformCPtLocStack([1 2 4 3 1],2),deformCPtLocStack([1 2 4 3 1],3),'ro-')
    plot3(deformCPtLocStack([5 6 8 7 5],1),deformCPtLocStack([5 6 8 7 5],2),deformCPtLocStack([5 6 8 7 5],3),'ro-')
    
    plot3([0 5*cluReactFCent(iClu,1)],[0 5*cluReactFCent(iClu,2)],[0 5*cluReactFCent(iClu,3)],'go-')
    
    view(3)

end

