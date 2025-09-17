import json
import pandas as pd

dataset = 'B-dataset'
data_dir = './dataset/RAW/' + dataset
with open('./dataset/dataset_dict.json', 'r') as f:
    dict = json.load(f)

nums_Drug = dict[dataset]['Drug']
nums_Protein = dict[dataset]['Protein']
nums_Disease = dict[dataset]['Disease']

DrD_Pairs = pd.read_csv(data_dir + '/AssociationNumber_DrugDisease.csv')
DrP_Pairs = pd.read_csv(data_dir + '/AssociationNumber_DrugProtein.csv')
DP_Pairs = pd.read_csv(data_dir + '/AssociationNumber_ProteinDisease.csv')

SIM_ESM_ProteinDF = pd.read_csv(data_dir + '/SIM_ESM_Protein.csv', header=None)
DiseaseDF = pd.read_csv(data_dir + '/DiseaseFeature.csv', header=None, index_col=0)
DiseaseDF = DiseaseDF.reset_index(drop=True)
DiseaseDF.index.name = 'disease'
Drug_mol2vecDF = pd.read_csv(data_dir + '/Drug_mol2vec.csv', header=None, index_col=0)
Drug_mol2vecDF.index.name = 'drug'

clusterProteinDF = pd.read_csv(data_dir + '/clusteredProtein.csv')
clusterDrugDF = pd.read_csv(data_dir + '/clusteredDrug.csv')
clusterDiseaseDF = pd.read_csv(data_dir + '/clusteredDisease.csv')

nums_ClusterProtein = len(clusterProteinDF['cluster'].unique())
nums_ClusterDisease = len(clusterDiseaseDF['cluster'].unique())
nums_ClusterDrug = len(clusterDrugDF['cluster'].unique())

merged_DrPDF = pd.merge(clusterProteinDF, DrP_Pairs[['drug', 'protein']], on='protein', how='left')
merged_DPDF = pd.merge(clusterProteinDF, DP_Pairs[['disease', 'protein']], on='protein', how='left')

merged_CluterDF = pd.merge(merged_DrPDF[['cluster', 'drug']], merged_DPDF[['cluster', 'disease']], on='cluster',
                           how='left')
merged_CluterDF = merged_CluterDF[['drug', 'disease', 'cluster']]
merged_CluterDF = merged_CluterDF.drop_duplicates(keep='last')
sort_CluterDF = merged_CluterDF.sort_values(['drug', 'cluster', 'disease'])

DrugCluster_dict = {}
for i in range(nums_Drug):
    DrugDF = sort_CluterDF[sort_CluterDF['drug'] == i]
    # print(DrugDF)
    clusterindex_dict = {}
    if i not in DrugCluster_dict:
        cluster_list = DrugDF['cluster'].drop_duplicates().tolist()
        for j in cluster_list:
            if j not in clusterindex_dict:
                disease_list = DrugDF[DrugDF['cluster'] == j]['disease'].tolist()
                clusterindex_dict.update({j: disease_list})
    DrugCluster_dict[i] = clusterindex_dict
# print(DrugCluster_dict)


DrugC = pd.merge(clusterDrugDF, DrD_Pairs, on='drug', how='left')
DrugC = DrugC[['cluster', 'drug', 'disease']]
DrugC.columns = ['drug_cluster', 'drug', 'disease']

DiseaseC = pd.merge(clusterDiseaseDF, DrD_Pairs, on='disease', how='left')
DiseaseC = DiseaseC[['cluster', 'drug', 'disease']]
DiseaseC.columns = ['disease_cluster', 'drug', 'disease']

DrugDiseaseNegativeDF = pd.DataFrame()
for i in range(nums_ClusterDrug):
    DrugC_DFlist = DrugC[DrugC['drug_cluster'] == i]['drug']
    DrugC_list = DrugC_DFlist.drop_duplicates(keep='last').tolist()
    for index, j in enumerate(DrugC_list):
        Drug_DNegativeDF = pd.DataFrame()
        KnownDiseaseDF = DrD_Pairs[DrD_Pairs['drug'] == j]['disease']
        drugs_Dset = set()
        for key, value in DrugCluster_dict[j].items():
            drugs_Dset.update(value)
        DrugSetDiseaseDF = pd.DataFrame()
        DrugSetDisease_dict = {'disease': list(drugs_Dset)}
        for k in drugs_Dset:
            DrugSetDiseaseDF = pd.DataFrame(DrugSetDisease_dict)
        if DrugSetDiseaseDF.empty:
            pass
        else:
            # clusterDiseaseDF
            DrugsDiseaseClusterDF = DiseaseC[DiseaseC['drug'] == j].drop('drug', axis=1)
            DrugDiseaseCmergedDF = pd.merge(DrugSetDiseaseDF, clusterDiseaseDF, on='disease', how='left')
            DrugDiseasemergedDF = pd.merge(KnownDiseaseDF, DrugDiseaseCmergedDF, on='disease', how='left')
            category_counts = DrugDiseasemergedDF['cluster'].value_counts().reset_index()
            NagativeClusterList = category_counts['cluster'].tolist()
            NagativeClusterList = [int(item) for item in NagativeClusterList]

            for l in NagativeClusterList:
                DrugDiseaseCmergedDF = DrugDiseaseCmergedDF[DrugDiseaseCmergedDF['cluster'] != l]
            DrugDiseaseCmergedDF = DrugDiseaseCmergedDF.reset_index(drop=True)
            DrugDiseaseCmergedDF = DrugDiseaseCmergedDF.dropna()

            Drug_DNegativeDF['drug'] = [j] * len(DrugDiseaseCmergedDF)
            Drug_DNegativeDF['disease'] = DrugDiseaseCmergedDF['disease']

            Drug_DNegativeDF = Drug_DNegativeDF.dropna()

            Drug_DNegativeDF['drug'] = Drug_DNegativeDF['drug'].astype(int)
            Drug_DNegativeDF['disease'] = Drug_DNegativeDF['disease'].astype(int)

            DrugDiseaseNegativeDF = pd.concat([DrugDiseaseNegativeDF, Drug_DNegativeDF], ignore_index=True)

        if index % 50 == 0:
            DrugDiseaseNegativeDF.to_csv(data_dir + '/NegativeSamples.csv', index=False)
            print(f'DataFrame saved to output.csv at iteration {index}')

DrugList = DrugDiseaseNegativeDF['drug'].unique()
Drug_allList = list(range(0, nums_Drug))
Drug_filteredList = [num for num in Drug_allList if num not in DrugList]
clusterDiseaseList = list(range(0, nums_ClusterDisease))
UnKownAssociation = pd.read_csv(data_dir + './UnknowDrugDisease.csv')
Drug_filteredDF = UnKownAssociation[UnKownAssociation['drug'].isin(Drug_filteredList)]
Drug_FiltercatDF = pd.merge(Drug_filteredDF, clusterDiseaseDF, on='disease', how='left')
DrugFiltersNegDF = pd.DataFrame()

for i in Drug_filteredList:
    DrugTheNegDF = pd.DataFrame()
    DrugTheDF = Drug_FiltercatDF[Drug_FiltercatDF['drug'] == i]
    DrugThediseaseDF = DrugTheDF.loc[DrugTheDF['cluster'].isin(clusterDiseaseList), 'disease']
    DrugThediseaseDF = DrugThediseaseDF.sample(n=5 * nums_ClusterDisease, random_state=42)
    DrugTheNegDF['drug'] = [i] * 5 * nums_ClusterDisease

    DrugTheNegDF['disease'] = DrugThediseaseDF.reset_index(drop=True)
    DrugFiltersNegDF = pd.concat([DrugFiltersNegDF, DrugTheNegDF], ignore_index=True)


DrugDiseaseNegativeDF = pd.concat([DrugDiseaseNegativeDF, DrugFiltersNegDF], ignore_index=True)
DrugDiseaseNegativeDF.to_csv(data_dir + '/NegativeSamples.csv', index=False)
print(f'dataset = {dataset} ,NegativeSamples Finished!')


