import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
import dgl
import torch as th

def create_folder(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"Folder '{folder_path}' constructed!")
    else:
        print(f"Folder '{folder_path}' exist! ")


def mark_top_k_similar(Sim, K):
    marked_matrix = np.zeros_like(Sim)
    for i in range(Sim.shape[0]):
        row_values = Sim[i, :]
        top_k_indices = np.argsort(row_values)[-K:]
        marked_matrix[i, top_k_indices] = 1

    return marked_matrix


def normalize(mx):
    """Row-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def ConstructADJ(dir, K):
    SimDr = np.genfromtxt(dir+'/raw/drug_drug.csv', delimiter=',')
    SimD = np.genfromtxt(dir+'/raw/disease_disease.csv', delimiter=',')
    AdjDD = np.genfromtxt(dir+'/raw/drug_disease.csv', delimiter=',')

    SDr = mark_top_k_similar(SimDr, K)
    SD = mark_top_k_similar(SimD, K)
    rol1 = np.concatenate((SDr, AdjDD), axis=1)
    rol2 = np.concatenate((AdjDD.T, SD), axis=1)
    AdjM = np.concatenate((rol1, rol2), axis=0)

    return AdjM, AdjDD


def generate_negative_edges(edges, g, g_AUA, neg_samples_df, dataset_type='train', seed=42):
    end_neg_edges = []

    if dataset_type in ['val', 'test']:
        random.seed(seed)
        np.random.seed(seed)

    for u, a in edges:
        neg_from_csv = neg_samples_df[neg_samples_df["drug"] == u]

        if not neg_from_csv.empty:
            neg_a = random.choice(neg_from_csv["disease"].tolist())
        else:
            neg_edges = list(
                set(g_AUA.out_edges(a)[1].tolist()) -
                set(g.out_edges(u, etype='drug-disease')[1].tolist())
            )
            if neg_edges:
                neg_a = random.choice(neg_edges)
            else:
                neg_a = None

        if neg_a is not None:
            end_neg_edges.append([u, neg_a])

    return np.array(val_neg_edges)


dataset='B-dataset'

K = 3
K_Folds=5
task=str(K_Folds)+'CV'
seed=283
balance=True
balance_radio=3
random.seed(seed)
random_seed = [random.randint(0, 1000) for _ in range(5)]



data_dir = './dataset/'+dataset
load_path = Path(data_dir)



adjM, adjDD = ConstructADJ(data_dir, K)
type_mask = np.array([0] * adjDD.shape[0] + [1] * adjDD.shape[1])
DD_edges = np.nonzero(adjDD)
DD_edges = np.transpose(DD_edges)

all_pos_nums = DD_edges.shape[0]
pidx = np.arange(all_pos_nums)
np.random.shuffle(pidx)


n_t = all_pos_nums // K_Folds
for nCV in range(1):
    if balance is True:
        n_train_pos = n_train_neg = n_t * (K_Folds - 1)
        n_test_neg = n_t
    else:
        n_train_pos = n_t * (K_Folds - 1)
        n_train_neg = n_train_pos * balance_radio
        n_test_neg = n_t * balance_radio

    for i in range(0, K_Folds):
        folder_path = data_dir +'/'+ task + '/Fold_' + str(i)
        create_folder(folder_path)
        if i == K_Folds-1:
            test_idx = pidx[4*(n_t):]
            train_idx = pidx[:4*(n_t)]
        else:
            train_idx = np.concatenate((pidx[:n_t * i], pidx[n_t * (i + 1):]))
            test_idx = pidx[i * (n_t):(i + 1) * n_t]
        train_val_idx = np.sort(np.concatenate((train_idx, test_idx)))

        train_val_test_idx = {
            'train_idx': train_idx,
            'val_idx':test_idx,
            'test_idx': test_idx
        }
        np.savez(folder_path+"/train_test_idx.npz", **train_val_test_idx)

        ntypes = ['drug', 'disease']
        ntype_ids = {'drug': 0, 'disease': 1}
        num_nodes_dict = {ntype: (type_mask == ntype_ids[ntype]).sum() for ntype in ntypes}

        # g_train, g_test
        data_dict_train = {
            ('drug', 'drug-drug', 'drug'): adjM[type_mask == ntype_ids['drug']][:,type_mask == ntype_ids['drug']].nonzero(),
            ('drug', 'drug-disease', 'disease'): (DD_edges[train_idx][:, 0], DD_edges[train_idx][:, 1]),
            ('disease', 'disease-drug', 'drug'): (DD_edges[train_idx][:, 1], DD_edges[train_idx][:, 0]),
        }

        data_dict_val = {
            ('drug', 'drug-drug', 'drug'):adjM[type_mask == ntype_ids['drug']][:,
                                           type_mask == ntype_ids['drug']].nonzero(),
            ('drug', 'drug-disease', 'disease'):(DD_edges[train_val_idx][:, 0], DD_edges[train_val_idx][:, 1]),
            ('disease', 'disease-drug', 'drug'): (DD_edges[train_val_idx][:, 1], DD_edges[train_val_idx][:, 0]),
        }
        data_dict_test = {
            ('drug', 'drug-drug', 'drug'): adjM[type_mask == ntype_ids['drug']][:,type_mask == ntype_ids['drug']].nonzero(),
            ('drug', 'drug-disease', 'disease'): (DD_edges[:, 0], DD_edges[:, 1]),
            ('disease', 'disease-drug', 'drug'): (DD_edges[:, 1], DD_edges[:, 0]),
        }

        g_train = dgl.heterograph(data_dict_train, num_nodes_dict, idtype=th.int64)
        g_val = dgl.heterograph(data_dict_val, num_nodes_dict, idtype=th.int64)
        g_test = dgl.heterograph(data_dict_test, num_nodes_dict, idtype=th.int64)

        neg_df = pd.read_csv(data_dir+"/NegativeSamples.csv")
        train_neg_df, temp_neg_df = train_test_split(neg_df, test_size=0.3, random_state=42)
        val_neg_df, test_neg_df = train_test_split(temp_neg_df, test_size=0.5, random_state=42)

        g_val_AUA = dgl.metapath_reachable_graph(g_val, ['disease-drug', 'drug-disease'])
        g_test_AUA = dgl.metapath_reachable_graph(g_test, ['disease-drug', 'drug-disease'])

        val_neg_edges = generate_negative_edges(DD_edges, g_val, g_val_AUA, val_neg_df, dataset_type='val')
        test_neg_edges = generate_negative_edges(DD_edges, g_test, g_test_AUA, test_neg_df, dataset_type='test')

        # save graphs and hard negative pairs
        save_path = load_path
        dgl.save_graphs(folder_path+'/graph.bin', [g_train, g_val, g_test])
        np.save(folder_path+'/val_neg_drug_disease.npy', val_neg_edges)
        np.save(folder_path+'/test_neg_drug_disease.npy', test_neg_edges)

