import os
import pickle

import dgl
import numpy as np
from model.MECCH import MECCH, khopMECCH

from model.modules import LinkPrediction_minibatch
from utils import metapath2str, get_metapath_g, get_khop_g, load_data_folds
from experiment.lp import link_prediction_Foldminibatch


def main_lp(args,task):
    test_auroc_list = []
    test_ap_list = []

    for fold in range(args.K_Folds):
        print('-' * 40+'Folds = {:3d}'.format(fold)+'-' * 40)
        # load data
        data_dir = './Hdata/' + str(args.dataset) +'/'+ task+'/Fold_' + str(fold)
        (g_train, g_test), in_dim_dict, (train_eid_dict, test_eid_dict), test_neg_uv = load_data_folds(data_dir)

        # create model + model-specific preprocessing
        if args.model == 'MECCH':
            if args.ablation:
                # Note: here we assume there is only one edge type between users and items
                train_eid_dict = {(g_train.to_canonical_etype(k)[0], '1-hop', g_train.to_canonical_etype(k)[2]): v for
                                  k, v in train_eid_dict.items()}
                test_eid_dict = {(g_test.to_canonical_etype(k)[0], '1-hop', g_test.to_canonical_etype(k)[2]): v for k, v
                                 in test_eid_dict.items()}
                target_etype = list(train_eid_dict.keys())[0]

                g_train = get_khop_g(g_train, args)
                g_test = get_khop_g(g_test, args)
                model = khopMECCH(
                    g_train,
                    in_dim_dict,
                    args.hidden_dim,
                    args.hidden_dim,
                    args.n_layers,
                    dropout=args.dropout,
                    residual=args.residual,
                    layer_norm=args.layer_norm
                )
            else:
                train_eid_dict = {metapath2str([g_train.to_canonical_etype(k)]): v for k, v in train_eid_dict.items()}
                test_eid_dict = {metapath2str([g_test.to_canonical_etype(k)]): v for k, v in test_eid_dict.items()}
                target_etype = list(train_eid_dict.keys())[0]

                # cache metapath_g
                load_path = data_dir+'/metapath_g-max_mp={}'.format(args.max_mp_length)
                if os.path.exists(load_path):
                    g_list, _ = dgl.load_graphs(load_path + '/graph.bin')
                    g_train, g_test = g_list
                    with open(load_path + '/selected_metapaths.pkl', 'rb') as in_file:
                        selected_metapaths = pickle.load(in_file)
                else:
                    os.makedirs(load_path)
                    g_train, _ = get_metapath_g(g_train, args)
                    g_test, selected_metapaths = get_metapath_g(g_test, args)
                    dgl.save_graphs(load_path+'/graph.bin', [g_train, g_test])
                    with open(load_path+'/selected_metapaths.pkl', 'wb') as out_file:
                        pickle.dump(selected_metapaths, out_file)

                n_heads_list = [args.n_heads] * args.n_layers
                model = MECCH(
                    g_train,
                    selected_metapaths,
                    in_dim_dict,
                    args.hidden_dim,
                    args.hidden_dim,
                    args.n_layers,
                    n_heads_list,
                    dropout=args.dropout,
                    context_encoder=args.context_encoder,
                    use_v=args.use_v,
                    metapath_fusion=args.metapath_fusion,
                    residual=args.residual,
                    layer_norm=args.layer_norm
                )
            model_lp = LinkPrediction_minibatch(model, args.hidden_dim, target_etype)
        else:
            raise NotImplementedError


        test_auroc, test_ap = link_prediction_Foldminibatch(fold,model_lp, g_train, g_test, train_eid_dict,
                                                            test_eid_dict, test_neg_uv, data_dir, args)

        test_auroc_list.append(test_auroc)
        test_ap_list.append(test_ap)

    print('-' * 10+'Task= {:10s}'.format(task)+'-' * 10)

    if args.repeat > 1:
        print("ROC-AUC_MEAN\tROC-AUC_STDEV\tPR-AUC_MEAN\tPR-AUC_STDEV")
        print("{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}".format(np.mean(test_auroc_list), np.std(test_auroc_list, ddof=0),
                                                      np.mean(test_ap_list), np.std(test_ap_list, ddof=0)))
    else:
        print("args.repeat <= 1, not calculating the average and the standard deviation of scores")
