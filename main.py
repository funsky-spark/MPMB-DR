import argparse
import signal
import torch as th

from linkprediction import main_lp
from logs import logging
from utils import PrintConfigs,load_base_config, load_model_config
from warnings import filterwarnings
filterwarnings('ignore')

def signal_handler(log_file):
    with open(log_file, "a") as f:
        f.write("Program interrupted by Ctrl+C\n")
    exit(0)

if __name__ == "__main__":
    parser = argparse.ArgumentParser("MPMB-DR")
    parser.add_argument('--model', '-m', type=str, required=True, help='name of model')
    parser.add_argument('--dataset', '-d', type=str, required=True, help='name of dataset')
    parser.add_argument("--gpu", '-g', type=int, default=-1, help="which gpu to use, specify -1 to use CPU")
    parser.add_argument('--config', '-c', type=str, help='config file for model hyperparameters')
    parser.add_argument('--repeat', '-r', type=int, default=1, help='repeat the training and testing for N times')
    parser.add_argument('--log', '-l', type=bool, default=True, help='log files')
    parser.add_argument('--K_Folds', '-t', type=int, default=10, help='5CV/10CV')
    parser.add_argument('--NegativeWay', '-n', type=str, default='RN', help='How to choose negative samples')

    args = parser.parse_args()
    logdir_name = 'T7'
    if args.log:
        log_dir = './logs/' + str(args.dataset) + '/' + logdir_name + '/'
        logging(log_dir)
        log_file = log_dir + "/CtrlC_log.txt"
        signal.signal(signal.SIGINT, signal_handler)
    else:
        log_dir = 'No Setting!'

    if args.config is None: args.config = "./configs/{}.json".format(args.model)
    configs = load_base_config()
    configs.update(load_model_config(args.config, args.dataset))
    PrintConfigs(configs)
    configs.update(vars(args))
    args = argparse.Namespace(**configs)

    # check cuda
    if args.gpu >= 0 and th.cuda.is_available():
        args.device = th.device('cuda', args.gpu)
    else:
        args.device = th.device('cpu')


    task = str(args.K_Folds)+'CV'
    args.repeat=args.K_Folds

    print("--Model:{:8s}  --device:{:8s}  --Task:{:8s}   --log_dir:{:30s}"
          .format(args.model, str(args.device), task,log_dir))

    main_lp(args,task)

