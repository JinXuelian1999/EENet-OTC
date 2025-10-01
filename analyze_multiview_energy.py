import argparse
import torch
import random
import pickle, os
import numpy as np
import torch.nn as nn
import glob
import matplotlib.pyplot as plt
import scipy as sp
from torch.utils.data import DataLoader
from scipy import stats
from sklearn import tree, model_selection
from multiprocessing import Pool


from model_multiview_energy import ExitETBert
from dataset import Splite_view_data, Multi_dataset
from uer.layers import *
from uer.encoders import *
from uer.utils.vocab import Vocab
from uer.utils.constants import *
from uer.utils import *
from uer.utils.optimizers import *
from uer.utils.config import load_hyperparam
from uer.utils.seed import set_seed
from uer.model_saver import save_model
from uer.opts import finetune_opts, infer_opts


def energy(fx, temperature=1.0):
    e = temperature * torch.log2(torch.sum(torch.exp(fx / temperature), dim=-1))
    return e


def entropy(p, beta=1e-10):
    local_p = p + beta
    return -np.sum(local_p * np.log2(local_p), axis=-1)


def normalize(r):
    min_val = np.min(r, axis=-1, keepdims=True)
    max_val = np.max(r, axis=-1, keepdims=True)
    denominator = max_val - min_val

    # 避免除以0
    with np.errstate(divide='ignore', invalid='ignore'):
        result = (r - min_val) / denominator
        result = np.where(np.isnan(result), 0, result)

    return result


def evaluation(model, data_loader, output_file, device):

    with torch.no_grad():
        model.eval()
        all_y, all_p, all_energies, all_outputs = list(), list(), list(), list()
        for batch_idx, (src_batch, seg_batch, target) in enumerate(data_loader):
            for v_num in range(len(src_batch)):
                src_batch[v_num] = src_batch[v_num].to(device)
                seg_batch[v_num] = seg_batch[v_num].to(device)

            target = target.long().to(device)

            evidences = model(src_batch, seg_batch)
            all_y.extend(target.cpu().tolist())
            all_p.append(torch.max(evidences, -1)[-1].cpu())
            all_energies.append(energy(evidences).squeeze().cpu())
            all_outputs.append(evidences)
        all_p = torch.cat(all_p, dim=-1).detach().tolist()
        all_energies = torch.cat(all_energies, dim=-1).detach().tolist()
        all_outputs = torch.cat(all_outputs, dim=1).cpu().detach().numpy()

    with open(output_file, 'wb') as f:
        # noinspection PyTypeChecker
        pickle.dump([all_outputs, all_energies, all_p, all_y], f)

    return all_y, all_p, all_energies


def draw_energies(dataset_name, all_energies0, all_energies1):
    for nexit, _ in enumerate(all_energies0):
        plt.figure()
        uncer0 = all_energies0[nexit]
        uncer0.sort()
        uncer1 = all_energies1[nexit]
        uncer1.sort()
        # 计算累积分布函数（CDF）
        cdf0 = [i / len(uncer0) for i in range(1, len(uncer0) + 1)]
        cdf1 = [i / len(uncer1) for i in range(1, len(uncer1) + 1)]
        # 绘制折线图
        plt.plot(uncer0, cdf0, c="blue", label="known")
        plt.plot(uncer1, cdf1, c="red", label="unknown")
        plt.xlabel('Energy')
        plt.ylabel('Cumulative Probability')
        plt.grid(True)
        if not os.path.exists(f'./{dataset_name}_energy/'):
            os.mkdir(f'./{dataset_name}_energy/')
        plt.savefig(f'./{dataset_name}_energy/energy_{nexit}.png')


def earlyexit_features():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    finetune_opts(parser)
    parser.add_argument("--pooling", choices=["mean", "max", "first", "last"], default="first",
                        help="Pooling type.")
    parser.add_argument("--tokenizer", choices=["bert", "char", "space"], default="bert",
                        help="Specify the tokenizer."
                             "Original Google BERT uses bert tokenizer on Chinese corpus."
                             "Char tokenizer segments sentences into characters."
                             "Space tokenizer segments sentences into words according to space."
                        )
    parser.add_argument("--labels_num", type=int, default=28,
                        help="Number of known labels.")
    parser.add_argument("--pad", type=int, default=0,
                        help="Pad token.")
    parser.add_argument('--views', type=int, default=2,
                        help='Learning view.')
    parser.add_argument('--exit_positions', nargs='+', type=int, default=[3, 6, 9],
                        help='Set the exit in which packet.')
    parser.add_argument('--exit_weights', nargs='+', type=float, default=[0.01, 0.00464159, 0.00215443],
                        help='Set the weight coefficient of each exit loss.')
    parser.add_argument('--energy_thresholds', nargs='+', type=float,
                        default=[(19.338509559631348, 10.367000198364257), (18.829261779785156, 9.857841777801514),
                                 (18.01797103881836, 9.761557674407959)],
                        help='Energy thresholds.')
    parser.add_argument('--exit_thresholds', default=None)
    parser.add_argument('--packet_num', type=int, default=12,
                        help='The number of packets in each flow.')
    parser.add_argument('--packet_len', type=int, default=128,
                        help='The length of the byte sequence for each packet in the flow.')
    parser.add_argument("--batch_size", type=int, default=512,
                        help="Batch size.")
    parser.add_argument('--device_id', type=int, default=0,
                        help='The id of the gpu.')
    parser.add_argument('--train_dataset_in', type=str, default='./processed_data_refine3/tatic_2000_train.txt',
                        help='Train dataset in-distribution.')
    parser.add_argument('--train_dataset_out', type=str, default='./processed_data_refine3/cstnet_tatic.txt',
                        help='Train dataset out-distribution.')
    parser.add_argument('--valid_dataset', type=str, default='./processed_data_refine3/tatic_2000_valid.txt',
                        help='Valid dataset.')
    parser.add_argument('--test_dataset', type=str, default='./processed_data_refine3/tatic_2000_test.txt',
                        help='Test dataset.')
    parser.add_argument('--open_dataset', type=str, default='./processed_data_refine3/cic2017_open.txt',
                        help='Open dataset.')
    parser.add_argument('--trained_path', type=str, default='./tatic3exit-refine3-20250817-12_128-multiview-energy_-10_-1',
                        help='The path of saved models.')
    parser.add_argument('--dataset_name', type=str, default='tatic3exit',
                        help='Dataset name.')
    parser.add_argument('--threshold', type=float, default=0.30,
                        help='Threshold to discriminate open set.')
    parser.add_argument('--mix', type=bool, default=False,
                        help='Mix the closed dataset and the open dataset or not.')
    parser.add_argument('--is_open', type=bool, default=False,
                        help='The open dataset or not.')
    parser.add_argument('--two_model', type=bool, default=False,
                        help='Use two models or not.')
    args = parser.parse_args()
    # Load the hyperparameters from the config file.
    args = load_hyperparam(args)
    set_seed(args.seed)
    # Build tokenizer.
    args.tokenizer = str2tokenizer[args.tokenizer](args)
    # The path of the output file.
    args.output_file_close = f"{args.dataset_name}_multiview_energy_valid_refine3_{args.packet_num}_{args.packet_len}"
    args.output_file_open = f"{args.dataset_name}_multiview_energy_open_refine3_{args.packet_num}_{args.packet_len}"
    # Prepare data
    valid_src, valid_seg, valid_label = Splite_view_data(args).split_mul_data('valid')
    open_src, open_seg, open_label = Splite_view_data(args).split_mul_data('open')
    open_label = [args.labels_num] * len(open_label)
    valid_dataset = Multi_dataset(src=valid_src, seg=valid_seg, labels=valid_label, views=args.views)
    open_dataset = Multi_dataset(src=open_src, seg=open_seg, labels=open_label, views=args.views)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False)
    open_loader = DataLoader(open_dataset, batch_size=args.batch_size, shuffle=False)
    # Build classification model.
    model = ExitETBert(args)
    args.device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
    model = model.to(args.device)
    # Load or initialize parameters.
    files = sorted(os.listdir(args.trained_path), key=lambda t: t.split('-')[-1])
    state_dict = torch.load(os.path.join(args.trained_path, files[-1]),
                            map_location={'cuda:0': f'cuda:{args.device_id}', 'cuda:1': f'cuda:{args.device_id}',
                                          'cuda:2': f'cuda:{args.device_id}', 'cuda:3': f'cuda:{args.device_id}'},
                            weights_only=True)
    model.load_state_dict(state_dict)
    print(f'[note] load model from file {files[-1]}')

    print('###### start generate features ######')
    y_0, _, all_energies0 = evaluation(model, valid_loader, args.output_file_close + ".ep", args.device)
    y_1, _, all_energies1 = evaluation(model, open_loader, args.output_file_open + ".ep", args.device)

    draw_energies(f"{args.dataset_name}_{args.packet_num}_{args.packet_len}", all_energies0, all_energies1)

    return args.dataset_name, args.packet_num, args.packet_len


def get_energy_threshold(uncertainty_score_known, pred_y, real_y, uncertainty_score_unknown, nexit, dataset_name):

    plt.figure()
    uncertainty_score_known = uncertainty_score_known[pred_y == real_y]
    # print(f"known_threshold_{nexit}: ", np.percentile(uncertainty_score_unknown, 1) + 0.01)
    # print(f"unknown_threshold_{nexit}: ", np.percentile(uncertainty_score_known, 99.5) - 0.001)

    plt.hist(uncertainty_score_known, bins=30, alpha=0.5, label="known", color="b")
    plt.hist(uncertainty_score_unknown, bins=30, alpha=0.5, label="unknown", color="r")
    plt.xlabel("uncertainty_score")
    plt.ylabel("Frequency")
    plt.legend()
    # plt.show()
    if not os.path.exists(f'./energy_score_figure_{dataset_name}/'):
        os.mkdir(f'./energy_score_figure_{dataset_name}/')
    plt.savefig(f'./energy_score_figure_{dataset_name}/energy_score_{nexit}.png', dpi=500)
    plt.close()


def analyze_energy(dataset_name, packet_num, packet_len):
    ### prepare data ###
    num_trees = 30
    sample_thresholds = [0, 0, 0, 0]
    pickle_name_known_early_exit = f'./{dataset_name}_multiview_energy_valid_refine3_{packet_num}_{packet_len}.ep'
    pickle_name_unknown_early_exit = f'./{dataset_name}_multiview_energy_open_refine3_{packet_num}_{packet_len}.ep'

    with open(pickle_name_known_early_exit, 'rb') as f:
        exit_logits_known, exit_energies_known, pred_y_known, real_y_known = pickle.load(f)
        exit_energies_known = np.array(exit_energies_known)
        pred_y_known = np.array(pred_y_known)
        real_y_known = np.array(real_y_known)
    with open(pickle_name_unknown_early_exit, 'rb') as f:
        exit_logits_unknown, exit_energies_unknown, pred_y_unknown, real_y_unknown = pickle.load(f)
        exit_energies_unknown = np.array(exit_energies_unknown)
        pred_y_unknown = np.array(pred_y_unknown)
        real_y_unknown = np.array(real_y_unknown)

    for nexit, _ in enumerate(exit_logits_known):
        get_energy_threshold(exit_energies_known[nexit, :], pred_y_known[nexit, :],
                              real_y_known, exit_energies_unknown[nexit, :], nexit, dataset_name)

    clfs, pure_lists = list(), list()

    for nexit, _ in enumerate(exit_logits_known):
        x0 = list()
        y0 = list()
        local_tf0 = real_y_known
        fe0 = exit_logits_known[nexit, :, :]

        for i in range(num_trees):
            x_train_0, _, y_train_0, _ = model_selection.train_test_split(fe0, local_tf0,
                                                                          random_state=random.randint(0, 100000),
                                                                          test_size=0.368)  # 632抽样
            x0.append(x_train_0)
            y0.append(y_train_0)

        clfs_tmp = list()
        pure_tmp = list()

        for i in range(num_trees):
            clf = tree.DecisionTreeClassifier(criterion='gini')
            clf = clf.fit(x0[i], y0[i])
            # print(tree.export_text(clf))
            dot_data = tree.export_graphviz(clf)
            criterion = 'gini'
            criterion_min = list()
            for temp in dot_data.split(';'):
                if '{} = 0.0\\n'.format(criterion) in temp:
                    if '<=' not in temp:
                        new_temp = temp.replace('[', '').replace(']', '').split('\\n')
                        criterion_value = new_temp[0].split(' = ')[-1]
                        sample_value = new_temp[1].split(' = ')[-1]
                        if float(criterion_value) <= 0.00 and int(sample_value) > sample_thresholds[nexit]:
                            criterion_min.append(int(new_temp[0].split(' ')[0]))
            clfs_tmp.append(clf)
            pure_tmp.append(criterion_min)

        clfs.append(clfs_tmp)
        pure_lists.append(pure_tmp)
        # continue

    tree_name = f'./trained_trees_' + pickle_name_known_early_exit[2:]
    with open(tree_name, 'wb') as f:
        # noinspection PyTypeChecker
        pickle.dump((clfs, pure_lists), f)


if __name__ == '__main__':
    dn, pn, pl = earlyexit_features()
    analyze_energy(dn, pn, pl)

