import argparse
import os, pickle, time
import json
import random
import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict, Counter
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, ConcatDataset
from dataset import Splite_view_data, Multi_dataset
from model_multiview_energy import ExitETBert, Classifier, energy
from dataset import DatasetMulti
from multiprocessing import Pool
from uer.layers import *
from uer.encoders import *
from uer.utils.vocab import Vocab
from uer.utils.constants import *
from uer.utils import *
from uer.utils.optimizers import *
from uer.utils.config import load_hyperparam
from uer.utils.seed import set_seed
from uer.model_saver import save_model
from uer.opts import finetune_opts
import warnings
warnings.filterwarnings("ignore")


def batch_loader(batch_size, src, tgt, seg, soft_tgt=None):
    instances_num = src.size()[0]
    for i in range(instances_num // batch_size):
        src_batch = src[i * batch_size : (i + 1) * batch_size, :]
        tgt_batch = tgt[i * batch_size : (i + 1) * batch_size]
        seg_batch = seg[i * batch_size : (i + 1) * batch_size, :]
        if soft_tgt is not None:
            soft_tgt_batch = soft_tgt[i * batch_size : (i + 1) * batch_size, :]
            yield src_batch, tgt_batch, seg_batch, soft_tgt_batch
        else:
            yield src_batch, tgt_batch, seg_batch
    if instances_num > instances_num // batch_size * batch_size:
        src_batch = src[instances_num // batch_size * batch_size :, :]
        tgt_batch = tgt[instances_num // batch_size * batch_size :]
        seg_batch = seg[instances_num // batch_size * batch_size :, :]
        if soft_tgt is not None:
            soft_tgt_batch = soft_tgt[instances_num // batch_size * batch_size :, :]
            yield src_batch, tgt_batch, seg_batch, soft_tgt_batch
        else:
            yield src_batch, tgt_batch, seg_batch


def count_labels_num(labels):
    labels_set = set(labels)
    return len(labels_set)


def process_feature(args, feature, tgt):
    src = list()
    seg = list()

    for text in feature:
        tmp = args.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + args.tokenizer.tokenize(text))[:args.packet_len]
        src += tmp
        seg += [1] * len(tmp)

    if len(src) > args.seq_length:
        src = src[: args.seq_length]
        seg = seg[: args.seq_length]
    while len(src) < args.seq_length:
        src.append(0)
        seg.append(0)

    return src, tgt, seg


def read_dataset(args, samples):
    dataset = list()
    features, labels = samples

    if args.multi_processing:
        with Pool(processes=args.process_num) as pool:
            result_objects = [pool.apply_async(process_feature, args=(args, feature, labels[f_id])) for
                              f_id, feature in enumerate(features)]
            for result_object in result_objects:
                dataset.append((result_object.get()))
    else:
        for f_id, feature in enumerate(features):
            if f_id >= 1000:
                break
            dataset.append((process_feature(args, feature, labels[f_id])))

    return dataset


def train_model(args, model, optimizer, scheduler, criterion, src_batch, tgt_batch, seg_batch):
    pass


def evaluate(args, dataset, print_confusion_matrix=False):
    pass


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    finetune_opts(parser)
    parser.add_argument('--pooling', choices=["mean", "max", "first", "last"], default="first",
                        help="Pooling type.")
    parser.add_argument('--tokenizer', choices=["bert", "char", "space"], default="bert",
                        help="Specify the tokenizer."
                             "Original Google BERT uses bert tokenizer on Chinese corpus."
                             "Char tokenizer segments sentences into characters."
                             "Space tokenizer segments sentences into words according to space."
                        )
    parser.add_argument('--labels_num', type=int, default=47,
                        help="Number of known labels.")
    parser.add_argument('--pad', type=int, default=0,
                        help='Pad token.')
    parser.add_argument('--views', type=int, default=2,
                        help='Learning view.')
    parser.add_argument('--exit_positions', nargs='+', type=int, default=[3, 6, 9],
                        help='Set the exit in which packet.')
    parser.add_argument('--packet_num', type=int, default=12,
                        help='The number of packets in each flow.')
    parser.add_argument('--packet_len', type=int, default=128,
                        help='The length of the byte sequence for each packet in the flow.')
    parser.add_argument('--exit_thresholds', nargs='+', type=int, default=[30, 27, 24, 24],
                        help='The confidence of the trees at each stage.')
    parser.add_argument('--energy_thresholds', nargs='+', type=float, default=[(25, 15), (25, 15), (25, 15)],
                        help='Energy thresholds.')
    parser.add_argument('--trained_path', type=str, default='./mapps3exit-refine3-20250818-12*128-multiview-energy_-10_-1',
                        help='The path of saved models.')
    parser.add_argument("--load_model_path", default="./models/mapps_1000_refine3_finetuned_model_12packet_128bytes_multiview_energy_-10_-1.bin",
                        type=str, help="Path of the input model.")
    parser.add_argument('--tree_path', type=str, default='./trained_trees_mapps3exit_multiview_energy_valid_refine3_12_128.ep',
                        help='The path of the saved trees to classify traffic.')
    parser.add_argument('--threshold', type=float, default=18,
                        help='Threshold to discriminate open set.')
    parser.add_argument("--batch_size", type=int, default=512,
                        help="Batch size.")
    parser.add_argument('--device_id', type=int, default=0,
                        help='The id of the gpu.')
    parser.add_argument('--train_dataset_in', type=str, default='./processed_data_refine3/mapps_1000_train.txt',
                        help='Train dataset in-distribution.')
    parser.add_argument('--train_dataset_out', type=str, default='./processed_data_refine3/cstnet_mapps.txt',
                        help='Train dataset out-distribution.')
    parser.add_argument('--valid_dataset', type=str, default='./processed_data_refine3/mapps_1000_valid.txt',
                        help='Valid dataset.')
    parser.add_argument('--test_dataset', type=str, default='./processed_data_refine3/mapps_1000_test.txt',
                        help='Test dataset.')
    parser.add_argument('--open_dataset', type=str, default='./processed_data_refine3/ciciot2023_open.txt',
                        help='Open dataset.')
    parser.add_argument('--json_name', type=str, default='./mapps_ciciot2023_awt.json',
                        help='Label and AWTs.')
    parser.add_argument('--mix', type=bool, default=True,
                        help='Mix the closed dataset and the open dataset or not.')
    parser.add_argument('--is_open', type=bool, default=False,
                        help='The open dataset or not.')
    parser.add_argument('--two_model', type=bool, default=True,
                        help='Use two models or not.')
    args = parser.parse_args()
    # Load the hyperparameters from the config file.
    args = load_hyperparam(args)
    set_seed(args.seed)
    # Build tokenizer.
    args.tokenizer = str2tokenizer[args.tokenizer](args)
    # Prepare data
    test_src, test_seg, test_label = Splite_view_data(args).split_mul_data('test')
    open_src, open_seg, open_label = Splite_view_data(args).split_mul_data('open')
    open_label = [args.labels_num] * len(open_label)
    test_dataset = Multi_dataset(src=test_src, seg=test_seg, labels=test_label, views=args.views)
    open_dataset = Multi_dataset(src=open_src, seg=open_seg, labels=open_label, views=args.views)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    open_loader = DataLoader(open_dataset, batch_size=args.batch_size, shuffle=False)
    if args.mix:
        combined_dataset = ConcatDataset([test_dataset, open_dataset])
        data_loader = DataLoader(combined_dataset, batch_size=args.batch_size, shuffle=False)
    else:
        if args.is_open:
            data_loader = open_loader
        else:
            data_loader = test_loader
    # Build classification model and load parameters.
    args.soft_targets, args.soft_alpha = False, False
    # Load weibull_model, trees, thresholds
    with open(args.tree_path, 'rb') as f:
        clfs, pure_lists = pickle.load(f)
    # Build classification model.
    model = ExitETBert(args)
    etbert = Classifier(args)
    args.device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
    model = model.to(args.device)
    etbert = etbert.to(args.device)
    # Load or initialize parameters.
    files = sorted(os.listdir(args.trained_path), key=lambda t: t.split('-')[-1])
    state_dict = torch.load(os.path.join(args.trained_path, files[-1]),
                            map_location={'cuda:0': f'cuda:{args.device_id}', 'cuda:1': f'cuda:{args.device_id}',
                                          'cuda:2': f'cuda:{args.device_id}', 'cuda:3': f'cuda:{args.device_id}'},
                            weights_only=True)
    model.load_state_dict(state_dict)
    print(f'[note] load model from file {files[-1]}')
    etbert.load_state_dict(torch.load(args.load_model_path, map_location={'cuda:0': f'cuda:{args.device_id}', 'cuda:1': f'cuda:{args.device_id}',
                                          'cuda:2': f'cuda:{args.device_id}', 'cuda:3': f'cuda:{args.device_id}'}))

    np.set_printoptions(formatter={'float': '{:0.4f}'.format})

    with open(args.json_name, "r", encoding="utf-8") as f:
        label_awt = json.load(f)

    print('###### start evaluation ######')
    with torch.no_grad():
        model.eval()
        etbert.eval()
        all_y, all_p = list(), list()
        all_energies = list()
        exit_sum = np.zeros(4)
        exit_correct = np.zeros(4)
        feature_extraction_time, open_classification_time, closed_classification_time = 0.0, 0.0, 0.0
        exit_each_class = dict()
        for c in label_awt.keys():
            exit_each_class[c] = [0, 0, 0, 0]
        for batch_idx, (src_batch, seg_batch, target) in enumerate(data_loader):
            for v_num in range(len(src_batch)):
                src_batch[v_num] = src_batch[v_num].to(args.device)
                seg_batch[v_num] = seg_batch[v_num].to(args.device)

            target = target.long().to(args.device)
            outputs, exit_counts, exit_idxes, p, ftime, otime, ctime = model.evaluate(src_batch, seg_batch, etbert, clfs, pure_lists, args.device)
            all_y.extend(target.cpu().tolist())
            all_p.extend(p.cpu().tolist())
            all_energies.extend(energy(outputs).cpu().tolist())
            exit_sum += np.array(exit_counts)
            exit_correct_tmp = np.zeros(4)
            feature_extraction_time += ftime
            open_classification_time += otime
            closed_classification_time += ctime
            for j in range(4):
                try:
                    exit_correct_tmp[j] = np.sum(p[exit_idxes[j]].cpu().numpy() == target[exit_idxes[j]].cpu().numpy())
                    for c in label_awt.keys():
                        exit_each_class[c][j] += np.sum(target[exit_idxes[j]].cpu().numpy() == int(c))
                except IndexError:
                    exit_correct_tmp[j] = 0
                    for c in label_awt.keys():
                        exit_each_class[c][j] += 0
            exit_correct += exit_correct_tmp
        with open('./auc/EENet-OS_ScenarioC.ep', 'wb') as f:
            # noinspection PyTypeChecker
            pickle.dump([all_y, all_p, all_energies], f)
        print(f"    feature extraction time: {feature_extraction_time / len(all_y)}")
        print(f"    open-set classification time: {open_classification_time / len(all_y)}")
        print(f"    closed-set classification time: {closed_classification_time / len(all_y)}")
        acc = balanced_accuracy_score(all_y, all_p)
        precision, recall, fmeasure, support = precision_recall_fscore_support(all_y, all_p, average='macro')

        # AWT for each stage
        # for j in range(4):
        #     awt = 0
        #     for c in label_awt.keys():
        #         try:
        #             awt += exit_each_class[c][j] / exit_sum[j] * label_awt[c][args.exit_positions[j] - 1]
        #         except IndexError:
        #             awt += exit_each_class[c][j] / exit_sum[j] * label_awt[c][args.packet_num - 1]
        #     print(f'    Stage{j+1}, AWT{j+1} is {awt}')
        for j in range(4):
            awt = 0
            for c in label_awt.keys():
                try:
                    awt += label_awt[c][args.exit_positions[j] - 1]
                except IndexError:
                    awt += label_awt[c][args.packet_num - 1]
            print(f'    Stage{j+1}, AWT{j+1} is {awt / len(label_awt.keys())}')

        # Overall AWT
        true_class = Counter(all_y)
        AWT = 0
        application_awts = dict()
        for c in label_awt.keys():
            application_awt = 0
            for j in range(4):
                try:
                    application_awt += exit_each_class[c][j] / true_class[int(c)] * label_awt[c][args.exit_positions[j] - 1]
                except IndexError:
                    application_awt += exit_each_class[c][j] / true_class[int(c)] * label_awt[c][args.packet_num - 1]
            AWT += application_awt
            application_awts[c] = application_awt

        print(f'    Overall AWT is {AWT / len(label_awt.keys())}')
        # print(application_awts)

        print(f'    earlyexit precision is {precision * 100:.4f}%, recall is {recall * 100:.4f}%, f1_score is {fmeasure * 100:.4f}%, accuracy is {acc * 100:.4f}%')
        print(f'    exiting ratio (%):', 100 * exit_sum / np.sum(exit_sum))
        print(f'    exiting accuracy (%):', 100 * exit_correct / exit_sum)
        print(f'    total packet (%):', np.sum(np.array(args.exit_positions + [args.packet_num]) * np.array(exit_sum / np.sum(exit_sum))))
        print(f'    total accuracy (%):', np.sum(np.array(exit_correct / exit_sum) * np.array(exit_sum / np.sum(exit_sum))))

        un_y = (np.array(all_y) > args.labels_num - 1).astype(int).tolist()
        un_p = (np.array(all_p) > args.labels_num - 1).astype(int).tolist()
        cnf_matrix = confusion_matrix(un_y, un_p)
        print(cnf_matrix)
        FP = cnf_matrix.sum(axis=0) - np.diag(cnf_matrix)
        FN = cnf_matrix.sum(axis=1) - np.diag(cnf_matrix)
        TP = np.diag(cnf_matrix)
        TN = cnf_matrix.sum() - (FP + FN + TP)
        FP = FP.astype(float)
        FN = FN.astype(float)
        TP = TP.astype(float)
        TN = TN.astype(float)
        # Sensitivity, hit rate, recall, or true positive rate
        TPR = TP / (TP + FN)
        # Fall out or false positive rate
        FPR = FP / (FP + TN)
        print(f'    unknown TPR is {TPR[1]}, unknown FPR is {FPR[1]}')


if __name__ == '__main__':
    main()


