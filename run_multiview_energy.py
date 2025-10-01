import argparse
import os, time
import random

from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
import numpy as np
import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from model_multiview_energy import ExitETBert
from dataset import Splite_view_data, Multi_dataset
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
from itertools import cycle
import warnings
warnings.filterwarnings("ignore")


def energy(fx, temperature=1.0):
    e = temperature * torch.log2(torch.sum(torch.exp(fx / temperature), dim=1))
    return e


def energy_loss(logits, targets, labels_num, m_in, m_out):
    in_idx = torch.nonzero(targets != labels_num).reshape(-1)
    out_idx = torch.nonzero(targets == labels_num).reshape(-1)
    loss = F.cross_entropy(logits[in_idx], targets[in_idx])
    # cross-entropy from softmax distribution to uniform distribution
    Ec_out = -torch.logsumexp(logits[out_idx], dim=1)
    Ec_in = -torch.logsumexp(logits[in_idx], dim=1)
    loss += 0.1 * (torch.pow(F.relu(Ec_in - m_in), 2).mean() + torch.pow(F.relu(m_out - Ec_out), 2).mean())

    return loss


def load_submodule_state_dict(pretrained_state, old_prefix, new_prefix):
    """
    从预训练权重中提取以 prefix 开头的键，映射到当前 module 中
    """
    sub_state_dict = {}
    prefix_with_dot = old_prefix + "."  # 确保精确匹配前缀
    for k, v in pretrained_state.items():
        if k.startswith(prefix_with_dot):
            new_key = new_prefix + '.' + k[len(prefix_with_dot):]  # 去掉前缀部分
            sub_state_dict[new_key] = v.clone()  # clone 确保独立
    return sub_state_dict


def load_or_initialize_parameters(args, model):
    if args.pretrained_model_path is not None:
        # Initialize with pretrained model.
        pretrained_state = torch.load(args.pretrained_model_path, map_location={'cuda:0': f'cuda:{args.device_id}',
                                                                                'cuda:1': f'cuda:{args.device_id}',
                                                                                'cuda:2': f'cuda:{args.device_id}',
                                                                                'cuda:3': f'cuda:{args.device_id}'})
        embedding = load_submodule_state_dict(pretrained_state, "embedding", "embedding")
        ip_tcp_encoder = load_submodule_state_dict(pretrained_state, "encoder", "ip_tcp_encoder")
        payload_encoder = load_submodule_state_dict(pretrained_state, "encoder", "payload_encoder")
        current_state = {**embedding, **ip_tcp_encoder, **payload_encoder}
        model.load_state_dict(current_state, strict=False)
    else:
        # Initialize with normal distribution.
        for n, p in list(model.named_parameters()):
            if "gamma" not in n and "beta" not in n:
                p.data.normal_(0, 0.02)


def build_optimizer(args, model):
    param_optimizer = list(model.named_parameters())
    no_decay = ['bias', 'gamma', 'beta']
    optimizer_grouped_parameters = [
                {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 'weight_decay_rate': 0.01},
                {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay_rate': 0.0}
    ]
    if args.optimizer in ["adamw"]:
        optimizer = str2optimizer[args.optimizer](optimizer_grouped_parameters, lr=args.learning_rate, correct_bias=False)
    else:
        optimizer = str2optimizer[args.optimizer](optimizer_grouped_parameters, lr=args.learning_rate,
                                                  scale_parameter=False, relative_step=False)
    if args.scheduler in ["constant"]:
        scheduler = str2scheduler[args.scheduler](optimizer)
    elif args.scheduler in ["constant_with_warmup"]:
        scheduler = str2scheduler[args.scheduler](optimizer, args.train_steps*args.warmup)
    else:
        scheduler = str2scheduler[args.scheduler](optimizer, args.train_steps*args.warmup, args.train_steps)
    return optimizer, scheduler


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
        src_tmp = args.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + args.tokenizer.tokenize(text))
        seg_tmp = [1] * len(src_tmp)
        if len(src_tmp) > args.packet_len:
            src_tmp = src_tmp[: args.packet_len]
            seg_tmp = seg_tmp[: args.packet_len]
        while len(src_tmp) < args.packet_len:
            src_tmp.append(0)
            seg_tmp.append(0)
        src += src_tmp
        seg += seg_tmp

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
            # if f_id >= 1000:
            #     break
            dataset.append((process_feature(args, feature, labels[f_id])))

    return dataset


def train_model(args, model, optimizer, scheduler, criterion, src_batch, tgt_batch, seg_batch):
    pass


def evaluate(args, dataset, print_confusion_matrix=False):
    pass


def main():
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
    parser.add_argument('--exit_positions', nargs='+', type=int, default=[1, 2, 3, 4],
                        help='Set the exit in which packet.')
    parser.add_argument('--exit_weights', nargs='+', type=float, default=[0.01, 0.00464159, 0.00215443, 0.001],
                        help='Set the weight coefficient of each exit loss.')
    parser.add_argument('--energy_thresholds', nargs='+', type=float,
                        default=[(19.338509559631348, 10.367000198364257), (18.829261779785156, 9.857841777801514),
                                 (18.01797103881836, 9.761557674407959)],
                        help='Energy thresholds.')
    parser.add_argument('--exit_thresholds', default=None)
    parser.add_argument('--packet_num', type=int, default=4,
                        help='The number of packets in each flow.')
    parser.add_argument('--packet_len', type=int, default=128,
                        help='The length of the byte sequence for each packet in the flow.')
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size.")
    parser.add_argument('--device_id', type=int, default=0,
                        help='The id of the gpu.')
    parser.add_argument('--threshold', type=float, default=20,
                        help='Threshold to discriminate open set.')
    parser.add_argument('--m_in', type=float, default=-10,
                        help='margin for in-distribution; above this value will be penalized')
    parser.add_argument('--m_out', type=float, default=-1,
                        help='margin for out-distribution; below this value will be penalized')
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
    parser.add_argument('--dataset_name', type=str, default='tatic',
                        help='Dataset name.')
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
    # Prepare data
    train_src_in, train_seg_in, train_label_in = Splite_view_data(args).split_mul_data('train_in')
    train_src_out, train_seg_out, train_label_out = Splite_view_data(args).split_mul_data('train_out')
    valid_src, valid_seg, valid_label = Splite_view_data(args).split_mul_data('valid')

    train_label_out = [args.labels_num] * len(train_label_out)

    train_dataset_in = Multi_dataset(src=train_src_in, seg=train_seg_in, labels=train_label_in, views=args.views)
    train_dataset_out = Multi_dataset(src=train_src_out, seg=train_seg_out, labels=train_label_out, views=args.views)
    valid_dataset = Multi_dataset(src=valid_src, seg=valid_seg, labels=valid_label, views=args.views)

    train_loader_in = torch.utils.data.DataLoader(train_dataset_in, batch_size=args.batch_size, shuffle=True)
    train_loader_out = torch.utils.data.DataLoader(train_dataset_out, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False)
    # Build classification model.
    model = ExitETBert(args)
    # Load or initialize parameters.
    load_or_initialize_parameters(args, model)
    args.device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
    # args.device = "cpu"
    model = model.to(args.device)
    print('###### model info ######\n', model)
    # Training phase.
    instances_num = len(train_loader_in)
    batch_size = args.batch_size
    args.train_steps = int(instances_num * args.epochs_num) + 1
    print("Batch size: ", batch_size)
    print("The number of training instances:", instances_num)

    optimizer, scheduler = build_optimizer(args, model)
    # criterion = torch.nn.CrossEntropyLoss()

    if args.fp16:
        try:
            from apex import amp
        except ImportError:
            raise ImportError("Please install apex from https://www.github.com/nvidia/apex to use fp16 training.")
        model, optimizer = amp.initialize(model, optimizer, opt_level=args.fp16_opt_level)
        args.amp = amp

    # if torch.cuda.device_count() > 1:
    #     print("{} GPUs are available. Let's use them.".format(torch.cuda.device_count()))
    #     model = torch.nn.DataParallel(model)

    print("Start training.")
    best_valid_acc = 0
    for epoch in tqdm.tqdm(range(1, args.epochs_num + 1)):
        model.train()
        all_y, all_p = list(), list()
        for (src_batch0, seg_batch0, target0), (src_batch1, seg_batch1, target1) in zip(train_loader_in, cycle(train_loader_out)):
            model.zero_grad()
            src_batch = {k: torch.cat((src_batch0[k], src_batch1[k]), dim=0) for k in range(len(src_batch0))}
            seg_batch = {k: torch.cat((seg_batch0[k], seg_batch1[k]), dim=0) for k in range(len(seg_batch0))}
            target = torch.cat((target0, target1))
            for v_num in range(len(src_batch)):
                src_batch[v_num] = src_batch[v_num].to(args.device)
                seg_batch[v_num] = seg_batch[v_num].to(args.device)

            target = target.long().to(args.device)

            evidences = model(src_batch, seg_batch)
            all_y.extend(target.cpu().tolist())
            all_p.append(torch.max(evidences, -1)[-1].cpu())

            losses = torch.stack([energy_loss(evidences[i], target, args.labels_num, args.m_in, args.m_out) for i in range(len(evidences))], dim=-1)
            loss = torch.mean(losses)
            # losses = torch.stack([criterion(outputs[i], tgt_batch) for i in range(len(outputs))],
            #                      dim=-1)
            # loss = losses[-1]

            if args.fp16:
                with args.amp.scale_loss(loss, optimizer) as scaled_loss:
                    scaled_loss.backward()
            else:
                loss.backward()

            optimizer.step()
            scheduler.step()

        all_p = torch.cat(all_p, dim=-1).detach().tolist()
        accs = [balanced_accuracy_score(all_y, p) for p in all_p]
        pres = [precision_score(all_y, p, average='macro') for p in all_p]
        recs = [recall_score(all_y, p, average='macro') for p in all_p]
        f1s = [f1_score(all_y, p, average='macro') for p in all_p]
        print(f'Epoch {epoch:0>3}:')
        for i in range(len(all_p)):
            print(f'   [{args.exit_positions[i]:0>2} step] accuracy is {accs[i] * 100:.4f}%, ')
                  # f'precision is {pres[i] * 100:.4f}%, recall is {recs[i] * 100:.4f}%, f1 is {f1s[i] * 100:.4f}%,')

        with torch.no_grad():
            model.eval()
            all_y, all_p = list(), list()
            for batch_idx, (src_batch, seg_batch, target) in enumerate(valid_loader):
                for v_num in range(len(src_batch)):
                    src_batch[v_num] = src_batch[v_num].to(args.device)
                    seg_batch[v_num] = seg_batch[v_num].to(args.device)

                target = target.long().to(args.device)

                evidences = model(src_batch, seg_batch)
                all_y.extend(target.cpu().tolist())
                all_p.append(torch.max(evidences, -1)[-1].cpu())

            all_p = torch.cat(all_p, dim=-1).detach().tolist()
            accs = [balanced_accuracy_score(all_y, p) for p in all_p]
            acc = max(accs)
            pre = max([precision_score(all_y, p, average='macro') for p in all_p])
            rec = max([recall_score(all_y, p, average='macro') for p in all_p])
            f1 = max([f1_score(all_y, p, average='macro') for p in all_p])
            print('   ', [float(x) for x in accs])
            print(f'    evaluate accuracy is {acc * 100:.4f}%, ')
                  # f'precision is {pre * 100:.4f}%, recall is {rec * 100:.4f}%, f1 is {f1 * 100:.4f}%,')

            if acc > best_valid_acc:
                model_save_path = f'./{args.dataset_name}-refine3-' + time.strftime('%Y%m%d') + f'-{args.packet_num}*{args.packet_len}' + '-multiview-energy_-10_-1-wo_port'
                if not os.path.exists(model_save_path): os.mkdir(model_save_path)
                model_filename = f'{model_save_path}/transformer-{epoch:0>3}-{acc * 100:.4f}'
                # torch.save(model, f'{filename}.md')
                save_model(model, f'{model_filename}.pt')
                best_valid_acc = acc
                print(f'    [note] model saved to {model_filename}')


if __name__ == '__main__':
    main()

