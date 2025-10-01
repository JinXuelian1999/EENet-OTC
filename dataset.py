import numpy as np
import torch
import os
import random

from collections import Counter
from uer.utils.constants import *
from torch.utils.data import Dataset


class Splite_view_data():
    """
    load multi-view data
    """

    def __init__(self, args):
        """
        :param args: data name and path
        """
        super(Splite_view_data, self).__init__()
        self.train_path_in = args.train_dataset_in
        self.train_path_out = args.train_dataset_out
        self.valid_path = args.valid_dataset
        self.test_path = args.test_dataset
        self.open_path = args.open_dataset
        self.labels_num = args.labels_num
        self.packet_len = args.packet_len
        self.packet_num = args.packet_num
        self.tokenizer = args.tokenizer
        self.pad = args.pad
        self.seq_length = args.seq_length

    def read_data(self, path):
        assert os.path.exists(path), '{} 文件不存在'.format(path)
        split_result_src, split_result_seg = [], []
        src_result = []
        seg_result = []
        n = 0
        with open(path, 'r', encoding='utf-8') as f:
            for item_line in f.readlines():
                split_line = [item.strip() for item in item_line.split('\t')]
                for item_ele in split_line[2: 2 + self.packet_num]:
                    ele_lis = self.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + self.tokenizer.tokenize(item_ele))
                    src_result.append(ele_lis)
                    seg_result.append([1] * len(ele_lis))

                if self.packet_len > 52:
                    if split_line[1] == 'ip_tcp_header':
                        src_result = [sublist[:52] + [self.pad] * (self.seq_length - 52) if len(sublist) >= 52
                                      else sublist + (self.seq_length - len(sublist)) * [self.pad] for sublist in src_result]
                        seg_result = [sublist[:52] + [self.pad] * (self.seq_length - 52) if len(sublist) >= 52
                                      else sublist + (self.seq_length - len(sublist)) * [self.pad] for sublist in seg_result]
                    elif split_line[1] == 'client_payload':
                        src_result = [sublist[:(self.packet_len - 52)] + [self.pad] * (self.seq_length - (self.packet_len - 52)) if len(sublist) >= (self.packet_len - 52)
                                      else sublist + (self.seq_length - len(sublist)) * [self.pad] for sublist in src_result]
                        seg_result = [sublist[:(self.packet_len - 52)] + [self.pad] * (self.seq_length - (self.packet_len - 52)) if len(sublist) >= (self.packet_len - 52)
                                      else sublist + (self.seq_length - len(sublist)) * [self.pad] for sublist in seg_result]
                else:
                    if split_line[1] == 'ip_tcp_header':
                        src_result = [sublist[:self.packet_len] + [self.pad] * (self.seq_length - self.packet_len) if len(sublist) >= self.packet_len
                                      else sublist + (self.seq_length - len(sublist)) * [self.pad] for sublist in src_result]
                        seg_result = [sublist[:self.packet_len] + [self.pad] * (self.seq_length - self.packet_len) if len(sublist) >= self.packet_len
                                      else sublist + (self.seq_length - len(sublist)) * [self.pad] for sublist in seg_result]
                    elif split_line[1] == 'client_payload':
                        src_result = [self.seq_length * [self.pad] for _ in src_result]
                        seg_result = [self.seq_length * [self.pad] for _ in seg_result]

                if len(src_result) < self.packet_num:
                    src_result.extend(
                        [[self.pad] * len(src_result[0]) for _ in range(self.packet_num - len(src_result))])
                    seg_result.extend(
                        [[self.pad] * len(seg_result[0]) for _ in range(self.packet_num - len(seg_result))])
                else:
                    src_result = src_result[:self.packet_num]
                    seg_result = seg_result[:self.packet_num]

                split_line[2:] = src_result
                src_result = []
                split_result_src.append(split_line.copy())

                split_line[2:] = seg_result
                seg_result = []
                split_result_seg.append(split_line.copy())

                n += 1
                if n >= 200000:
                    break
                # print(f"Line {n} is OK.")

        print("total: ", n)

        return split_result_src, split_result_seg


    def split_mul_data(self, tag):
        print('---------read data-01')
        if tag == 'train_in':
            split_data_src, split_data_seg = self.read_data(self.train_path_in)
        elif tag == 'train_out':
            split_data_src, split_data_seg = self.read_data(self.train_path_out)
        elif tag == 'valid':
            split_data_src, split_data_seg = self.read_data(self.valid_path)
        elif tag == 'test':
            split_data_src, split_data_seg = self.read_data(self.test_path)
        else:
            split_data_src, split_data_seg = self.read_data(self.open_path)

        target = []
        ip_tcp_header_src = []
        client_payload_src = []
        ip_tcp_header_seg = []
        client_payload_seg = []

        for ind, item in enumerate(split_data_src):
            if ind % 2 == 0:
                target.append(int(item[0]))
                ip_tcp_header_src.append(item[2:])
                ip_tcp_header_seg.append(split_data_seg[ind][2:])
            else:
                client_payload_src.append(item[2:])
                client_payload_seg.append(split_data_seg[ind][2:])

        src = [list(pair) for pair in zip(ip_tcp_header_src, client_payload_src)]
        seg = [list(pair) for pair in zip(ip_tcp_header_seg, client_payload_seg)]
        label_dict = dict(zip(list(set(target)), range(len(list(set(target))))))
        # print(label_dict)
        target = [label_dict[t] for t in target]
        return src, seg, target


class DatasetLong(Dataset):
    def __init__(self, x, y):
        super().__init__()
        self.x = torch.LongTensor(x)
        self.y = torch.LongTensor(y)

    def __getitem__(self, item):
        return self.x[item], self.y[item]

    def __len__(self):
        return len(self.y)
    

class DatasetMulti(Dataset):
    def __init__(self, x, y):
        super().__init__()
        x0, x1, x2 = list(), list(), list()
        for xi in x:
            x0.append(xi[0])
            x1.append(xi[1])
            x2.append(xi[2])
        self.x0 = torch.LongTensor(x0)
        self.x1 = torch.LongTensor(x1)
        self.x2 = torch.LongTensor(x2)
        self.y = torch.LongTensor(y)
    
    def __getitem__(self, index):
        return self.x0[index], self.x1[index], self.x2[index], self.y[index]
    
    def __len__(self):
        return len(self.y)


class Multi_dataset(Dataset):
    def __init__(self, src: list, seg: list, labels: list, views :int):
        self.src = src
        self.seg = seg
        self.labels = labels
        self.views = views

    def __len__(self):
        return len(self.src)

    def __getitem__(self, item):
        # print(item)
        flow_src = self.src[item]
        flow_seg = self.seg[item]
        label = self.labels[item]

        src_all = []
        seg_all = []
        for i in range(self.views):
            for p in range(len(flow_src[i])):
                src_all.append(torch.tensor(flow_src[i][p]))
                seg_all.append(torch.tensor(flow_seg[i][p]))
        flow_src = {i: src_all[i] for i in range(len(src_all))}
        flow_seg = {i: seg_all[i] for i in range(len(seg_all))}
        # img = {0:dict_0, 1:dict_1, 2:dict_2}
        # print(img[0])
        # print(img[0].shape)
        return flow_src, flow_seg, label