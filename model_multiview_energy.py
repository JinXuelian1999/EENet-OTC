import torch
import time
from torch import nn
import torch.nn.functional as F
import numpy as np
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
from collections import Counter


def max_label(x, condition):
    x = list(x)
    x_c = Counter(x)
    label, value = x_c.most_common(1)[0]
    if value >= condition:
        return label
    return -1


def energy(fx, temperature=1.0):
    e = temperature * torch.log2(torch.sum(torch.exp(fx / temperature), dim=1))
    return e


def entropy(p, beta=1e-10):
    local_p = p + beta
    return -torch.sum(local_p * torch.log2(local_p), axis=-1)


def normalize(r):
    min_val, _ = torch.min(r, dim=-1, keepdim=True)
    max_val, _ = torch.max(r, dim=-1, keepdim=True)
    result = (r-min_val) / (max_val-min_val)
    return torch.where(torch.isnan(result), torch.full_like(result, 0), result)


class Exit(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)

    def forward(self, _x):
        x = self.linear(_x)
        x = F.relu(x)
        return x


class ExitTrans(nn.Module):
    def __init__(self, input_size, embed_size, hidden_size, output_size, seq_length, exits, exit_thresholds):
        super().__init__()
        self.embed = nn.Embedding(input_size, embed_size)
        self.backbone = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=embed_size, nhead=8, batch_first=True), num_layers=2)
        self.exit_positions = exits
        self.exit_positions.sort()
        assert self.exit_positions[-1] <= seq_length
        '''
        if type(exit_thresholds) is list: self.exit_thresholds = exit_thresholds
        else: self.exit_thresholds = [[exit_thresholds]*output_size] * len(self.exit_positions)
        '''
        self.exit_thresholds = exit_thresholds
        self.exits = nn.ModuleList([Exit(hidden_size*seq_length, output_size) for _ in range(len(self.exit_positions))])

    def forward(self, _x):
        # if not self.training: return self.evaluate(_x)
        seq_length = _x.shape[1]
        x = self.embed(_x)
        results = list()
        for i in range(seq_length):
            ith_x = torch.zeros_like(x)
            ith_x[:, :i+1, :] = x[:, :i+1, :]
            o = self.backbone(ith_x)
            if i+1 in self.exit_positions:
                idx = self.exit_positions.index(i+1)
                o = torch.reshape(o, (o.shape[0], -1))
                results.append(self.exits[idx](o))
        return torch.stack(results)

    def evaluate(self, _x):
        seq_length = _x.shape[1]
        x = self.embed(_x)
        classification = None
        x_left = torch.clone(x)
        idx_left = torch.arange(x.shape[0]).to(x.device)
        exit_each = [0] * len(self.exits)
        for i in range(seq_length-1):
            ith_x = torch.zeros_like(x_left)
            ith_x[:, :i+1, :] = x_left[:, :i+1, :]
            o = self.backbone(ith_x)
            if i+1 not in self.exit_positions: continue
            exit_idx = self.exit_positions.index(i+1)
            o = torch.reshape(o, (o.shape[0], -1))
            result = self.exits[exit_idx](o)
            # initialize the classification result at the first loop.
            if classification is None:
                classification = torch.zeros_like(result)
            # calculate entropy for each sample.
            entropy = entropy(normalize(result))
            # assigin the entropy threshold for each sample according to its prediction.
            pred = torch.max(result, axis=-1)[-1]
            local_threshold = torch.ones_like(entropy)
            for j in range(result.shape[-1]):
                j_threshold = self.exit_thresholds[exit_idx][j]
                local_threshold[pred==j]=j_threshold
            # find the indexes of qualified samples in current x_left.
            local_idx = torch.nonzero(entropy < local_threshold).reshape(-1)
            # skip current loop if no sample qualified.
            if local_idx.shape[0] <= 0: continue
            # find the indexes of qualified samples in original x.
            idx = idx_left[local_idx]
            # log the classification results of qualified samples.
            classification[idx] = torch.clone(result[local_idx])
            # log the count of qualified samples.
            exit_each[exit_idx] = local_idx.shape[0]
            # remove qualified samples from x_left and idx_left.
            idx_left = torch.masked_select(idx_left, ~torch.isin(idx_left, idx))
            all_idx = torch.arange(x_left.shape[0]).to(x.device)
            x_left = x_left[torch.masked_select(all_idx, ~torch.isin(all_idx, local_idx))]
            # exit loop if no sample left.
            if x_left.shape[0] <= 0: break
        # assign the exiting number of last step, whether there is any sample or not.
        exit_each[-1] = idx_left.shape[0]
        # if any sample left to the last step, start the last round.
        if x_left.shape[0] > 0:
            o = self.backbone(x_left)
            o = torch.reshape(o, (o.shape[0], -1))
            result = self.exits[-1](o)
            classification[idx_left] = result
        return classification, exit_each
    
    def gen_entropy(self, _x):
        seq_length = _x.shape[1]
        x = self.embed(_x)
        results = list()
        entropy_list = list()
        for i in range(seq_length):
            ith_x = torch.zeros_like(x)
            ith_x[:, :i+1, :] = x[:, :i+1, :]
            o = self.backbone(ith_x)
            if i+1 in self.exit_positions:
                idx = self.exit_positions.index(i+1)
                o = torch.reshape(o, (o.shape[0], -1))
                o = self.exits[idx](o)
                results.append(o)
                entropy_list.append(entropy(normalize(o)))
        return torch.stack(results), torch.stack(entropy_list)


class FeatureEncoder(nn.Module):
    def __init__(self, input_size, embed_size):
        super().__init__()
        self.embed = nn.Embedding(input_size, embed_size)
        
    def forward(self, _x):
        x = self.embed(_x)
        return x


class ExitModel(nn.Module):
    def __init__(self, input_size, d_model, hidden_size, output_size, seq_length, exit_positions, exit_thresholds):
        super().__init__()
        self.seq_length = seq_length
        input_size = sum(input_size) if hasattr(input_size, '__len__') else input_size
        self.linear = nn.Linear(input_size, d_model)
        # the backbone can be changed to any other suitable models.
        self.backbone = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=d_model, nhead=8, batch_first=True), num_layers=2)
        self.exit_positions = sorted(exit_positions)
        assert self.exit_positions[-1] <= seq_length
        if type(exit_thresholds) is float or type(exit_thresholds) is int: self.exit_thresholds = [[exit_thresholds]*output_size] * len(self.exit_positions)
        else: self.exit_thresholds = exit_thresholds
        self.exits = nn.ModuleList([Exit(hidden_size*seq_length, output_size) for _ in range(len(self.exit_positions))])

    def forward(self, _x):
        # if not self.training: return self.evaluate(_x)
        seq_length = _x.shape[1]
        x = self.linear(_x)
        x = nn.Dropout(0.5)(x)
        x = F.relu(x)
        results = list()
        for i in range(seq_length):
            ith_x = torch.zeros_like(x)
            ith_x[:, :i+1, :] = x[:, :i+1, :]
            o = self.backbone(ith_x)
            if i+1 in self.exit_positions:
                idx = self.exit_positions.index(i+1)
                o = torch.reshape(o, (o.shape[0], -1))
                results.append(self.exits[idx](o))
        return torch.stack(results)
        
    def gen_entropy(self, _x):
        seq_length = _x.shape[1]
        x = self.linear(_x)
        x = F.relu(x)
        results = list()
        entropy_list = list()
        for i in range(seq_length):
            ith_x = torch.zeros_like(x)
            ith_x[:, :i+1, :] = x[:, :i+1, :]
            o = self.backbone(ith_x)
            if i+1 in self.exit_positions:
                idx = self.exit_positions.index(i+1)
                o = torch.reshape(o, (o.shape[0], -1))
                o = self.exits[idx](o)
                results.append(o)
                entropy_list.append(entropy(normalize(o)))
        return torch.stack(results), torch.stack(entropy_list)
    
    def evaluate(self, _x, clfs, pure_lists):
        if self.exit_thresholds is None:
            print('[ERROR] no valid exit thresholds!')
            exit()
        seq_length = _x.shape[1]
        x = self.linear(_x)
        x = F.relu(x)
        classification = None
        x_left = torch.clone(x)      # the features of the left samples
        idx_left = torch.arange(x.shape[0]).to(x.device)
        exit_each = [0] * len(self.exits)
        for i in range(seq_length-1):
            ith_x = torch.zeros_like(x_left)
            ith_x[:, :i+1, :] = x_left[:, :i+1, :]
            o = self.backbone(ith_x)
            if i+1 not in self.exit_positions: continue
            exit_idx = self.exit_positions.index(i+1)
            o = torch.reshape(o, (o.shape[0], -1))     # batch_size * 16 * 128 -> batch_size * 2048
            result = self.exits[exit_idx](o)             # batch_size * 28
            # initialize the classification result at the first loop.
            if classification is None:
                classification = torch.zeros_like(result)
            # calculate entropy for each sample.
            entropies = entropy(normalize(result))
            ### applying decision tree.
            entropies_np = entropies.cpu().numpy().reshape((-1, 1))
            predict = clfs[exit_idx].predict(entropies_np)
            credit = clfs[exit_idx].apply(entropies_np)           # Return the index of the leaf that each sample is predicted as.
            predict = torch.Tensor(list(map(lambda m, n: n if m in pure_lists[exit_idx] else 0, credit, predict))).to(_x.device)
            local_idx = torch.nonzero(predict > 0).reshape(-1)       # Return idx that are predicted successfully in this interation.    #
            '''
            # assigin the entropy threshold for each sample according to its prediction.
            pred = torch.max(result, axis=-1)[-1]
            local_threshold = torch.ones_like(entropies)
            for j in range(result.shape[-1]):
                j_threshold = self.exit_thresholds[exit_idx][j]
                local_threshold[pred==j]=j_threshold
            # find the indexes of qualified samples in current x_left.
            local_idx = torch.nonzero(entropies < local_threshold).reshape(-1)
            '''
            # skip current loop if no sample qualified.
            if local_idx.shape[0] <= 0: continue
            # find the indexes of qualified samples in original x.
            idx = idx_left[local_idx]
            # log the classification results of qualified samples.
            classification[idx] = torch.clone(result[local_idx])
            # log the count of qualified samples.
            exit_each[exit_idx] = local_idx.shape[0]
            # remove qualified samples from x_left and idx_left.
            idx_left = torch.masked_select(idx_left, ~torch.isin(idx_left, idx))
            all_idx = torch.arange(x_left.shape[0]).to(x.device)
            x_left = x_left[torch.masked_select(all_idx, ~torch.isin(all_idx, local_idx))]
            # exit loop if no sample left.
            if x_left.shape[0] <= 0: break
        # assign the exiting number of last step, whether there is any sample or not.
        exit_each[-1] = idx_left.shape[0]
        # if any sample left to the last step, start the last round.
        if x_left.shape[0] > 0:
            o = self.backbone(x_left)
            o = torch.reshape(o, (o.shape[0], -1))
            result = self.exits[-1](o)
            classification[idx_left] = result
        return classification, exit_each


class ExitETBert(nn.Module):
    def __init__(self, args):
        super(ExitETBert, self).__init__()
        self.views = args.views
        self.packet_num = args.packet_num
        self.packet_len = args.packet_len
        self.batch_size = args.batch_size
        self.two_model = args.two_model
        self.threshold = args.threshold
        self.energy_thresholds = args.energy_thresholds
        self.embedding = str2embedding[args.embedding](args, len(args.tokenizer.vocab))
        self.ip_tcp_encoder = str2encoder[args.encoder](args)
        self.payload_encoder = str2encoder[args.encoder](args)
        self.encoders = nn.ModuleList([self.ip_tcp_encoder, self.payload_encoder])
        self.exit_positions = sorted(args.exit_positions)
        assert self.exit_positions[-1] <= self.packet_num
        self.labels_num = args.labels_num
        if type(args.exit_thresholds) is float or type(args.exit_thresholds) is int:
            self.exit_thresholds = [[args.exit_thresholds] * args.labels_num] * len(self.exit_positions)
        else:
            self.exit_thresholds = args.exit_thresholds
        self.pooling = args.pooling
        self.exits_layer = nn.ModuleList(
            [nn.ModuleList([nn.Linear(args.hidden_size, args.hidden_size) for _ in range(self.views)]) for _ in range(len(self.exit_positions))])
        # self.exits_layer_2 = nn.ModuleList(
        #     [nn.ModuleList([nn.Linear(args.hidden_size, args.labels_num) for _ in range(self.views)]) for _ in range(len(self.exit_positions))])
        self.end_layer = nn.ModuleList([nn.Linear(2 * args.hidden_size, args.labels_num) for _ in range(len(self.exit_positions))])

    def forward(self, src, seg):
        """
        Args:
            src: [batch_size x seq_length]
            tgt: [batch_size]
            seg: [batch_size x seq_length]
        """
        con_emb = []
        con_seg = []
        emb_data = []
        seg_data = []
        data_src = []
        data_seg = []

        for each_value in src.values():
            data_src.append(each_value)
        for each_value in seg.values():
            data_seg.append(each_value)

        num = len(data_src) // 2
        data_src = [data_src[:num], data_src[num: 2 * num]]
        data_seg = [data_seg[:num], data_seg[num: 2 * num]]

        for i in range(len(data_src)):
            for j in range(1, num + 1):
                s_img = self.embedding(data_src[i][j - 1], data_seg[i][j - 1])
                con_emb.append(s_img)
                con_seg.append(data_seg[i][j - 1])
                if j % num == 0:
                    l_img = torch.zeros_like(s_img)
                    tmp_emb = []
                    tmp_seg = []
                    for k in range(num):
                        l_img = l_img + con_emb[k]
                        tmp_emb.append(l_img / (k + 1))
                        tmp_seg.append(torch.stack(con_seg[:k + 1], dim=0).max(dim=0)[0])
                    emb_data.append(tmp_emb)
                    seg_data.append(tmp_seg)
                    con_emb = []
                    con_seg = []

        evidences = list()
        for i in range(self.packet_num):
            if i + 1 in self.exit_positions:
                result = []
                idx = self.exit_positions.index(i + 1)
                for v in range(self.views):
                    # Encoder.
                    evidence = self.encoders[v](emb_data[v][i], seg_data[v][i])
                    # Target.
                    if self.pooling == "mean":
                        evidence = torch.mean(evidence, dim=1)
                    elif self.pooling == "max":
                        evidence = torch.max(evidence, dim=1)[0]
                    elif self.pooling == "last":
                        evidence = evidence[:, -1, :]
                    else:
                        evidence = evidence[:, 0, :]
                    evidence = torch.tanh(self.exits_layer[idx][v](evidence))
                    result.append(evidence)

                result = self.end_layer[idx](torch.cat(result, dim=1))
                evidences.append(result)

        return torch.stack(evidences)

    def evaluate(self, src, seg, etbert, clfs, pure_lists, device):
        con_emb = []
        con_seg = []
        emb_data = []
        seg_data = []
        data_src = []
        data_seg = []

        for each_value in src.values():
            data_src.append(each_value)
        for each_value in seg.values():
            data_seg.append(each_value)

        num = len(data_src) // 2
        data_src = [data_src[:num], data_src[num: 2 * num]]
        data_seg = [data_seg[:num], data_seg[num: 2 * num]]

        # feature extraction
        for i in range(len(data_src)):
            for j in range(1, num + 1):
                s_img = self.embedding(data_src[i][j - 1], data_seg[i][j - 1])
                con_emb.append(s_img)
                con_seg.append(data_seg[i][j - 1])
                if j % num == 0:
                    l_img = torch.zeros_like(s_img)
                    tmp_emb = []
                    tmp_seg = []
                    for k in range(num):
                        l_img = l_img + con_emb[k]
                        tmp_emb.append(l_img / (k + 1))
                        tmp_seg.append(torch.stack(con_seg[:k + 1], dim=0).max(dim=0)[0])
                    emb_data.append(tmp_emb)
                    seg_data.append(tmp_seg)
                    con_emb = []
                    con_seg = []
        classification = None
        all_preds = torch.zeros((emb_data[0][0].shape[0],), dtype=torch.long).to(device)
        idx_left = torch.arange(emb_data[0][0].shape[0]).to(device)
        exit_each = [0] * 4
        exit_idxes = list()
        start_feature_extraction = []
        end_feature_extraction = []
        start_open_classification = []
        end_open_classification = []
        start_closed_classification = []
        end_closed_classification = []
        for i in range(self.packet_num - 1):
            if i + 1 in self.exit_positions:
                start_feature_extraction.append(time.time())
                result = []
                exit_idx = self.exit_positions.index(i + 1)
                for v in range(self.views):
                    # Encoder.
                    evidence = self.encoders[v](emb_data[v][i][idx_left], seg_data[v][i][idx_left])
                    # Target.
                    if self.pooling == "mean":
                        evidence = torch.mean(evidence, dim=1)
                    elif self.pooling == "max":
                        evidence = torch.max(evidence, dim=1)[0]
                    elif self.pooling == "last":
                        evidence = evidence[:, -1, :]
                    else:
                        evidence = evidence[:, 0, :]
                    evidence = torch.tanh(self.exits_layer[exit_idx][v](evidence))
                    result.append(evidence)

                result = self.end_layer[exit_idx](torch.cat(result, dim=1))
                end_feature_extraction.append(time.time())
                # initialize the classification result at the first loop.
                if classification is None:
                    classification = torch.zeros_like(result)

                start_open_classification.append(time.time())
                energies = energy(result)
                local_idx_closed = torch.nonzero(
                    energies.squeeze() > self.energy_thresholds[exit_idx][0]).reshape(-1)
                local_idx_open = torch.nonzero(
                    energies.squeeze() < self.energy_thresholds[exit_idx][1]).reshape(-1)
                end_open_classification.append(time.time())
                # local_idx_open = torch.LongTensor([]).to(device)

                ### applying decision tree.
                features = result.cpu().numpy()
                predicted_labels = list()

                start_closed_classification.append(time.time())
                for clf_id, clf in enumerate(clfs[exit_idx]):
                    predict = clf.predict(features)
                    credit = clf.apply(features)  # return the index of the leaf that each sample is predicted as.
                    predict = list(map(lambda m, n: n if m in pure_lists[exit_idx][clf_id] else -1, credit, predict))
                    predicted_labels.append(predict)
                temp_predicted_labels = np.array(predicted_labels).T
                predicted_labels = list(
                    map(lambda t: max_label(t, self.exit_thresholds[exit_idx]), temp_predicted_labels))
                predicted_labels = torch.Tensor(predicted_labels).to(device)
                local_idx_closed_tmp = torch.nonzero(predicted_labels > -1).reshape(-1)
                tensor_isin = torch.isin(local_idx_closed, local_idx_closed_tmp)
                local_idx_closed = local_idx_closed[tensor_isin]
                end_closed_classification.append(time.time())

                local_idx = torch.cat([local_idx_closed, local_idx_open], dim=-1)
                # return idx that are predicted successfully in this interation.
                # skip current loop if no sample qualified.
                if local_idx.shape[0] <= 0:
                    exit_idxes.append([])
                    continue
                # find the indexes of qualified samples in original x.
                idx = idx_left[local_idx]
                idx_open = idx_left[local_idx_open]
                idx_closed = idx_left[local_idx_closed]
                # log the classification results of qualified samples.
                classification[idx] = torch.clone(result[local_idx])
                all_preds[idx_open] = self.labels_num
                all_preds[idx_closed] = torch.max(result[local_idx_closed], -1)[-1]
                # log the count of qualified samples.
                exit_each[exit_idx] = local_idx.shape[0]
                exit_idxes.append(idx)
                # remove qualified samples from x_left and idx_left.
                idx_left = torch.masked_select(idx_left, ~torch.isin(idx_left, idx))
                # exit loop if no sample left.
                if idx_left.shape[0] <= 0: break
                # assign the exiting number of last step, whether there is any sample or not.
        exit_each[-1] = idx_left.shape[0]
        exit_idxes.append(idx_left)
        # if any sample left to the last step, start the last round.
        if idx_left.shape[0] > 0:
            if not self.two_model:
                result = []
                start_feature_extraction.append(time.time())
                for v in range(self.views):
                    # Encoder.
                    evidence = self.encoders[v](emb_data[v][-1][idx_left], seg_data[v][-1][idx_left])
                    # Target.
                    if self.pooling == "mean":
                        evidence = torch.mean(evidence, dim=1)
                    elif self.pooling == "max":
                        evidence = torch.max(evidence, dim=1)[0]
                    elif self.pooling == "last":
                        evidence = evidence[:, -1, :]
                    else:
                        evidence = evidence[:, 0, :]
                    evidence = torch.tanh(self.exits_layer[-1][v](evidence))
                    result.append(evidence)

                result = self.end_layer[-1](torch.cat(result, dim=1))
                end_feature_extraction.append(time.time())

                start_closed_classification.append(time.time())
                predicted_labels = torch.max(result, -1)[-1]
                end_closed_classification.append(time.time())

                start_open_classification.append(time.time())
                energies = energy(result)
                for i in range(len(energies)):
                    if energies[i] < self.threshold:
                        predicted_labels[i] = self.labels_num
                end_open_classification.append(time.time())

                classification[idx_left] = torch.clone(result)
                all_preds[idx_left] = predicted_labels
            else:
                start_feature_extraction.append(time.time())
                _, result = etbert(src, seg)
                end_feature_extraction.append(time.time())

                start_closed_classification.append(time.time())
                predicted_labels = torch.max(result, -1)[-1]
                end_closed_classification.append(time.time())

                start_open_classification.append(time.time())
                energies = energy(result)
                energies = energies[idx_left]
                result = result[idx_left]
                predicted_labels = predicted_labels[idx_left]

                for i in range(len(energies)):
                    if energies[i] < self.threshold:
                        predicted_labels[i] = self.labels_num
                end_open_classification.append(time.time())

                classification[idx_left] = torch.clone(result)
                all_preds[idx_left] = predicted_labels

        feature_extraction_time = np.sum(np.array(end_feature_extraction) - np.array(start_feature_extraction))
        open_classification_time = np.sum(np.array(end_open_classification) - np.array(start_open_classification))
        closed_classification_time = np.sum(np.array(end_closed_classification) - np.array(start_closed_classification))

        return classification, exit_each, exit_idxes, all_preds, feature_extraction_time, open_classification_time, closed_classification_time


class Classifier(nn.Module):
    def __init__(self, args):
        super(Classifier, self).__init__()
        self.views = args.views
        self.embedding = str2embedding[args.embedding](args, len(args.tokenizer.vocab))
        self.ip_tcp_encoder = str2encoder[args.encoder](args)
        self.payload_encoder = str2encoder[args.encoder](args)
        self.encoders = nn.ModuleList([self.ip_tcp_encoder, self.payload_encoder])
        self.labels_num = args.labels_num
        self.pooling = args.pooling
        self.soft_targets = args.soft_targets
        self.soft_alpha = args.soft_alpha

        self.output_layer_1 = nn.ModuleList([nn.Linear(args.hidden_size, args.hidden_size) for _ in range(self.views)])
        self.output_layer_2 = nn.Linear(2 * args.hidden_size, args.labels_num)

    def forward(self, src, seg):
        """
        Args:
            src: [batch_size x seq_length]
            seg: [batch_size x seq_length]
        """

        con_emb = []
        con_seg = []
        emb_data = []
        seg_data = []
        data_src = []
        data_seg = []

        for each_value in src.values():
            data_src.append(each_value)
        for each_value in seg.values():
            data_seg.append(each_value)

        num = len(data_src) // 2
        data_src = [data_src[:num], data_src[num: 2 * num]]
        data_seg = [data_seg[:num], data_seg[num: 2 * num]]

        for i in range(len(data_src)):
            for j in range(1, num+1):
                s_img = self.embedding(data_src[i][j-1], data_seg[i][j-1])
                con_emb.append(s_img)
                con_seg.append(data_seg[i][j-1])
                if j % num == 0:
                    l_img = torch.zeros_like(s_img)
                    for k in range(num):
                        l_img = l_img + con_emb[k]
                    emb_data.append(l_img / num)
                    seg_data.append(torch.stack(con_seg, dim=0).max(dim=0)[0])
                    con_emb = []
                    con_seg = []

        evidence = dict()
        for v_num in range(self.views):
            # Encoder.
            evidence[v_num] = self.encoders[v_num](emb_data[v_num], seg_data[v_num])

            # Target.
            if self.pooling == "mean":
                evidence[v_num] = torch.mean(evidence[v_num], dim=1)
            elif self.pooling == "max":
                evidence[v_num] = torch.max(evidence[v_num], dim=1)[0]
            elif self.pooling == "last":
                evidence[v_num] = evidence[v_num][:, -1, :]
            else:
                evidence[v_num] = evidence[v_num][:, 0, :]
            evidence[v_num] = torch.tanh(self.output_layer_1[v_num](evidence[v_num]))
        result = self.output_layer_2(torch.cat(list(evidence.values()), dim=1))

        return evidence, result
