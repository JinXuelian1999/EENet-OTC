import argparse
import os, random


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='./data/cic2017_flow_insts_refine4_bi/')
    parser.add_argument('--tag', type=str, default='open')
    parser.add_argument('--save_name', type=str, default='./processed_data_wo_port/cic2017_')
    args = parser.parse_args()

    train_header, train_payload = list(), list()
    valid_header, valid_payload = list(), list()
    test_header, test_payload = list(), list()
    header, payload = list(), list()

    random.seed(7)

    files = os.listdir(args.dataset)
    for file in files:
        header_list = list()
        payload_list = list()
        with open(args.dataset + file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for lid, line in enumerate(lines):
                if "main" in args.tag and lid >= 2000:          # only 1000 samples for each class
                    print(file)
                    break
                if lid % 2 == 0:
                    header_list.append(line)
                else:
                    if len(line.strip().split('\t')) == 2:
                        print(line)
                    payload_list.append(line)
        if "main" in args.tag:
            train_header.extend(header_list[::5] + header_list[1::5] + header_list[3::5])
            train_payload.extend(payload_list[::5] + payload_list[1::5] + payload_list[3::5])
            valid_header.extend(header_list[4::5])
            valid_payload.extend(payload_list[4::5])
            test_header.extend(header_list[2::5])
            test_payload.extend(payload_list[2::5])
        else:
            header.extend(header_list)
            payload.extend(payload_list)
    if "main" in args.tag:
        train_data = [item for pair in zip(train_header, train_payload) for item in pair]
        valid_data = [item for pair in zip(valid_header, valid_payload) for item in pair]
        test_data = [item for pair in zip(test_header, test_payload) for item in pair]

        with open(args.save_name + 'train.txt', 'w', encoding='utf-8') as f:
            f.writelines(train_data)
        with open(args.save_name + 'valid.txt', 'w', encoding='utf-8') as f:
            f.writelines(valid_data)
        with open(args.save_name + 'test.txt', 'w', encoding='utf-8') as f:
            f.writelines(test_data)
    else:
        data = [item for pair in zip(header, payload) for item in pair]
        with open(args.save_name + f'{args.tag}.txt', 'w', encoding='utf-8') as f:
            f.writelines(data)


