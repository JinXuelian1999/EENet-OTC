# UBENet
Code of the paper titled "UBENet: An Uncertainty-Based Early-Exit Neural Network for Fast and Accurate Network Traffic Classification".

## Table of Contents

- [Requirements](#requirements)
- [Using UBENet](#using-ubenet)

## Requirements

- Python == 3.9
- CUDA: 12.8
- GPU: NVIDIA GeForce RTX 5090 series
- scikit-learn == 1.6.1
- scipy == 1.13.1
- torch == 2.8.0
- transformers == 4.53.2

## Using UBENet

First, process the known-class and unknown-class traffic data.

```
python data_process_multiview.py --dataset ./data/tatic/ --tag main --save_name ./processed_data/tatic_
```

After obtaining the training set, validation set, and test set, fine-tune the flow feature extractor.

```
python run_multiview_energy.py --pretrained_model_path ./pre-trained_model.bin --vocab_path ./encryptd_vocab.txt --seq_length 128 --learning_rate 2e-5 --labels_num 28 --packet_num 12 --packet_len 128 --m_in -10 --m_out -1 --train_dataset_in ./processed_data/tatic_train.txt --train_dataset_out ./processed_data/cstnet_tatic.txt --valid_dataset ./processed_data/tatic_valid.txt --test_dataset ./processed_data/tatic_test.txt --open_dataset ./processed_data/cic2017_open.txt --dataset_name tatic
```

Then, train CART decision trees using the traffic features extracted by the feature extractor.

```
python analyze_multiview_energy.py
```

Finally, evaluate the performance of UBENet.

```
python evaluate_exittrans_multiview_energy.py --labels_num 28 --packet_num 12 --packet_len 128 --trained_path ./tatic3exit-12*128-multiview-energy_-10_-1 --load_model_path ./models/tatic_finetuned_model_12packet_128bytes_multiview_energy_-10_-1.bin --tree_path ./trained_trees_tatic3exit_multiview_energy_12_128.ep
```

The files encryptd_vocab.txt and pre-trained_model.bin used in the code come from the [link](https://github.com/linwhitehat/ET-BERT).
