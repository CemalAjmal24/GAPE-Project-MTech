import numpy as np
import csv

def load_cbow_dataset(csv_file, vocab_size, window_size=4):
    X, y = [], []

    with open(csv_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            context_ids = list(map(int, row["context"].split()))
            target_id = int(row["target"])

            x = np.zeros((2 * window_size, vocab_size))
            for i, wid in enumerate(context_ids):
                x[i, wid] = 1.0

            y_vec = np.zeros(vocab_size)
            y_vec[target_id] = 1.0

            X.append(x)
            y.append(y_vec)

    return np.array(X), np.array(y)


def load_vocab(vocab_file):
    vocab = {}
    with open(vocab_file, "r") as f:
        for line in f:
            word, idx, freq = line.strip().split("\t")
            vocab[word] = int(idx)
    return vocab