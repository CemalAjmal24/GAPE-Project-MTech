import argparse
import numpy as np
import csv
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--lr", type=float, default=0.01)
args = parser.parse_args()

vocab = {}
with open("vocab.txt") as f:
    for line in f:
        word, idx, _ = line.strip().split("\t")
        vocab[int(idx)] = word

V = len(vocab)
D = 10

X, Y = [], []
with open("skipgram_dataset.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        x = np.zeros(V)
        y = np.zeros(V)
        x[int(row["input_id"])] = 1
        y[int(row["output_id"])] = 1
        X.append(x)
        Y.append(y)

X, Y = np.array(X), np.array(Y)

model = Sequential([
    Input(shape=(V,)),
    Dense(D, activation="linear"),
    Dense(V, activation="softmax")
])

model.compile(
    optimizer=Adam(learning_rate=args.lr),
    loss=CategoricalCrossentropy()
)

loss_log = []
for epoch in range(args.epochs):
    loss = model.train_on_batch(X, Y)
    loss_log.append(loss)
    print(f"Epoch {epoch+1}/{args.epochs} - Loss: {loss:.4f}")

with open("loss_skipgram.txt", "w") as f:
    for l in loss_log:
        f.write(f"{l}\n")

embeddings = model.layers[0].get_weights()[0]
np.savetxt("embeddings_skipgram.csv", embeddings, delimiter=",")