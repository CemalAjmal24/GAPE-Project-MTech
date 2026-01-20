import argparse
import numpy as np
import csv
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam

EMBEDDING_DIM = 10

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True)
parser.add_argument("--vocab", required=True)
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument("--prefix", required=True)
args = parser.parse_args()

# Load vocab
vocab = {}
with open(args.vocab) as f:
    for line in f:
        w, i, _ = line.strip().split("\t")
        vocab[w] = int(i)

VOCAB_SIZE = len(vocab)

# Load Skip-gram dataset
X, y = [], []

with open(args.dataset, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        input_id = int(row["input"])
        output_id = int(row["output"])

        x_vec = np.zeros(VOCAB_SIZE)
        y_vec = np.zeros(VOCAB_SIZE)

        x_vec[input_id] = 1.0
        y_vec[output_id] = 1.0

        X.append(x_vec)
        y.append(y_vec)

X = np.array(X)
y = np.array(y)

# ---- Skip-gram MODEL ----
inputs = Input(shape=(VOCAB_SIZE,))
x = Dense(EMBEDDING_DIM, activation="linear", name="embedding")(inputs)
outputs = Dense(VOCAB_SIZE, activation="softmax")(x)

model = Model(inputs, outputs)
optimizer = Adam(learning_rate=args.lr)

model.compile(
    optimizer=optimizer,
    loss="categorical_crossentropy"
)

history = model.fit(
    X, y,
    epochs=args.epochs,
    verbose=1
)

# ---- Save loss ----
with open(f"loss_skipgram_{args.prefix}.txt", "w") as f:
    for l in history.history["loss"]:
        f.write(f"{l}\n")

# ---- Save embeddings ----
embedding_matrix = model.get_layer("embedding").get_weights()[0]
np.savetxt(f"embeddings_skipgram_{args.prefix}.txt", embedding_matrix)

print(f"Skip-gram training completed for {args.prefix}")