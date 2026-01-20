import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Flatten
from tensorflow.keras.optimizers import Adam

from utils import load_cbow_dataset, load_vocab

EMBEDDING_DIM = 10
WINDOW_SIZE = 4

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True)
parser.add_argument("--vocab", required=True)
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument("--prefix", required=True)  # original / modified
args = parser.parse_args()

vocab = load_vocab(args.vocab)
VOCAB_SIZE = len(vocab)

X, y = load_cbow_dataset(args.dataset, VOCAB_SIZE, WINDOW_SIZE)

# ---- CBOW MODEL ----
inputs = Input(shape=(2 * WINDOW_SIZE, VOCAB_SIZE))
x = Flatten()(inputs)
x = Dense(EMBEDDING_DIM, activation="linear", name="embedding")(x)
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
with open(f"loss_cbow_{args.prefix}.txt", "w") as f:
    for l in history.history["loss"]:
        f.write(f"{l}\n")

# ---- Save embeddings ----
embedding_matrix = model.get_layer("embedding").get_weights()[0]
np.savetxt(f"embeddings_cbow_{args.prefix}.txt", embedding_matrix)

print(f"CBOW training completed for {args.prefix}")