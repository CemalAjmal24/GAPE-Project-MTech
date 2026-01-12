import numpy as np

def cosine(u, v):
    return np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))

vocab = {}
with open("vocab.txt") as f:
    for line in f:
        word, idx, _ = line.strip().split("\t")
        vocab[int(idx)] = word

emb = np.loadtxt("embeddings_cbow.csv", delimiter=",")

query_words = ["player", "training", "video", "injury", "tactical"]

with open("similarity_results.txt", "w") as f:
    for qw in query_words:
        qid = [k for k, v in vocab.items() if v == qw][0]
        sims = []
        for i in range(len(vocab)):
            sims.append((vocab[i], cosine(emb[qid], emb[i])))
        sims = sorted(sims, key=lambda x: x[1], reverse=True)[1:6]

        f.write(f"\nQuery word: {qw}\n")
        for w, s in sims:
            f.write(f"{w}: {s:.4f}\n")