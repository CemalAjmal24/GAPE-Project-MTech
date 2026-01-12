import re
import csv
from collections import Counter

# -----------------------------
# Configuration
# -----------------------------
WINDOW_SIZE = 4

CORPUS = """
A performance analyst tracks player workload using GPS distance, sprint count, 
and heart-rate recovery. Match data captures passes, tackles, shot accuracy, 
and possession patterns. Coaches use these metrics to plan training intensity 
and injury prevention. Video analysis identifies tactical gaps, pressing triggers, 
and set-piece efficiency over multiple matches.
"""

# -----------------------------
# Preprocessing
# -----------------------------
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text.split()

tokens = preprocess(CORPUS)

# -----------------------------
# Vocabulary
# -----------------------------
word_freq = Counter(tokens)
vocab = {word: idx for idx, word in enumerate(word_freq.keys())}

with open("vocab.txt", "w") as f:
    for word, idx in vocab.items():
        f.write(f"{word}\t{idx}\t{word_freq[word]}\n")

# -----------------------------
# CBOW Dataset
# -----------------------------
cbow_data = []
for i in range(len(tokens)):
    context = []
    for j in range(-WINDOW_SIZE, WINDOW_SIZE + 1):
        if j != 0 and 0 <= i + j < len(tokens):
            context.append(vocab[tokens[i + j]])
    if len(context) == 2 * WINDOW_SIZE:
        cbow_data.append((context, vocab[tokens[i]]))

with open("cbow_dataset.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["context_ids", "target_id"])
    for c, t in cbow_data:
        writer.writerow([" ".join(map(str, c)), t])

# -----------------------------
# Skip-gram Dataset
# -----------------------------
skipgram_data = []
for i in range(len(tokens)):
    target = vocab[tokens[i]]
    for j in range(-WINDOW_SIZE, WINDOW_SIZE + 1):
        if j != 0 and 0 <= i + j < len(tokens):
            skipgram_data.append((target, vocab[tokens[i + j]]))

with open("skipgram_dataset.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["input_id", "output_id"])
    for t, c in skipgram_data:
        writer.writerow([t, c])

print("Datasets and vocabulary generated successfully.")