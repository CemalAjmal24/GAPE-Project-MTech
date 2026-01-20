import re
from collections import Counter
import csv

WINDOW_SIZE = 4

CORPUS_ORIGINAL = """
A performance analyst tracks player workload using GPS distance, sprint count,
and heart-rate recovery. Match data captures passes, tackles, shot accuracy,
and possession patterns. Coaches use these metrics to plan training intensity
and injury prevention. Video analysis identifies tactical gaps, pressing triggers,
and set-piece efficiency over multiple matches.
"""

CORPUS_MODIFIED = """
An HR team defines job roles, screens resumes, and conducts interviews to evaluate
skills and cultural fit. Onboarding includes documentation, policy orientation, and
training plans for new hires. Performance appraisal uses goals, feedback, and
competency ratings to guide promotions. Workforce planning tracks attrition, payroll
budgets, and employee engagement.
"""

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text.split()

def build_dataset(tokens, prefix):
    vocab = Counter(tokens)
    word2id = {w: i for i, w in enumerate(vocab)}

    with open(f"vocab_{prefix}.txt", "w") as f:
        for w, i in word2id.items():
            f.write(f"{w}\t{i}\t{vocab[w]}\n")

    cbow_data = []
    for i in range(len(tokens)):
        context = []
        for j in range(-WINDOW_SIZE, WINDOW_SIZE + 1):
            if j != 0 and 0 <= i + j < len(tokens):
                context.append(word2id[tokens[i + j]])
        if len(context) == 2 * WINDOW_SIZE:
            cbow_data.append((context, word2id[tokens[i]]))

    with open(f"cbow_{prefix}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["context", "target"])
        for c, t in cbow_data:
            writer.writerow([" ".join(map(str, c)), t])

tokens_orig = preprocess(CORPUS_ORIGINAL)
tokens_mod = preprocess(CORPUS_MODIFIED)

build_dataset(tokens_orig, "original")
build_dataset(tokens_mod, "modified")

print("Original and modified datasets generated.")