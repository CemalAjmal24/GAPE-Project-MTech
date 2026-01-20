## Custom Word Embedding using CBOW and Skip-gram (Keras)

### Steps to Run
1. Generate vocabulary and datasets:
python dataset_builder.py

2. Train CBOW:
python train_cbow.py --epochs 200 --lr 0.01

3. Train Skip-gram:
python train_skipgram.py --epochs 200 --lr 0.01

4. Evaluate embeddings:
python evaluate_embeddings.py


### Notes
- Embedding dimension fixed at 10
- Context window size fixed at 4
- One-hot vectors used as inputs
- No pre-trained embeddings