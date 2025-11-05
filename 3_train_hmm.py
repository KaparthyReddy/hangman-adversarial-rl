import os
from hmm_model import HangmanHMM

data_path = os.path.join("data", "corpus.txt")
print(f"Loading training data from {data_path}...")

with open(data_path, "r") as f:
    words = [line.strip().lower() for line in f if line.strip().isalpha()]

print(f"Loaded {len(words)} words")

hmm = HangmanHMM()
hmm.train(words)

os.makedirs("models", exist_ok=True)
model_path = os.path.join("models", "trained_hmm.pkl")
hmm.save(model_path)

print(f"\n✅ New HMM model trained and saved to {model_path}")