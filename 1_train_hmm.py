import os
from hmm_model import HangmanHMM

data_path = os.path.join("data", "corpus.txt")
print(f"Loading training data from {data_path}...")

with open(data_path, "r") as f:
    words = [line.strip().lower() for line in f if line.strip().isalpha()]

print(f"Loaded {len(words)} words")

hmm = HangmanHMM()
print("Training HMM model...")
print("  - Computing letter frequencies...")
print("  - Building positional probabilities...")
print("  - Training bigram model...")
print("  - Training trigram model...")
hmm.train(words)

os.makedirs("models", exist_ok=True)
model_path = os.path.join("models", "trained_hmm.pkl")
hmm.save(model_path)

print(f"\n✅ HMM model trained and saved to {model_path}")
print(f"   - Total words: {len(words)}")
print(f"   - Words by length: {len(hmm.words_by_length)} different lengths")
print(f"   - Bigrams: {len(hmm.bigram_probs)}")
print(f"   - Trigrams: {len(hmm.trigram_probs)}")
print(f"   - Pattern matching enabled")
print(f"   - Positional probabilities calculated")
print("\n✅ Ready for RL training!")