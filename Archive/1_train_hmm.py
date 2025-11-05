import os
from hmm_model import HangmanHMM

# Load training data
data_path = os.path.join("data", "corpus.txt")
print(f"Loading training data from {data_path}...")

with open(data_path, "r") as f:
    words = [line.strip() for line in f if line.strip()]

print(f"Loaded {len(words)} words")

# Train HMM
print("Training HMM model...")
hmm = HangmanHMM()
hmm.train(words)

# Save model
os.makedirs("models", exist_ok=True)
model_path = os.path.join("models", "trained_hmm.pkl")
hmm.save(model_path)

print(f"\n✅ Training complete! Model saved to {model_path}")