import os
from hmm_model import HangmanHMM

# Load training data
data_path = os.path.join("data", "corpus.txt")
print(f"Loading training data from {data_path}...")

with open(data_path, "r") as f:
    words = [line.strip() for line in f if line.strip()]

print(f"Loaded {len(words)} words")

# Train HMM with verification
print("\nTraining HMM model...")
hmm = HangmanHMM()
hmm.train(words)

# VERIFY new features were captured
print(f"\n✅ Training Verification:")
print(f"   Letter freq entries: {len(hmm.letter_freq)}")
print(f"   Word lengths tracked: {len(hmm.word_lengths)}")
print(f"   First letter freq entries: {len(hmm.first_letter_freq)}")
print(f"   Last letter freq entries: {len(hmm.last_letter_freq)}")
print(f"   Double letter patterns: {len(hmm.double_letter_freq)}")
print(f"   Rare letter contexts: {sum(len(v) for v in hmm.rare_letter_contexts.values())}")

# Sample first letter data
if hmm.first_letter_freq:
    sample_length = list(hmm.first_letter_freq.keys())[0]
    print(f"\n   Sample (length {sample_length} first letters):")
    first_letters = sorted(hmm.first_letter_freq[sample_length].items(), key=lambda x: x[1], reverse=True)[:5]
    for letter, count in first_letters:
        print(f"      '{letter}': {count} words")

# Save model
os.makedirs("models", exist_ok=True)
model_path = os.path.join("models", "trained_hmm.pkl")
hmm.save(model_path)

# RELOAD to verify persistence
print(f"\n🔄 Reloading model to verify save/load...")
hmm2 = HangmanHMM()
hmm2.load(model_path)

print(f"   First letter freq after reload: {len(hmm2.first_letter_freq)} lengths")
print(f"   Last letter freq after reload: {len(hmm2.last_letter_freq)} lengths")

if len(hmm2.first_letter_freq) > 0:
    print(f"\n✅ SUCCESS! New features saved and loaded correctly.")
else:
    print(f"\n⚠️  WARNING! Features not persisting properly.")

print(f"\n✅ Training complete! Model saved to {model_path}")