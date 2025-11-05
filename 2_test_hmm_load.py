import os
from hmm_model import HangmanHMM

# Load the trained HMM model
hmm_path = os.path.join("models", "trained_hmm.pkl")
print(f"Loading HMM model from {hmm_path}...")

hmm = HangmanHMM()
hmm.load(hmm_path)

print(f"\nModel Statistics:")
print(f"  Total words trained: {hmm.total_words}")
print(f"  Unique letters: {len(hmm.letter_freq)}")
print(f"  Word length range: {min(hmm.word_lengths.keys())} - {max(hmm.word_lengths.keys())}")

# Test predictions
print("\n" + "="*60)
print("Testing HMM predictions:")
print("="*60)

test_cases = [
    ("_____", set()),  # Empty 5-letter word
    ("A____", set(['A'])),  # Starting with A
    ("_A___", set(['A'])),  # A in second position
    ("__PP_E", set(['P', 'E'])),  # Pattern like APPLE
    ("_O__", set(['O'])),  # 4-letter word with O
]

for pattern, guessed in test_cases:
    prediction = hmm.predict_letter(pattern, guessed)
    print(f"\nPattern: '{pattern}' | Guessed: {sorted(guessed)}")
    print(f"  → Predicted letter: {prediction}")

print("\n✅ HMM test complete!")