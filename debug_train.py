from collections import defaultdict

# Test if the initialization works
first_letter_freq = defaultdict(lambda: defaultdict(int))

# Try adding data
first_letter_freq[5]['H'] += 1
first_letter_freq[5]['W'] += 1
first_letter_freq[6]['T'] += 1

print(f"Test dict: {len(first_letter_freq)} lengths")
print(f"Contents: {dict(first_letter_freq)}")

# Now test with actual training
from hmm_model import HangmanHMM

hmm = HangmanHMM()
print(f"\nAfter init:")
print(f"  first_letter_freq type: {type(hmm.first_letter_freq)}")
print(f"  first_letter_freq len: {len(hmm.first_letter_freq)}")

# Train on small sample
test_words = ["HELLO", "WORLD", "TEST", "JANET", "GUILELESS"]
print(f"\nTraining on {len(test_words)} words...")

for word in test_words:
    word = word.upper()
    length = len(word)
    
    if len(word) > 0 and word[0].isalpha():
        print(f"  Adding {word[0]} for length {length}")
        hmm.first_letter_freq[length][word[0]] += 1
    
    if len(word) > 1 and word[-1].isalpha():
        hmm.last_letter_freq[length][word[-1]] += 1

print(f"\nAfter manual training:")
print(f"  first_letter_freq len: {len(hmm.first_letter_freq)}")
print(f"  Contents: {dict(hmm.first_letter_freq)}")

# Now try the actual train method
hmm2 = HangmanHMM()
hmm2.train(test_words)

print(f"\nAfter train() method:")
print(f"  first_letter_freq len: {len(hmm2.first_letter_freq)}")
if len(hmm2.first_letter_freq) > 0:
    print(f"  Contents: {dict(hmm2.first_letter_freq)}")
else:
    print(f"  ⚠️ EMPTY! Something wrong with train()")
    
# Check if it's the save/load that breaks
import os
import pickle

test_path = "test_model.pkl"
if os.path.exists(test_path):
    os.remove(test_path)

print(f"\nTesting save/load...")
hmm2.save(test_path)

hmm3 = HangmanHMM()
hmm3.load(test_path)

print(f"  After load: {len(hmm3.first_letter_freq)} lengths")
if len(hmm3.first_letter_freq) > 0:
    print(f"  ✅ Save/load works!")
else:
    print(f"  ⚠️ Save/load broke it!")

os.remove(test_path)