import os
from hmm_model import HangmanHMM
from rl_environment import HangmanEnvironment
from rl_agent import QLearningAgent

# Load HMM
hmm_path = os.path.join("models", "trained_hmm.pkl")
print("Loading HMM model...")
hmm_model = HangmanHMM()
hmm_model.load(hmm_path)

# Check if new features are loaded
print(f"\n🔍 Model Feature Check:")
print(f"   First letter freq loaded: {len(hmm_model.first_letter_freq)} lengths")
print(f"   Last letter freq loaded: {len(hmm_model.last_letter_freq)} lengths")
print(f"   Pattern cache: {len(hmm_model.pattern_cache)} entries")

# Test on specific failures
test_words = ["JANET", "GUILELESS", "MARMAR", "WUSP", "COMIC", "BROLGA"]

print(f"\n🧪 Testing problematic words:\n")

for word in test_words:
    print(f"Testing: {word}")
    env = HangmanEnvironment([word], max_attempts=12)
    env.reset(target_word=word)
    
    guessed = set()
    steps = 0
    
    while "_" in env.current_state and steps < 26:
        state = env.get_state()
        
        # Get prediction with debug info
        letter = hmm_model.predict_letter(state, guessed)
        
        # Show first few predictions
        if steps < 5:
            print(f"  Step {steps+1}: Pattern='{state}' → Predicted '{letter}'")
        
        if not letter:
            break
            
        guessed.add(letter)
        env.step(letter)
        steps += 1
    
    result = "✅ WON" if "_" not in env.current_state else "❌ LOST"
    missing = [c for c in word if c not in guessed]
    print(f"  {result} in {steps} steps | Missing: {missing}\n")

print(f"\n📊 Cache Statistics:")
print(f"   Hits: {hmm_model.cache_hits}")
print(f"   Misses: {hmm_model.cache_misses}")
print(f"   Hit Rate: {hmm_model.cache_hits/(hmm_model.cache_hits+hmm_model.cache_misses)*100:.1f}%" if hmm_model.cache_misses > 0 else "N/A")