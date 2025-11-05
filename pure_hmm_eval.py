import os
from hmm_model import HangmanHMM
from rl_environment import HangmanEnvironment
from rl_agent import QLearningAgent

# Load HMM model
hmm_path = os.path.join("models", "trained_hmm.pkl")
if not os.path.exists(hmm_path):
    print("Error: Trained HMM model not found. Run 1_train_hmm.py first.")
    exit(1)

print("Loading HMM model...")
hmm_model = HangmanHMM()
hmm_model.load(hmm_path)

# Load RL agent
agent_path = os.path.join("models", "trained_agent.pkl")
agent = QLearningAgent(hmm_model=hmm_model, use_hmm_weight=0.99)

if os.path.exists(agent_path):
    print("Loading RL agent...")
    agent.load(agent_path)
    print("✅ Using SMART HYBRID strategy (HMM-dominant with RL backup)")
else:
    print("✅ Using PURE HMM strategy (no RL)")

# Load test words
test_file = os.path.join("data", "test.txt")
if not os.path.exists(test_file):
    print("Error: test.txt not found in data/ folder.")
    exit(1)

with open(test_file, "r") as f:
    test_words = [w.strip().upper() for w in f.readlines() if w.strip()]

# Smart Hybrid evaluation
print(f"\n--- Smart Hybrid Evaluation ({len(test_words)} words) ---\n")

wins = 0
total_steps = 0
MAX_STEPS = 26
failures = []
hmm_decisions = 0
rl_decisions = 0

for idx, word in enumerate(test_words, 1):
    if idx % 100 == 0:
        current_acc = wins/idx*100
        hmm_pct = hmm_decisions / (hmm_decisions + rl_decisions) * 100 if hmm_decisions + rl_decisions > 0 else 0
        print(f"Progress: {idx}/{len(test_words)} words... (Accuracy: {current_acc:.1f}%, HMM: {hmm_pct:.1f}%)")
    
    # Create environment with adaptive attempts
    env = HangmanEnvironment([word], max_attempts=14)
    env.reset(target_word=word)
    
    done = False
    steps = 0
    guessed_set = set()

    while not done and steps < MAX_STEPS:
        state = env.get_state()
        num_revealed = sum(1 for c in state if c != '_')
        
        # SMART STRATEGY: Force HMM for critical positions
        use_hmm = False
        
        # 1. First letter unknown - ALWAYS use HMM
        if state[0] == '_':
            use_hmm = True
        
        # 2. Early game (< 5 guesses) - trust HMM for vowels and first letters
        elif steps < 5:
            use_hmm = True
        
        # 3. Last 1-3 blanks remaining - use HMM for rare letters
        elif state.count('_') <= 3:
            use_hmm = True
        
        # 4. Otherwise use RL agent (which trusts HMM 99% anyway)
        
        if use_hmm:
            action = hmm_model.predict_letter(state, guessed_set)
            hmm_decisions += 1
        else:
            action = agent.choose_action(state, training=False)
            rl_decisions += 1
        
        # Safety check
        if not action or action in guessed_set:
            remaining = [c for c in hmm_model.letter_order if c not in guessed_set]
            if remaining:
                action = remaining[0]
            else:
                break
        
        guessed_set.add(action)
        next_state, reward, done, info = env.step(action)
        steps += 1

    if "_" not in env.current_state:
        wins += 1
        total_steps += steps
    else:
        if len(failures) < 30:
            failures.append({
                'word': word,
                'guessed': sorted(guessed_set),
                'state': env.current_state,
                'attempts_left': env.attempts_left,
                'steps': steps,
                'max_attempts': env.max_attempts
            })

accuracy = wins / len(test_words) * 100
avg_steps = total_steps / wins if wins > 0 else 0
hmm_pct = hmm_decisions / (hmm_decisions + rl_decisions) * 100

print(f"\n{'='*60}")
print(f"🏁 Evaluation Complete")
print(f"{'='*60}")
print(f"   Accuracy: {accuracy:.2f}% ({wins}/{len(test_words)})")
print(f"   Avg steps to win: {avg_steps:.2f}")
print(f"   Total failures: {len(test_words) - wins}")
print(f"   HMM decisions: {hmm_pct:.1f}%")
print(f"   RL decisions: {100-hmm_pct:.1f}%")

if failures:
    print(f"\n📊 First {len(failures)} failures for analysis:")
    for fail in failures:
        missing = [c for c in fail['word'] if c not in fail['guessed']]
        print(f"   ❌ {fail['word']} → {fail['state']} | Missing: {missing} | "
              f"Had {fail['max_attempts']} lives, {fail['attempts_left']} left")

print(f"\n💾 HMM Cache Statistics:")
print(f"   Total predictions: {hmm_model.cache_hits + hmm_model.cache_misses}")
print(f"   Cache hits: {hmm_model.cache_hits}")
if hmm_model.cache_misses > 0:
    print(f"   Cache hit rate: {hmm_model.cache_hits/(hmm_model.cache_hits+hmm_model.cache_misses)*100:.1f}%")