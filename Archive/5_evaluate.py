import os
from hmm_model import HangmanHMM
from rl_environment import HangmanEnvironment
from rl_agent import QLearningAgent

# ---------------------------
# VERIFY FILES
# ---------------------------
required_files = ["hmm_model.py", "rl_environment.py", "rl_agent.py"]
for f in required_files:
    if not os.path.exists(f):
        print(f"Error: Required file missing: {f}")
        exit(1)

# ---------------------------
# LOAD HMM MODEL
# ---------------------------
hmm_path = os.path.join("models", "trained_hmm.pkl")
if not os.path.exists(hmm_path):
    print("Error: Trained HMM model not found. Run 1_train_hmm.py first.")
    exit(1)

print("Loading HMM model...")
hmm_model = HangmanHMM()
hmm_model.load(hmm_path)

# ---------------------------
# LOAD RL AGENT
# ---------------------------
agent_path = os.path.join("models", "trained_agent.pkl")
agent = QLearningAgent(hmm_model=hmm_model, use_hmm_weight=0.95)  # 95% HMM trust for evaluation

if os.path.exists(agent_path):
    print("Loading RL agent...")
    agent.load(agent_path)
else:
    print("Warning: No trained RL agent found. Using HMM-only strategy (this is fine).")

# ---------------------------
# LOAD TEST WORDS
# ---------------------------
test_file = os.path.join("data", "test.txt")
if not os.path.exists(test_file):
    print("Error: test.txt not found in data/ folder.")
    exit(1)

with open(test_file, "r") as f:
    test_words = [w.strip().upper() for w in f.readlines() if w.strip()]

# ---------------------------
# EVALUATION LOOP
# ---------------------------
print(f"\n--- Evaluation Start ({len(test_words)} words) ---\n")
env = HangmanEnvironment(test_words, max_attempts=10)  # More attempts for difficult words
wins = 0
total_steps = 0
MAX_STEPS = 26  # Can't guess more than 26 letters

failures = []

for idx, word in enumerate(test_words, 1):
    if idx % 100 == 0:
        current_acc = wins/idx*100
        print(f"Progress: {idx}/{len(test_words)} words... (Accuracy: {current_acc:.1f}%)")
    
    env.reset(target_word=word)
    done = False
    steps = 0
    guessed_set = set()

    while not done and steps < MAX_STEPS:
        state = env.get_state()
        action = agent.choose_action(state, training=False)
        
        # Safety check: don't guess same letter twice
        if action in guessed_set:
            # Find next unguessed letter
            remaining = [c for c in agent.common_letters if c not in guessed_set]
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
        if len(failures) < 20:  # Collect first 20 failures for analysis
            failures.append({
                'word': word,
                'guessed': sorted(guessed_set),
                'state': env.current_state,
                'attempts_left': env.attempts_left
            })

accuracy = wins / len(test_words) * 100
avg_steps = total_steps / wins if wins > 0 else 0

print(f"\n{'='*60}")
print(f"🏁 Evaluation Complete")
print(f"{'='*60}")
print(f"   Accuracy: {accuracy:.2f}% ({wins}/{len(test_words)})")
print(f"   Avg steps to win: {avg_steps:.2f}")
print(f"   Total failures: {len(test_words) - wins}")

if failures:
    print(f"\n📊 First {len(failures)} failures for analysis:")
    for fail in failures:
        missing = [c for c in fail['word'] if c not in fail['guessed']]
        print(f"   ❌ {fail['word']} → {fail['state']} | Missing: {missing} | Lives left: {fail['attempts_left']}")