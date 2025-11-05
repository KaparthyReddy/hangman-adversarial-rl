import os
from hmm_model import HangmanHMM
from rl_environment import HangmanEnv
from rl_agent import QLearningAgent

# Load test data
test_path = os.path.join("data", "test.txt")
with open(test_path) as f:
    test_words = [w.strip().lower() for w in f if w.strip().isalpha()]

print(f"Loaded {len(test_words)} test words")

# Load HMM model
hmm = HangmanHMM()
hmm.load(os.path.join("models", "trained_hmm.pkl"))

# Load RL agent
agent = QLearningAgent(hmm_model=hmm)
best_path = os.path.join("models", "best_rl_agent.pkl")
trained_path = os.path.join("models", "trained_rl_agent.pkl")

if os.path.exists(best_path):
    agent.load(best_path)
    print("✅ Loaded BEST RL agent model")
elif os.path.exists(trained_path):
    agent.load(trained_path)
    print("✅ Loaded trained RL agent model")
else:
    print("⚠️ No trained model found. Using untrained agent.")

# Evaluation environment
env = HangmanEnv(test_words, max_lives=6)
wins = 0
total_guesses = 0
total_score = 0
results = {}

print("\nStarting evaluation with 6 lives...")
print("=" * 60)

for i, word in enumerate(test_words, 1):
    env.word = word
    env.pattern = ["_"] * len(word)
    env.wrong_letters.clear()
    env.lives = 6
    env.done = False
    env.won = False
    state = env.get_state()
    steps = 0
    
    while not env.done and steps < 26:
        action = agent.choose_action(state, training=False)
        state, _, done, _ = env.step(action)
        steps += 1
    
    total_guesses += steps
    l = len(word)
    results.setdefault(l, {'wins': 0, 'total': 0})
    results[l]['total'] += 1
    
    # Calculate score for this word
    if env.won:
        wins += 1
        results[l]['wins'] += 1
        # Score = length of word + lives remaining (max 6)
        word_score = len(word) + env.lives
        total_score += word_score
    else:
        # No score for failed words
        word_score = 0
    
    if i % 200 == 0:
        current_acc = wins / i * 100
        avg_guesses = total_guesses / i
        avg_score = total_score / i
        print(f"{i:4d}/{len(test_words)} | Accuracy: {current_acc:5.2f}% | "
              f"Avg guesses: {avg_guesses:4.1f} | Avg score: {avg_score:5.2f}")

print("=" * 60)
print(f"✅ Evaluation complete!")
print()

# Calculate final metrics
accuracy = wins / len(test_words) * 100
avg_guesses = total_guesses / len(test_words)
avg_score = total_score / len(test_words)

print(f"RESULTS:")
print(f"  Accuracy:     {accuracy:5.2f}% ({wins}/{len(test_words)})")
print(f"  Avg Guesses:  {avg_guesses:5.2f}")
print(f"  Total Score:  {total_score}")
print(f"  Average Score: {avg_score:5.2f}")
print("=" * 60)

print("\nPerformance by word length:")
print(f"{'Length':<8} {'Accuracy':<12} {'Count':<10}")
print("-" * 32)
for l in sorted(results):
    s = results[l]
    acc = 100 * s['wins'] / s['total'] if s['total'] else 0
    print(f"{l:2d}       {acc:5.2f}%       {s['wins']:3d}/{s['total']:3d}")
print("=" * 60)

# Summary statement
if accuracy >= 70:
    print(f"✅ SUCCESS! Test accuracy {accuracy:.2f}% meets the 70% target!")
else:
    print(f"⚠️ Test accuracy {accuracy:.2f}% is below the 70% target.")

print(f"\nFinal Score: {total_score} (Average: {avg_score:.2f} per word)")