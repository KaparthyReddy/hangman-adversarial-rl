import os
from hmm_model import HangmanHMM
from rl_environment import HangmanEnvironment
from rl_agent import QLearningAgent

# Load HMM model
hmm_path = os.path.join("models", "trained_hmm.pkl")
if not os.path.exists(hmm_path):
    print("Error: Trained HMM model not found. Run training first.")
    exit(1)

print("Loading HMM model...")
hmm_model = HangmanHMM()
hmm_model.load(hmm_path)

# Load RL agent - prioritize best model
agent_path = os.path.join("models", "best_rl_agent.pkl")
if not os.path.exists(agent_path):
    agent_path = os.path.join("models", "trained_rl_agent.pkl")

agent = QLearningAgent(hmm_model=hmm_model, hmm_weight=0.88)

if os.path.exists(agent_path):
    print(f"Loading RL agent from {os.path.basename(agent_path)}...")
    agent.load(agent_path)
else:
    print("Warning: No trained RL agent found. Using HMM-only.")

# Load test words
test_file = os.path.join("data", "test.txt")
if not os.path.exists(test_file):
    print("Error: test.txt not found in data/ folder.")
    exit(1)

with open(test_file, "r") as f:
    test_words = [w.strip().lower() for w in f.readlines() if w.strip()]

# Evaluation with 6 lives
print(f"\n{'='*70}")
print(f"🎮 HANGMAN FIXED EVALUATION - 6 LIVES MODE")
print(f"{'='*70}")
print(f"Test set: {len(test_words)} words")
print(f"Max lives per word: 6")
print(f"\n--- Evaluation Start ---\n")

wins = 0
total_steps = 0
total_score = 0
MAX_STEPS = 26
failures = []
total_wrong_guesses = 0
results_by_length = {}

for idx, word in enumerate(test_words, 1):
    # Create environment with 6 lives
    env = HangmanEnvironment([word], max_lives=6)
    env.reset(target_word=word)
    
    done = False
    steps = 0
    guessed_set = set()

    while not done and steps < MAX_STEPS and env.attempts_left > 0:
        state = env.get_state()
        action = agent.choose_action(state, training=False)
        
        # Prevent duplicate guesses
        if action in guessed_set:
            remaining = [c for c in agent.common_letters if c not in guessed_set]
            if remaining:
                action = remaining[0]
            else:
                break
        
        guessed_set.add(action)
        next_state, reward, done, info = env.step(action)
        steps += 1

    total_steps += steps
    word_length = len(word)
    
    # Track by length
    if word_length not in results_by_length:
        results_by_length[word_length] = {'wins': 0, 'total': 0, 'score': 0}
    results_by_length[word_length]['total'] += 1
    
    # Calculate score
    if "_" not in env.current_state and env.won:
        wins += 1
        results_by_length[word_length]['wins'] += 1
        word_score = len(word) + env.lives
        total_score += word_score
        results_by_length[word_length]['score'] += word_score
    else:
        total_wrong_guesses += env.wrong_guesses
        word_score = 0
        
        if len(failures) < 50:
            missing = [c for c in word if c not in guessed_set]
            failures.append({
                'word': word,
                'guessed': sorted(guessed_set),
                'state': env.current_state,
                'lives_left': env.lives,
                'wrong_guesses': env.wrong_guesses,
                'missing': missing,
                'steps': steps
            })
    
    # Progress update
    if idx % 100 == 0 or idx == len(test_words):
        current_acc = wins/idx*100
        avg_score = total_score/idx
        avg_steps = total_steps/idx
        print(f"{idx:4d}/{len(test_words)} | "
              f"Acc: {current_acc:5.2f}% | "
              f"Avg Score: {avg_score:5.2f} | "
              f"Avg Steps: {avg_steps:4.1f} | "
              f"Total: {total_score:6d}")

# Final statistics
accuracy = wins / len(test_words) * 100
avg_steps = total_steps / len(test_words)
avg_score = total_score / len(test_words)
avg_wrong = total_wrong_guesses / max(1, len(test_words) - wins)

print(f"\n{'='*70}")
print(f"🏁 EVALUATION COMPLETE")
print(f"{'='*70}")
print(f"✅ Accuracy:         {accuracy:.2f}% ({wins}/{len(test_words)})")
print(f"📊 Avg steps:        {avg_steps:.2f}")
print(f"💯 Total Score:      {total_score:,}")
print(f"📈 Average Score:    {avg_score:.2f} per word")
print(f"❌ Total failures:   {len(test_words) - wins}")
if len(test_words) > wins:
    print(f"💀 Avg wrong/fail:   {avg_wrong:.2f}")

# Performance by length
print(f"\n{'='*70}")
print(f"📊 PERFORMANCE BY WORD LENGTH")
print(f"{'='*70}")
print(f"{'Length':<8} {'Accuracy':<12} {'Avg Score':<12} {'Count':<10}")
print("-" * 50)
for length in sorted(results_by_length.keys()):
    stats = results_by_length[length]
    acc = 100 * stats['wins'] / stats['total'] if stats['total'] else 0
    avg_len_score = stats['score'] / stats['wins'] if stats['wins'] else 0
    print(f"{length:2d}       {acc:5.2f}%       "
          f"{avg_len_score:6.2f}      "
          f"{stats['wins']:3d}/{stats['total']:3d}")

# Target check
print(f"\n{'='*70}")
print("🎯 TARGET EVALUATION")
print(f"{'='*70}")
if accuracy >= 70.0:
    print(f"🎉 TARGET ACHIEVED! Accuracy {accuracy:.2f}% ≥ 70%")
else:
    shortfall = 70.0 - accuracy
    print(f"⚠️  Target not reached. Need {shortfall:.2f}% more accuracy")

print(f"\n💯 FINAL SCORE: {total_score:,} points")
print(f"   Average: {avg_score:.2f} points per word")

# Failure analysis
if failures:
    print(f"\n{'='*70}")
    print(f"📊 FAILURE ANALYSIS (First {min(len(failures), 20)} failures)")
    print(f"{'='*70}")
    for i, fail in enumerate(failures[:20], 1):
        print(f"{i:2d}. {fail['word']:15} → {fail['state']:15} | "
              f"Missing: {', '.join(fail['missing'][:5]):12} | "
              f"Wrong: {fail['wrong_guesses']}/6")

# Cache statistics
if hasattr(hmm_model, 'cache_hits') and hasattr(hmm_model, 'cache_misses'):
    print(f"\n{'='*70}")
    print(f"💾 CACHE STATISTICS")
    print(f"{'='*70}")
    total_predictions = hmm_model.cache_hits + hmm_model.cache_misses
    hit_rate = (hmm_model.cache_hits / total_predictions * 100) if total_predictions > 0 else 0
    print(f"Total predictions: {total_predictions:,}")
    print(f"Cache hits:        {hmm_model.cache_hits:,} ({hit_rate:.1f}%)")
    print(f"Cache misses:      {hmm_model.cache_misses:,}")

print(f"\n{'='*70}")
print("Evaluation complete!")
print(f"{'='*70}")