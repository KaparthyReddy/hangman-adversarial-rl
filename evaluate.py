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
print("Loading HMM model...")
hmm = HangmanHMM()
hmm.load(os.path.join("models", "trained_hmm.pkl"))

# Load RL agent - prioritize best model
agent = QLearningAgent(hmm_model=hmm, hmm_weight=0.88)
best_path = os.path.join("models", "best_rl_agent.pkl")
trained_path = os.path.join("models", "trained_rl_agent.pkl")

if os.path.exists(best_path):
    agent.load(best_path)
    print("✅ Loaded BEST RL agent")
elif os.path.exists(trained_path):
    agent.load(trained_path)
    print("✅ Loaded trained RL agent")
else:
    print("⚠️ No trained agent found. Using HMM only.")

# Evaluation
wins = 0
total_guesses = 0
total_score = 0
results_by_length = {}
detailed_results = []
failures = []

print("\n" + "="*70)
print("🎮 HANGMAN TEST EVALUATION - 6 LIVES MODE")
print("="*70)
print(f"Test set: {len(test_words)} words")
print(f"Max lives: 6")
print("\nStarting evaluation...")
print("="*70)

for i, word in enumerate(test_words, 1):
    env = HangmanEnv([word], max_lives=6)
    state = env.reset()
    steps = 0
    guessed = []
    
    while not env.done and steps < 26:
        action = agent.choose_action(state, training=False)
        guessed.append(action)
        state, _, done, info = env.step(action)
        steps += 1
    
    total_guesses += steps
    word_length = len(word)
    
    # Track by length
    if word_length not in results_by_length:
        results_by_length[word_length] = {'wins': 0, 'total': 0, 'score': 0}
    results_by_length[word_length]['total'] += 1
    
    # Calculate score
    if env.won:
        wins += 1
        results_by_length[word_length]['wins'] += 1
        word_score = len(word) + env.lives
        total_score += word_score
        results_by_length[word_length]['score'] += word_score
    else:
        word_score = 0
        if len(failures) < 100:
            failures.append({
                'word': word,
                'pattern': ''.join(env.pattern),
                'guessed': guessed[:15],
                'lives_left': env.lives,
                'length': len(word)
            })
    
    detailed_results.append({
        'word': word,
        'won': env.won,
        'score': word_score,
        'lives_left': env.lives,
        'guesses': steps
    })
    
    # Progress
    if i % 200 == 0 or i == len(test_words):
        acc = wins / i * 100
        avg_score = total_score / i
        avg_guesses = total_guesses / i
        print(f"{i:4d}/{len(test_words)} | "
              f"Acc: {acc:5.2f}% | "
              f"Avg Score: {avg_score:5.2f} | "
              f"Avg Guesses: {avg_guesses:4.1f} | "
              f"Total: {total_score:6d}")

# Final results
print("\n" + "="*70)
print("🏁 EVALUATION COMPLETE")
print("="*70)

accuracy = wins / len(test_words) * 100
avg_guesses = total_guesses / len(test_words)
avg_score = total_score / len(test_words)

print(f"\n📊 OVERALL RESULTS:")
print(f"  Accuracy:      {accuracy:5.2f}% ({wins}/{len(test_words)})")
print(f"  Avg Guesses:   {avg_guesses:5.2f}")
print(f"  Total Score:   {total_score:,}")
print(f"  Average Score: {avg_score:5.2f} per word")
print(f"  Games Won:     {wins}")
print(f"  Games Lost:    {len(test_words) - wins}")

# Score breakdown
if wins > 0:
    winning_scores = [r['score'] for r in detailed_results if r['won']]
    print(f"\n🎯 WINNING GAMES:")
    print(f"  Best Score:    {max(winning_scores)}")
    print(f"  Worst Score:   {min(winning_scores)}")
    print(f"  Median Score:  {sorted(winning_scores)[len(winning_scores)//2]:.0f}")

print("\n" + "="*70)
print("📈 PERFORMANCE BY WORD LENGTH:")
print("="*70)
print(f"{'Length':<8} {'Accuracy':<12} {'Avg Score':<12} {'Count':<10}")
print("-" * 50)

for length in sorted(results_by_length.keys()):
    stats = results_by_length[length]
    acc = 100 * stats['wins'] / stats['total'] if stats['total'] else 0
    avg_len_score = stats['score'] / stats['wins'] if stats['wins'] else 0
    print(f"{length:2d}       {acc:5.2f}%       "
          f"{avg_len_score:6.2f}      "
          f"{stats['wins']:3d}/{stats['total']:3d}")

print("="*70)

# Target check
print("\n🎯 TARGET EVALUATION:")
if accuracy >= 70:
    print(f"✅ SUCCESS! Test accuracy {accuracy:.2f}% ≥ 70% target!")
else:
    shortfall = 70.0 - accuracy
    print(f"⚠️  Test accuracy {accuracy:.2f}% < 70% target")
    print(f"   Need {shortfall:.2f}% more accuracy")

print(f"\n💯 FINAL SCORE: {total_score:,} points")
print(f"   Average: {avg_score:.2f} points per word")

# Failure analysis
if failures:
    print(f"\n❌ FAILURE ANALYSIS (sample of {len(failures)}):")
    print("-" * 70)
    
    # Group by length
    by_len = {}
    for f in failures:
        l = f['length']
        by_len.setdefault(l, []).append(f)
    
    shown = 0
    for length in sorted(by_len.keys()):
        if shown >= 20:
            break
        print(f"\nLength {length}:")
        for f in by_len[length][:5]:
            if shown >= 20:
                break
            print(f"  {f['word']:15} → {f['pattern']:15} | "
                  f"Guessed: {','.join(f['guessed'][:10])}")
            shown += 1

# Cache stats
if hasattr(hmm, 'cache_hits'):
    print(f"\n💾 CACHE STATISTICS:")
    total_pred = hmm.cache_hits + hmm.cache_misses
    hit_rate = (hmm.cache_hits / total_pred * 100) if total_pred > 0 else 0
    print(f"  Predictions: {total_pred}")
    print(f"  Cache hits:  {hmm.cache_hits} ({hit_rate:.1f}%)")

print("\n" + "="*70)
print("Evaluation complete!")
print("="*70)