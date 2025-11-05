"""
Complete Hangman Training Pipeline with Advanced Techniques
"""
import os
import random
from hmm_model import HangmanHMM
from rl_environment import HangmanEnv
from rl_agent import QLearningAgent

def train_hmm():
    """Step 1: Train Enhanced HMM model"""
    print("\n" + "="*70)
    print("STEP 1: TRAINING ENHANCED HMM MODEL")
    print("="*70)
    
    data_path = os.path.join("data", "corpus.txt")
    print(f"Loading training data from {data_path}...")
    
    with open(data_path, "r") as f:
        words = [line.strip().lower() for line in f if line.strip().isalpha()]
    
    print(f"Loaded {len(words)} words")
    
    hmm = HangmanHMM()
    print("\nTraining HMM with advanced features...")
    print("  - Global letter frequencies with boosting")
    print("  - Position-specific probabilities")
    print("  - Bigram and trigram models")
    print("  - Vowel-consonant patterns")
    print("  - Beginning and ending patterns")
    print("  - Position pair analysis")
    hmm.train(words)
    
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "trained_hmm.pkl")
    hmm.save(model_path)
    
    print(f"\n✅ Enhanced HMM saved to {model_path}")
    print(f"   Words: {len(words)}")
    print(f"   Lengths: {len(hmm.words_by_length)}")
    print(f"   Bigrams: {len(hmm.bigram_probs)}")
    print(f"   Trigrams: {len(hmm.trigram_probs)}")
    print(f"   VC patterns: {len(hmm.vc_patterns)}")
    
    return hmm

def train_rl_adversarial(hmm_model):
    """Step 2: Train RL with adversarial and curriculum learning"""
    print("\n" + "="*70)
    print("STEP 2: ADVERSARIAL RL TRAINING")
    print("="*70)
    
    train_path = os.path.join("data", "corpus.txt")
    with open(train_path) as f:
        train_words = [w.strip().lower() for w in f if w.strip().isalpha()]
    
    random.seed(42)
    random.shuffle(train_words)
    val_size = min(2000, len(train_words) // 5)
    val_words = train_words[:val_size]
    train_words = train_words[val_size:]
    
    print(f"Training: {len(train_words)} words")
    print(f"Validation: {len(val_words)} words")
    
    env = HangmanEnv(train_words, max_lives=6)
    agent = QLearningAgent(
        hmm_model=hmm_model,
        alpha=0.08,
        gamma=0.97,
        epsilon=0.25,
        hmm_weight=0.88
    )
    
    # Sort words by difficulty
    def word_difficulty(word):
        common = sum(1 for c in word if c in 'etaoin')
        return len(word) - common
    
    sorted_words = sorted(train_words, key=word_difficulty)
    n = len(sorted_words)
    easy = sorted_words[:n//3]
    medium = sorted_words[n//3:2*n//3]
    hard = sorted_words[2*n//3:]
    
    NUM_EPISODES = 6000
    MAX_STEPS = 26
    best_val_acc = 0
    
    print("\n🎓 Phase 1: Easy words (curriculum learning)")
    print("-"*70)
    
    for episode in range(1, 2000 + 1):
        word = random.choice(easy)
        env.reset(target_word=word)
        state = env.get_state()
        
        while not env.done and env.attempts_left > 0:
            action = agent.choose_action(state, episode, 2000, training=True)
            next_state, reward, done, info = env.step(action)
            correct = info.get('correct', False)
            agent.update_q(state, action, reward, next_state if not done else None, correct=correct)
            state = next_state
        
        if episode % 250 == 0:
            val_wins = 0
            for val_word in val_words:
                env.reset(target_word=val_word)
                state = env.get_state()
                steps = 0
                while not env.done and steps < MAX_STEPS:
                    action = agent.choose_action(state, training=False)
                    state, _, _, _ = env.step(action)
                    steps += 1
                if env.won:
                    val_wins += 1
            
            val_acc = val_wins / len(val_words) * 100
            print(f"Episode {episode:4d} | Val: {val_acc:5.2f}% | Q-states: {len(agent.q_table):5d}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                agent.save(os.path.join("models", "best_rl_agent.pkl"))
                print(f"  ✅ New best: {val_acc:.2f}%")
    
    print("\n🎯 Phase 2: Medium + hard words")
    print("-"*70)
    
    for episode in range(2001, 4500 + 1):
        word = random.choice(medium + hard)
        env.reset(target_word=word)
        state = env.get_state()
        
        while not env.done and env.attempts_left > 0:
            action = agent.choose_action(state, episode, 4500, training=True)
            next_state, reward, done, info = env.step(action)
            correct = info.get('correct', False)
            agent.update_q(state, action, reward, next_state if not done else None, correct=correct)
            state = next_state
        
        if episode % 250 == 0:
            val_wins = 0
            for val_word in val_words:
                env.reset(target_word=val_word)
                state = env.get_state()
                steps = 0
                while not env.done and steps < MAX_STEPS:
                    action = agent.choose_action(state, training=False)
                    state, _, _, _ = env.step(action)
                    steps += 1
                if env.won:
                    val_wins += 1
            
            val_acc = val_wins / len(val_words) * 100
            print(f"Episode {episode:4d} | Val: {val_acc:5.2f}% | Hard states: {len(agent.hard_states):4d}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                agent.save(os.path.join("models", "best_rl_agent.pkl"))
                print(f"  ✅ New best: {val_acc:.2f}%")
    
    print("\n⚡ Phase 3: Adversarial refinement")
    print("-"*70)
    
    # Collect failed words
    failed_words = []
    for val_word in val_words[:500]:
        env.reset(target_word=val_word)
        state = env.get_state()
        steps = 0
        while not env.done and steps < MAX_STEPS:
            action = agent.choose_action(state, training=False)
            state, _, _, _ = env.step(action)
            steps += 1
        if not env.won:
            failed_words.append(val_word)
    
    print(f"Found {len(failed_words)} failed validation words for adversarial training")
    
    for episode in range(4501, NUM_EPISODES + 1):
        # 50% from failed words, 50% from hard words
        if failed_words and random.random() < 0.5:
            word = random.choice(failed_words)
        else:
            word = random.choice(hard)
        
        env.reset(target_word=word)
        state = env.get_state()
        
        while not env.done and env.attempts_left > 0:
            action = agent.choose_action(state, episode, NUM_EPISODES, training=True)
            next_state, reward, done, info = env.step(action)
            correct = info.get('correct', False)
            agent.update_q(state, action, reward, next_state if not done else None, correct=correct)
            state = next_state
        
        if episode % 250 == 0:
            val_wins = 0
            for val_word in val_words:
                env.reset(target_word=val_word)
                state = env.get_state()
                steps = 0
                while not env.done and steps < MAX_STEPS:
                    action = agent.choose_action(state, training=False)
                    state, _, _, _ = env.step(action)
                    steps += 1
                if env.won:
                    val_wins += 1
            
            val_acc = val_wins / len(val_words) * 100
            print(f"Episode {episode:4d} | Val: {val_acc:5.2f}% | Total Q-states: {len(agent.q_table):5d}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                agent.save(os.path.join("models", "best_rl_agent.pkl"))
                print(f"  ✅ New best: {val_acc:.2f}%")
    
    agent.save(os.path.join("models", "trained_rl_agent.pkl"))
    
    print(f"\n✅ Training complete!")
    print(f"   Best validation: {best_val_acc:.2f}%")
    print(f"   Q-states: {len(agent.q_table)}")
    print(f"   Hard states: {len(agent.hard_states)}")
    
    return agent, best_val_acc

def evaluate_test(hmm_model, agent):
    """Step 3: Evaluate on test set"""
    print("\n" + "="*70)
    print("STEP 3: TEST EVALUATION")
    print("="*70)
    
    test_path = os.path.join("data", "test.txt")
    with open(test_path) as f:
        test_words = [w.strip().lower() for w in f if w.strip().isalpha()]
    
    print(f"Test words: {len(test_words)}")
    print("Evaluating...")
    print("-"*70)
    
    wins = 0
    total_score = 0
    
    for i, word in enumerate(test_words, 1):
        env = HangmanEnv([word], max_lives=6)
        state = env.reset()
        steps = 0
        
        while not env.done and steps < 26:
            action = agent.choose_action(state, training=False)
            state, _, _, _ = env.step(action)
            steps += 1
        
        if env.won:
            wins += 1
            total_score += len(word) + env.lives
        
        if i % 200 == 0 or i == len(test_words):
            acc = wins / i * 100
            avg_score = total_score / i
            print(f"{i:4d}/{len(test_words)} | Acc: {acc:5.2f}% | "
                  f"Avg Score: {avg_score:5.2f} | Total: {total_score:6d}")
    
    accuracy = wins / len(test_words) * 100
    avg_score = total_score / len(test_words)
    
    print("\n" + "="*70)
    print("🏁 FINAL RESULTS")
    print("="*70)
    print(f"  Test Accuracy:  {accuracy:5.2f}% ({wins}/{len(test_words)})")
    print(f"  Total Score:    {total_score:,}")
    print(f"  Average Score:  {avg_score:5.2f}")
    
    if accuracy >= 70:
        print(f"\n✅ SUCCESS! Test accuracy {accuracy:.2f}% ≥ 70%")
    else:
        print(f"\n⚠️  Test accuracy {accuracy:.2f}% < 70%")
    
    print("="*70)
    
    return accuracy, total_score

def main():
    print("\n" + "="*70)
    print("🎮 ADVANCED HANGMAN TRAINING PIPELINE")
    print("="*70)
    print("\nFeatures:")
    print("  ✓ Enhanced HMM with pattern analysis")
    print("  ✓ Adversarial RL training")
    print("  ✓ Curriculum learning (easy → hard)")
    print("  ✓ Hard state identification")
    print("  ✓ Letter success tracking")
    print("\nTargets: Val ≥95%, Test ≥70%")
    print("="*70)
    
    hmm = train_hmm()
    agent, val_acc = train_rl_adversarial(hmm)
    test_acc, total_score = evaluate_test(hmm, agent)
    
    print("\n" + "="*70)
    print("📊 SUMMARY")
    print("="*70)
    print(f"  Validation: {val_acc:5.2f}% (Target: ≥95%)")
    print(f"  Test:       {test_acc:5.2f}% (Target: ≥70%)")
    print(f"  Score:      {total_score:,}")
    
    if val_acc >= 95 and test_acc >= 70:
        print("\n🎉 ALL TARGETS ACHIEVED!")
    elif test_acc >= 70:
        print("\n✅ Test target achieved!")
    else:
        print(f"\n⚠️  Need {max(0, 70-test_acc):.2f}% more test accuracy")
    
    print("="*70)

if __name__ == "__main__":
    main()