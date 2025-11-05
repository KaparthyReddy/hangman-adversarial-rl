import os
import random
import numpy as np
from collections import Counter
from hmm_model import HangmanHMM
from rl_environment import HangmanEnv
from rl_agent import QLearningAgent

def curriculum_learning_train(agent, env, words, num_episodes, eval_words):
    """Train with curriculum learning: start with easier words"""
    # Sort words by difficulty (length and common letters)
    def word_difficulty(word):
        common = sum(1 for c in word if c in 'etaoin')
        return len(word) - common  # Higher = harder
    
    sorted_words = sorted(words, key=word_difficulty)
    
    # Split into difficulty buckets
    n = len(sorted_words)
    easy = sorted_words[:n//3]
    medium = sorted_words[n//3:2*n//3]
    hard = sorted_words[2*n//3:]
    
    best_val_acc = 0
    MAX_STEPS = 26
    
    print("Phase 1: Easy words (33% of training)")
    for episode in range(1, num_episodes // 3 + 1):
        word = random.choice(easy)
        train_episode(agent, env, word, episode, num_episodes // 3, MAX_STEPS)
        
        if episode % 150 == 0:
            val_acc = evaluate(agent, env, eval_words, MAX_STEPS)
            print(f"  Episode {episode:4d} | Val Acc: {val_acc:5.2f}%")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                agent.save(os.path.join("models", "best_rl_agent.pkl"))
    
    print("\nPhase 2: Medium words (33% of training)")
    for episode in range(1, num_episodes // 3 + 1):
        word = random.choice(medium)
        train_episode(agent, env, word, episode + num_episodes // 3, num_episodes, MAX_STEPS)
        
        if episode % 150 == 0:
            val_acc = evaluate(agent, env, eval_words, MAX_STEPS)
            print(f"  Episode {episode + num_episodes//3:4d} | Val Acc: {val_acc:5.2f}%")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                agent.save(os.path.join("models", "best_rl_agent.pkl"))
    
    print("\nPhase 3: Hard words + adversarial (34% of training)")
    for episode in range(1, num_episodes - 2 * (num_episodes // 3) + 1):
        # Mix hard words with adversarial hard states
        if random.random() < 0.7:
            word = random.choice(hard)
        else:
            # Sample from all words with bias toward previously failed
            word = random.choice(words)
        
        train_episode(agent, env, word, episode + 2 * (num_episodes // 3), num_episodes, MAX_STEPS)
        
        if episode % 150 == 0:
            val_acc = evaluate(agent, env, eval_words, MAX_STEPS)
            print(f"  Episode {episode + 2*(num_episodes//3):4d} | Val Acc: {val_acc:5.2f}%")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                agent.save(os.path.join("models", "best_rl_agent.pkl"))
    
    return best_val_acc

def train_episode(agent, env, word, episode, total_episodes, max_steps):
    """Train a single episode"""
    env.reset(target_word=word)
    state = env.get_state()
    
    while not env.done and env.attempts_left > 0:
        action = agent.choose_action(state, episode, total_episodes, training=True)
        next_state, reward, done, info = env.step(action)
        
        # Track if correct for adversarial learning
        correct = info.get('correct', False)
        agent.update_q(state, action, reward, next_state if not done else None, correct=correct)
        
        state = next_state

def evaluate(agent, env, words, max_steps):
    """Quick evaluation"""
    wins = 0
    for word in words:
        env.reset(target_word=word)
        state = env.get_state()
        steps = 0
        
        while not env.done and steps < max_steps:
            action = agent.choose_action(state, training=False)
            state, _, _, _ = env.step(action)
            steps += 1
        
        if env.won:
            wins += 1
    
    return (wins / len(words)) * 100

def experience_replay_train(agent, env, words, num_episodes, eval_words, replay_size=1000):
    """Train with experience replay buffer"""
    replay_buffer = []
    best_val_acc = 0
    MAX_STEPS = 26
    
    print("Training with Experience Replay")
    
    for episode in range(1, num_episodes + 1):
        word = random.choice(words)
        env.reset(target_word=word)
        state = env.get_state()
        
        episode_transitions = []
        
        while not env.done and env.attempts_left > 0:
            action = agent.choose_action(state, episode, num_episodes, training=True)
            next_state, reward, done, info = env.step(action)
            
            # Store transition
            correct = info.get('correct', False)
            episode_transitions.append((state, action, reward, next_state if not done else None, correct))
            
            state = next_state
        
        # Add to replay buffer
        replay_buffer.extend(episode_transitions)
        if len(replay_buffer) > replay_size:
            replay_buffer = replay_buffer[-replay_size:]
        
        # Learn from current episode
        for transition in episode_transitions:
            agent.update_q(*transition)
        
        # Replay past experiences
        if len(replay_buffer) >= 50 and episode % 3 == 0:
            sample_size = min(20, len(replay_buffer))
            samples = random.sample(replay_buffer, sample_size)
            for transition in samples:
                agent.update_q(*transition)
        
        # Evaluate
        if episode % 200 == 0:
            val_acc = evaluate(agent, env, eval_words, MAX_STEPS)
            print(f"Episode {episode:4d} | Val Acc: {val_acc:5.2f}% | "
                  f"Replay Size: {len(replay_buffer)} | Q-states: {len(agent.q_table)}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                agent.save(os.path.join("models", "best_rl_agent.pkl"))
                print(f"  ✅ New best: {val_acc:.2f}%")
    
    return best_val_acc

# Main training script
def main():
    print("="*70)
    print("ADVANCED RL TRAINING WITH ADVERSARIAL LEARNING")
    print("="*70)
    
    # Load HMM
    hmm_path = os.path.join("models", "trained_hmm.pkl")
    if not os.path.exists(hmm_path):
        print("Error: Train HMM first!")
        exit(1)
    
    print("Loading HMM model...")
    hmm_model = HangmanHMM()
    hmm_model.load(hmm_path)
    
    # Load training data
    train_path = os.path.join("data", "corpus.txt")
    with open(train_path) as f:
        train_words = [w.strip().lower() for w in f if w.strip().isalpha()]
    
    # Create validation set
    random.seed(42)
    random.shuffle(train_words)
    val_size = min(2000, len(train_words) // 5)
    val_words = train_words[:val_size]
    train_words = train_words[val_size:]
    
    print(f"Training: {len(train_words)} words")
    print(f"Validation: {len(val_words)} words")
    
    # Initialize environment and agent
    env = HangmanEnv(train_words, max_lives=6)
    agent = QLearningAgent(
        hmm_model=hmm_model,
        alpha=0.08,
        gamma=0.97,
        epsilon=0.25,
        hmm_weight=0.88
    )
    
    # Choose training strategy
    print("\nTraining Strategy: Hybrid (Curriculum + Experience Replay)")
    print("-"*70)
    
    # Phase 1: Curriculum Learning (4000 episodes)
    print("\n🎓 CURRICULUM LEARNING PHASE")
    best_curr = curriculum_learning_train(agent, env, train_words, 4000, val_words)
    
    # Phase 2: Experience Replay (2000 episodes)
    print("\n🔄 EXPERIENCE REPLAY PHASE")
    best_replay = experience_replay_train(agent, env, train_words, 2000, val_words)
    
    best_val_acc = max(best_curr, best_replay)
    
    # Save final model
    agent.save(os.path.join("models", "trained_rl_agent.pkl"))
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Q-states learned: {len(agent.q_table)}")
    print(f"Hard states identified: {len(agent.hard_states)}")
    print("="*70)

if __name__ == "__main__":
    main()