import os
import numpy as np
from hmm_model import HangmanHMM
from rl_environment import HangmanEnv
from rl_agent import QLearningAgent

# Load corpus
data_path = os.path.join("data", "corpus.txt")
with open(data_path) as f:
    words = [w.strip().lower() for w in f if 3 <= len(w.strip()) <= 12 and w.strip().isalpha()]

print(f"Loaded {len(words)} training words (length 3-12)")

# Split into training and validation
np.random.seed(42)
np.random.shuffle(words)
split_idx = int(0.85 * len(words))
train_words = words[:split_idx]
val_words = words[split_idx:]

print(f"Training on {len(train_words)} words, validating on {len(val_words)} words")

# Train or load HMM
hmm_path = os.path.join("models", "trained_hmm.pkl")
hmm = HangmanHMM()

if os.path.exists(hmm_path):
    hmm.load(hmm_path)
    print("Loaded existing HMM model.")
else:
    print("Training HMM model on corpus...")
    hmm.train(words)
    os.makedirs("models", exist_ok=True)
    hmm.save(hmm_path)
    print("✅ HMM model trained and saved.")

# Initialize environment and agent with 6 lives
env = HangmanEnv(train_words, max_lives=6)
agent = QLearningAgent(hmm_model=hmm, epsilon=0.12, hmm_weight=0.92, alpha=0.12, gamma=0.95)

# Training configuration
EPISODES = 60000
VALIDATION_INTERVAL = 3000
SAVE_INTERVAL = 6000

print(f"\nTraining for {EPISODES} episodes with max 6 lives...")
print("=" * 60)

best_val_acc = 0
wins = 0
recent_wins = 0
recent_window = 500
training_accuracies = []

for ep in range(1, EPISODES + 1):
    state = env.reset()
    done = False
    total_reward = 0
    steps = 0
    
    while not done and steps < 26:
        action = agent.choose_action(state, ep, EPISODES, training=True)
        next_state, reward, done, _ = env.step(action)
        agent.update_q(state, action, reward, next_state)
        total_reward += reward
        state = next_state
        steps += 1
    
    if env.won:
        wins += 1
        recent_wins += 1
    
    # Track recent performance
    if ep % recent_window == 0:
        recent_acc = recent_wins / recent_window
        training_accuracies.append(recent_acc)
        print(f"Episode {ep:6d} | Recent {recent_window} acc: {recent_acc*100:5.2f}% | "
              f"Overall: {wins/ep*100:5.2f}% | Avg reward: {total_reward:6.2f}")
        recent_wins = 0
    
    # Validation
    if ep % VALIDATION_INTERVAL == 0:
        print(f"\n{'='*60}")
        print(f"Running validation at episode {ep}...")
        val_env = HangmanEnv(val_words, max_lives=6)
        val_wins = 0
        val_samples = min(600, len(val_words))
        val_subset = np.random.choice(val_words, val_samples, replace=False)
        
        for val_word in val_subset:
            val_env.word = val_word
            val_env.pattern = ["_"] * len(val_word)
            val_env.wrong_letters = set()
            val_env.lives = 6
            val_env.done = False
            val_env.won = False
            
            state = val_env.get_state()
            steps = 0
            while not val_env.done and steps < 26:
                action = agent.choose_action(state, training=False)
                next_state, _, done, _ = val_env.step(action)
                state = next_state
                steps += 1
            
            if val_env.won:
                val_wins += 1
        
        val_acc = val_wins / val_samples
        print(f"Validation accuracy: {val_acc*100:.2f}% ({val_wins}/{val_samples})")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            agent.save(os.path.join("models", "best_rl_agent.pkl"))
            print(f"✅ New best model saved! (val_acc: {val_acc*100:.2f}%)")
        
        print(f"{'='*60}\n")
    
    # Periodic save
    if ep % SAVE_INTERVAL == 0:
        agent.save(os.path.join("models", "trained_rl_agent.pkl"))

print("=" * 60)
print(f"Training complete!")
print(f"Total wins: {wins}/{EPISODES} ({wins/EPISODES*100:.2f}%)")
print(f"Best validation accuracy: {best_val_acc*100:.2f}%")

# Check if training accuracy meets requirement
avg_recent_acc = np.mean(training_accuracies[-5:]) if len(training_accuracies) >= 5 else wins/EPISODES
print(f"Average recent training accuracy: {avg_recent_acc*100:.2f}%")

if avg_recent_acc >= 0.95:
    print("✅ Training accuracy requirement met (>95%)")
else:
    print(f"⚠️ Training accuracy below target: {avg_recent_acc*100:.2f}% < 95%")

# Final save
os.makedirs("models", exist_ok=True)
agent.save(os.path.join("models", "trained_rl_agent.pkl"))
print("✅ Final RL agent saved to models/trained_rl_agent.pkl")
print("✅ Best model saved to models/best_rl_agent.pkl")