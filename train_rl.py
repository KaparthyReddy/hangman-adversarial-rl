import os
import random
from hmm_model import HangmanHMM
from rl_environment import HangmanEnv
from rl_agent import QLearningAgent

# Load HMM model
hmm_path = os.path.join("models", "trained_hmm.pkl")
if not os.path.exists(hmm_path):
    print("Error: Trained HMM model not found. Run train_hmm.py first.")
    exit(1)

print("Loading HMM model...")
hmm_model = HangmanHMM()
hmm_model.load(hmm_path)

# Load training data
train_path = os.path.join("data", "corpus.txt")
with open(train_path) as f:
    train_words = [w.strip().lower() for w in f if w.strip().isalpha()]

print(f"Loaded {len(train_words)} training words")

# Split into train and validation
random.seed(42)
random.shuffle(train_words)
val_size = min(2000, len(train_words) // 5)
val_words = train_words[:val_size]
train_words = train_words[val_size:]

print(f"Training set: {len(train_words)} words")
print(f"Validation set: {len(val_words)} words")

# Initialize agent
agent = QLearningAgent(
    hmm_model=hmm_model,
    alpha=0.1,
    gamma=0.95,
    epsilon=0.2,
    hmm_weight=0.92
)

# Training parameters
NUM_EPISODES = 3000
MAX_STEPS = 26
EVAL_INTERVAL = 200

best_val_acc = 0
os.makedirs("models", exist_ok=True)

print("\n" + "="*60)
print("Starting RL Training")
print("="*60)

for episode in range(1, NUM_EPISODES + 1):
    # Sample random word
    word = random.choice(train_words)
    env = HangmanEnv([word], max_lives=6)
    state = env.reset()
    
    episode_reward = 0
    steps = 0
    
    while not env.done and steps < MAX_STEPS:
        # Choose action
        action = agent.choose_action(state, episode, NUM_EPISODES, training=True)
        
        # Take step
        next_state, reward, done, info = env.step(action)
        episode_reward += reward
        
        # Update Q-table
        agent.update_q(state, action, reward, next_state if not done else None)
        
        state = next_state
        steps += 1
    
    # Validation evaluation
    if episode % EVAL_INTERVAL == 0:
        # Evaluate on validation set
        val_wins = 0
        for val_word in val_words:
            env = HangmanEnv([val_word], max_lives=6)
            state = env.reset()
            val_steps = 0
            
            while not env.done and val_steps < MAX_STEPS:
                action = agent.choose_action(state, training=False)
                state, _, done, _ = env.step(action)
                val_steps += 1
            
            if env.won:
                val_wins += 1
        
        val_acc = val_wins / len(val_words) * 100
        
        print(f"Episode {episode:4d}/{NUM_EPISODES} | "
              f"Val Accuracy: {val_acc:5.2f}% ({val_wins}/{len(val_words)}) | "
              f"Last Reward: {episode_reward:6.2f} | "
              f"Q-states: {len(agent.q_table)}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            agent.save(os.path.join("models", "best_rl_agent.pkl"))
            print(f"  ✅ New best model saved! (Val Acc: {val_acc:.2f}%)")
        
        # Check if we've reached target
        if val_acc >= 95:
            print(f"\n🎉 Target validation accuracy achieved: {val_acc:.2f}%")
            print("Continuing training to improve further...")

# Save final model
agent.save(os.path.join("models", "trained_rl_agent.pkl"))

print("\n" + "="*60)
print("Training Complete!")
print(f"Best validation accuracy: {best_val_acc:.2f}%")
print(f"Total Q-states learned: {len(agent.q_table)}")
print("="*60)