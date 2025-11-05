import numpy as np
import os
from hmm_model import HangmanHMM
from rl_environment import HangmanEnvironment
from rl_agent import QLearningAgent

# Load data and HMM
data_path = os.path.join("data", "corpus.txt")
print(f"Loading training data from {data_path}...")

with open(data_path, "r") as f:
    train_words = [w.strip() for w in f if w.strip()]

print(f"Loaded {len(train_words)} training words")

# Load HMM model
hmm_path = os.path.join("models", "trained_hmm.pkl")
print(f"Loading HMM model from {hmm_path}...")
hmm_model = HangmanHMM()
hmm_model.load(hmm_path)

# Initialize environment and agent with updated parameters
env = HangmanEnvironment(train_words, max_attempts=12)  # More attempts
agent = QLearningAgent(hmm_model=hmm_model, epsilon=0.03, use_hmm_weight=0.95)  # Trust HMM even more

# Training loop
EPISODES = 2000  # More episodes for better learning
print(f"\nStarting training for {EPISODES} episodes...")
print("=" * 60)

wins = 0
rewards_history = []

for ep in range(1, EPISODES + 1):
    state = env.reset()
    done = False
    total_reward = 0
    steps = 0

    while not done and steps < 26:  # Max 26 letters
        action = agent.choose_action(state, training=True)
        next_state, reward, done, _ = env.step(action)
        agent.update_q(state, action, reward, next_state)
        total_reward += reward
        state = next_state
        steps += 1
    
    if env.won:
        wins += 1
    
    rewards_history.append(total_reward)

    if ep % 200 == 0:
        recent_wins = sum([1 for i in range(max(0, ep-200), ep) if rewards_history[i] > 0])
        win_rate = recent_wins / 200 * 100
        avg_reward = np.mean(rewards_history[-200:])
        print(f"Episode {ep:4d} | Reward: {total_reward:6.2f} | Win Rate (last 200): {win_rate:5.1f}% | Avg Reward: {avg_reward:6.2f}")

print("=" * 60)
print(f"Training complete! Total wins: {wins}/{EPISODES} ({wins/EPISODES*100:.1f}%)")

# Save agent
os.makedirs("models", exist_ok=True)
agent_path = os.path.join("models", "trained_agent.pkl")
agent.save(agent_path)

print(f"✅ Agent saved to {agent_path}")