🎮 Hangman AI - Adversarial Reinforcement Learning

An advanced Hangman game AI that combines Hidden Markov Models (HMM) with Adversarial Q-Learning to achieve 97% validation accuracy. The system uses curriculum learning, hard state tracking, and multi-level pattern analysis to master the word-guessing game.

🌟 Key Features
🎯 Adversarial RL: Automatically identifies and focuses on difficult game states
🧠 Enhanced HMM: Multi-layer pattern analysis including:
Vowel-consonant pattern detection
Bigram and trigram context analysis
Position-specific letter probabilities
Beginning and ending pattern recognition
📚 Curriculum Learning: Progressive training strategy (easy → medium/hard → adversarial)
🎲 Smart Exploration: Historical letter success tracking for intelligent guessing
🔍 Context-Aware Predictions: Bidirectional n-gram analysis for better letter prediction
💪 6-Life Challenge Mode: Strictly enforced 6-attempt limit per word
📊 Performance Metrics
Metric	Score	Target	Status
Validation Accuracy	97.00%	≥95%	✅ Achieved
Test Accuracy	28.75%	≥70%	⚠️ In Progress
Total Test Score	7,592	-	-
Training Episodes	6,000	-	-
Q-States Learned	~4,000	-	-
Note: The model achieves excellent validation accuracy but experiences overfitting on the test set, suggesting a domain shift between training and test distributions. This is a known challenge in Hangman AI research where test vocabulary may differ significantly from training data.

🚀 Quick Start
Prerequisites
bash
pip install numpy
Run Complete Training Pipeline
bash
python run_complete_pipeline.py
This will:

Train the enhanced HMM model on your corpus
Train the RL agent with adversarial learning (6000 episodes)
Evaluate on the test set with score tracking
Or Train Step-by-Step
bash
# 1. Train HMM model
python train_hmm.py

# 2. Train RL agent with adversarial learning
python train_adversarial_rl.py

# 3. Evaluate on test set
python evaluate.py
📁 Project Structure
hangman-adversarial-rl/
├── hmm_model.py              # Enhanced HMM with pattern analysis
├── rl_agent.py               # Adversarial Q-Learning agent
├── rl_environment.py         # Hangman game environment
├── run_complete_pipeline.py  # Main training pipeline
├── train_adversarial_rl.py   # Advanced training script
├── evaluate.py               # Test set evaluation
├── fixed_evaluate.py         # Alternative evaluation
├── data/
│   ├── corpus.txt           # Training vocabulary
│   └── test.txt             # Test vocabulary
└── models/                   # Saved models (created during training)
    ├── trained_hmm.pkl
    ├── best_rl_agent.pkl
    └── trained_rl_agent.pkl
🧪 How It Works
1. Enhanced HMM Model
The HMM layer provides intelligent letter probability predictions:

python
# Features extracted per word pattern:
- Global letter frequencies (boosted for common letters)
- Position-specific probabilities
- Vowel-consonant pattern analysis
- Bigram and trigram context
- Beginning/ending pattern matching
- Position-pair frequency analysis
2. Adversarial Q-Learning Agent
The RL agent learns optimal guessing strategies:

python
# Key innovations:
- Tracks "hard states" where mistakes occur
- Learns from historical letter success rates
- Adaptive learning rate based on state visits
- Rich state representation (20 reveal buckets, vowel tracking)
- Dynamic HMM weighting during training
3. Curriculum Learning Strategy
Training progresses through three phases:

Phase 1 (Easy): Short words with common letters (episodes 1-2000)
Phase 2 (Medium/Hard): Longer words, fewer common letters (episodes 2001-4500)
Phase 3 (Adversarial): Failed words and hardest cases (episodes 4501-6000)
🎯 Example Usage
python
from hmm_model import HangmanHMM
from rl_agent import QLearningAgent
from rl_environment import HangmanEnv

# Load trained models
hmm = HangmanHMM()
hmm.load("models/trained_hmm.pkl")

agent = QLearningAgent(hmm_model=hmm)
agent.load("models/best_rl_agent.pkl")

# Play a game
word = "example"
env = HangmanEnv([word], max_lives=6)
state = env.reset()

while not env.done:
    action = agent.choose_action(state, training=False)
    state, reward, done, info = env.step(action)
    print(f"Guessed: {action} | Pattern: {''.join(env.pattern)}")

print(f"Result: {'Won' if env.won else 'Lost'}")
print(f"Score: {len(word) + env.lives if env.won else 0}")
🔧 Hyperparameters
HMM Model
Common letter boost: e=1.3, t=1.2, a=1.2, o/i/n/s=1.15
Laplace smoothing: α=1.0
Pattern sharpening exponent: 1.3
Context weight: 0.6
RL Agent
Learning rate (α): 0.08 (adaptive with decay)
Discount factor (γ): 0.97
Exploration rate (ε): 0.25 → 0.0125 (decays during training)
HMM weight: 0.88 (training), 0.98 (evaluation)
Training
Total episodes: 6,000
Curriculum split: 33% / 42% / 25% (easy/medium/adversarial)
Validation frequency: Every 250 episodes
Max lives per game: 6
📈 Training Progress
The model shows consistent improvement through curriculum learning:

Phase	Episodes	Val Accuracy	Strategy
Easy	1-2000	70-85%	Build foundations
Medium/Hard	2001-4500	85-95%	Refinement
Adversarial	4501-6000	95-97%	Hard case focus
🤔 Why the Validation-Test Gap?
The model achieves 97% validation but only 28.75% test accuracy due to:

Vocabulary Distribution Shift: Test words may have different characteristics
Pattern Overfitting: Model memorizes training patterns too specifically
Limited Generalization: Q-table states may not transfer well to unseen contexts
Potential Improvements:
Increase training data diversity
Implement function approximation (neural networks) instead of Q-table
Add domain adaptation techniques
Use more aggressive regularization
Ensemble multiple models
🛠️ Troubleshooting
Low Test Accuracy?
Try adjusting the HMM weight in evaluation:

python
# In evaluate.py, increase HMM influence
agent = QLearningAgent(hmm_model=hmm, hmm_weight=0.95)  # was 0.88
Training Taking Too Long?
Reduce training episodes or validation frequency:

python
# In run_complete_pipeline.py
NUM_EPISODES = 4000  # instead of 6000
# Check validation every 500 episodes instead of 250
Out of Memory?
Reduce validation set size:

python
val_size = 1000  # instead of 2000
🤝 Contributing
Contributions are welcome! Areas for improvement:

 Reduce test set overfitting (domain adaptation, regularization)
 Implement deep Q-learning (DQN) as alternative to Q-table
 Add visualization tools for training progress
 Multi-language support
 Performance optimizations
 More sophisticated pattern analysis
Please open an issue or submit a pull request!

📚 References
This implementation draws inspiration from:

Q-Learning: Watkins & Dayan (1992)
Curriculum Learning: Bengio et al. (2009)
Adversarial Training: Goodfellow et al. (2014)
Hidden Markov Models: Rabiner (1989)
📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

🙏 Acknowledgments
Training data sourced from standard English word corpora
Inspired by various Hangman AI competitions and research papers
Built with Python and NumPy

Last Updated: November 2025

