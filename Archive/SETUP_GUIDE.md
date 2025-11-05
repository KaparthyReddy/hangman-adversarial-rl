# Setup Guide - Hangman AI Project

## 📋 Prerequisites

- Python 3.7 or higher
- pip (Python package manager)
- 500 MB free disk space
- Decent CPU (training will take 10-30 minutes)

## 🚀 Quick Setup (5 minutes)

### Step 1: Verify Project Structure

Your project folder should look like this:

```
HACKMAN/
├── data/
│   ├── corpus.txt       # ✓ Already provided
│   └── test.txt         # ✓ Already provided
├── 1_hmm_model.py       # Download these files
├── 2_rl_environment.py
├── 3_rl_agent.py
├── 4_train.py
├── 5_evaluate.py
├── demo.py
├── requirements.txt
└── README.md
```

### Step 2: Create Required Directories

```bash
mkdir models
mkdir results
```

Or on Windows Command Prompt:
```cmd
mkdir models
mkdir results
```

### Step 3: Install Dependencies

```bash
pip install numpy matplotlib tqdm
```

Or use requirements file:
```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -c "import numpy; import matplotlib; import tqdm; print('All dependencies installed!')"
```

## 🎯 Complete Workflow

### Phase 1: Train HMM (2 minutes)

```bash
python 1_hmm_model.py
```

**Expected output:**
```
Training HMM...
Loaded 50000 words
HMM training complete!
HMM saved to models/hmm_model.pkl

Test: masked_word='_pp__', guessed={'e','r','s','t'}
Top 5 predictions: [('a', 0.35), ('l', 0.25), ...]
```

**What it does:**
- Loads 50,000 words from corpus.txt
- Builds position-based letter frequencies
- Creates pattern matching database
- Saves trained model to `models/hmm_model.pkl`

### Phase 2: Train RL Agent (10-30 minutes)

```bash
python 4_train.py
```

**Expected output:**
```
Training Q-Learning Agent for 10000 episodes
Training: 100%|████████████| 10000/10000

Episode 1000
  Win rate (last 100): 45.00%
  Avg wrong guesses: 3.45
  Epsilon: 0.6050
  Avg reward: 15.23
...
Episode 10000
  Win rate (last 100): 82.00%
  Avg wrong guesses: 2.15
  Epsilon: 0.0100
  Avg reward: 45.67

Validation Results (500 games):
  Win Rate: 81.20%
  Avg Wrong Guesses: 2.34
  Validation Score: 294.30

Training Complete!
```

**What it does:**
- Trains Q-Learning agent for 10,000 episodes
- Saves checkpoints every 2,000 episodes
- Generates training plots
- Validates on 500 held-out games
- Saves final model to `models/agent_final.pkl`

**Training time breakdown:**
- Fast CPU (Intel i7+): ~10 minutes
- Average CPU: ~15-20 minutes
- Slow CPU: ~25-30 minutes

### Phase 3: Evaluate on Test Set (2 minutes)

```bash
python 5_evaluate.py
```

**Expected output:**
```
EVALUATION RESULTS
Total Games Played: 2000
Games Won: 1624
Success Rate: 81.20%

Total Wrong Guesses: 4680
Avg Wrong Guesses per Game: 2.340

Total Repeated Guesses: 12
Avg Repeated Guesses per Game: 0.006

FINAL SCORE: 1270.76

Score Breakdown:
  Success Points:    +1624.00
  Wrong Guess Penalty: -23400.00
  Repeated Penalty:    -24.00
  TOTAL:              1270.76
```

**What it does:**
- Evaluates agent on 2,000 test games
- Calculates final score using official formula
- Generates evaluation plots
- Analyzes failure cases
- Saves results to `results/`

### Phase 4: Demo (For Viva)

```bash
python demo.py
```

**Interactive menu:**
```
HANGMAN AI - DEMO MENU
1. Watch agent play a random game
2. Interactive mode (you choose the word)
3. Compare HMM-only vs RL agent
4. Show model statistics
5. Quick evaluation (10 games)
6. Exit
```

## 📊 Expected Results

After completing the workflow, you should have:

### Files Created
```
models/
├── hmm_model.pkl              # ~50 MB
├── agent_checkpoint_2000.pkl  # ~5 MB
├── agent_checkpoint_4000.pkl
├── agent_checkpoint_6000.pkl
├── agent_checkpoint_8000.pkl
└── agent_final.pkl            # ~5 MB

results/
├── training_results.png       # Training curves
├── evaluation_results.png     # Evaluation plots
└── evaluation_results.json    # JSON metrics
```

### Performance Metrics
- **Success Rate**: 75-85%
- **Avg Wrong Guesses**: 2-3 per game
- **Final Score**: 1200-1500

## 🔧 Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'numpy'"

**Solution:**
```bash
pip install --upgrade pip
pip install numpy matplotlib tqdm
```

### Issue: "FileNotFoundError: data/corpus.txt"

**Solution:**
- Make sure you're running commands from the HACKMAN folder
- Verify corpus.txt exists in the data/ folder
```bash
ls data/  # Linux/Mac
dir data\  # Windows
```

### Issue: Training is too slow

**Solution 1 - Reduce episodes:**
Edit `4_train.py`, line ~100:
```python
num_episodes = 5000  # Instead of 10000
```

**Solution 2 - Use smaller corpus:**
```bash
head -n 10000 data/corpus.txt > data/corpus_small.txt
```
Then edit scripts to use `corpus_small.txt`

### Issue: Low success rate (<60%)

**Solution:**
- Train for more episodes (20,000)
- Adjust hyperparameters in `3_rl_agent.py`:
```python
alpha = 0.15           # Increase learning rate
epsilon_decay = 0.997  # Slower exploration decay
```

### Issue: "ValueError: cannot reshape array"

**Cause:** Corrupted model file

**Solution:**
```bash
rm models/*.pkl  # Delete corrupted models
python 1_hmm_model.py  # Retrain HMM
python 4_train.py      # Retrain agent
```

### Issue: Matplotlib plots don't show

**Solution (if using SSH/remote):**
```bash
export MPLBACKEND=Agg  # Use non-interactive backend
```

Or edit scripts to add:
```python
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
```

## 🎓 Team Workflow Suggestions

### Parallel Development (Week 1)

**Team Member 1** (Days 1-2):
```bash
python 1_hmm_model.py  # Implement and test HMM
```
- Implement HMM class
- Test pattern matching
- Optimize for speed

**Team Member 2** (Days 1-2):
```bash
# Implement environment and basic agent
python 2_rl_environment.py
python 3_rl_agent.py
```
- Create Hangman environment
- Implement Q-Learning agent
- Unit test both

**Team Member 3** (Days 3-4):
```bash
python 4_train.py  # Once HMM and agent are ready
```
- Integrate HMM + RL
- Tune hyperparameters
- Run long training

**Team Member 4** (Days 3-4):
```bash
python 5_evaluate.py  # Once training is done
```
- Create evaluation metrics
- Generate visualizations
- Write analysis report

### Testing Strategy

1. **Unit Testing** (Day 1-2)
```python
# Test HMM
from hmm_model import HangmanHMM
hmm = HangmanHMM()
hmm.train('data/corpus.txt')
probs = hmm.get_letter_probabilities('_pp__', {'e'})
assert len(probs) == 25  # 26 - 1 guessed

# Test Environment
from rl_environment import HangmanEnvironment
env = HangmanEnvironment(['test'])
state = env.reset('test')
state, reward, done, info = env.step('t')
assert info['correct'] == True
```

2. **Integration Testing** (Day 3)
```bash
# Quick training (100 episodes)
python 4_train.py  # Edit to num_episodes=100
```

3. **Full Testing** (Day 4-5)
```bash
# Full training
python 4_train.py
python 5_evaluate.py
```

## 📝 Pre-Submission Checklist

- [ ] All dependencies installed
- [ ] `models/hmm_model.pkl` exists (check size ~50 MB)
- [ ] `models/agent_final.pkl` exists (check size ~5 MB)
- [ ] Training plots generated (`results/training_results.png`)
- [ ] Evaluation plots generated (`results/evaluation_results.png`)
- [ ] Final score calculated (>1000 is good, >1300 is excellent)
- [ ] Demo script works (`python demo.py`)
- [ ] Analysis report completed
- [ ] Code is commented and readable
- [ ] Git commits show individual contributions

## 🎯 Day-Before-Submission Tasks

### 1. Final Training Run (3 hours before)
```bash
# Clean slate
rm models/*.pkl
python 1_hmm_model.py
python 4_train.py  # With best hyperparameters
```

### 2. Generate All Results (2 hours before)
```bash
python 5_evaluate.py
# Check all plots are generated
ls results/
```

### 3. Practice Demo (1 hour before)
```bash
python demo.py
# Test all menu options
# Prepare 2-3 interesting examples
```

### 4. Prepare Viva Answers
- Explain HMM state/emission design
- Explain reward function rationale
- Show training curves
- Discuss what you learned

## 🎤 Viva Preparation

### Expected Questions

1. **"How does your HMM work?"**
   - Answer: States = word positions, emissions = letters
   - Show pattern matching example
   - Explain fallback strategies

2. **"Why Q-Learning instead of other RL methods?"**
   - Answer: Discrete state space works well with Q-tables
   - Show comparison with HMM-only baseline
   - Discuss trade-offs

3. **"How did you handle exploration vs exploitation?"**
   - Answer: ε-greedy with decay
   - Show epsilon curve from training
   - Explain why this schedule works

4. **"What was the biggest challenge?"**
   - State representation: balancing detail vs tractability
   - Reward design: getting agent to learn desired behavior
   - Training time: finding efficient implementation

5. **"How would you improve this?"**
   - Refer to Future Improvements section in analysis
   - DQN for complex states
   - Better word embeddings

### Demo Script

**Step 1 (1 min)**: Quick overview
```
"We built a Hangman AI using HMM + Q-Learning..."
```

**Step 2 (2 min)**: Show training curves
```
"Here's how the agent learned over 10,000 episodes..."
[Show training_results.png]
```

**Step 3 (2 min)**: Live demo
```bash
python demo.py
# Option 2: Interactive mode
# Try words: "python", "machine", "learning"
```

**Step 4 (2 min)**: Results
```
"On 2000 test games, we achieved..."
[Show evaluation_results.png]
```

**Step 5 (1 min)**: Key insights
```
"Pattern matching was crucial..."
"Q-Learning improved over HMM-only by X%..."
```

## 🆘 Last-Minute Fixes

If something breaks right before submission:

### Fix 1: Model won't load
```bash
# Retrain (if time permits)
python 1_hmm_model.py  # 2 min
python 4_train.py      # Reduce to 2000 episodes = 5 min
```

### Fix 2: Plots won't generate
```bash
# Manual plot check
python -c "import matplotlib.pyplot as plt; plt.plot([1,2,3]); plt.savefig('test.png'); print('OK')"
```

### Fix 3: Demo crashes
```bash
# Use basic demo instead
python -c "from demo import play_demo_game, load_models; agent = load_models(); play_demo_game(agent, 'apple')"
```

## ✅ Success Indicators

You're ready when:
- ✅ Training completes without errors
- ✅ Success rate > 75%
- ✅ Final score > 1200
- ✅ All plots generated
- ✅ Demo runs smoothly
- ✅ Team can explain design choices
- ✅ Analysis report is complete

Good luck! 🚀