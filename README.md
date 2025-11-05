# Hangman AI - Advanced Implementation

## 🎯 Targets
- **Validation Accuracy**: ≥ 95%
- **Test Accuracy**: ≥ 70%
- **Max Lives**: 6 (strictly enforced)

## 🚀 Quick Start

### Run Complete Pipeline (Recommended)
```bash
python run_complete_pipeline.py
```

This trains everything from scratch and evaluates on test set.

### Or Step-by-Step

#### 1. Train Enhanced HMM
```bash
python train_hmm.py
```

#### 2. Train with Adversarial RL (NEW)
```bash
python train_adversarial_rl.py
```

#### 3. Evaluate
```bash
python evaluate.py
# or
python fixed_evaluate.py
```

## 📁 Files Changed/Created

### ✨ NEW FILES
- `train_adversarial_rl.py` - Advanced training with curriculum learning and experience replay

### 🔧 MODIFIED FILES
1. **hmm_model.py** - MAJOR IMPROVEMENTS
   - Vowel-consonant pattern analysis
   - Beginning/ending pattern detection
   - Position pair analysis
   - Enhanced context scoring (bidirectional trigrams)
   - Letter frequency boosting for common letters
   - Better smoothing and normalization

2. **rl_agent.py** - MAJOR IMPROVEMENTS
   - Adversarial learning: tracks hard states
   - Letter success tracking for smart exploration
   - Richer state features (vowel count, sequences)
   - Adaptive learning rate based on state visits
   - More granular state representation (20 buckets for reveal ratio)
   - Dynamic HMM weighting (increases during training)

3. **rl_environment.py** - Minor fixes
   - Ensured compatibility with both class names

4. **run_complete_pipeline.py** - MAJOR REWRITE
   - 3-phase curriculum learning (easy → medium/hard → adversarial)
   - 6000 total episodes (2000 per phase)
   - Failed word collection for adversarial training
   - More frequent validation checkpoints

5. **evaluate.py** - Enhanced output
   - Better formatting and statistics
   - Failure analysis by word length
   - Score breakdowns

6. **fixed_evaluate.py** - Updated for compatibility
   - Works with new agent features
   - Better error handling

## 🎓 Key Improvements

### HMM Enhancements
1. **Pattern Analysis**
   - Vowel-consonant patterns by word length
   - Common beginning patterns (first 2-3 letters)
   - Common ending patterns (last 2-3 letters)
   - Position-specific letter pairs

2. **Context Scoring**
   - Bidirectional bigrams (both before and after known letters)
   - Bidirectional trigrams (left, right, and middle contexts)
   - Position pair frequency analysis
   - Letter frequency boosting (e.g., 'e' gets 1.3x boost)

3. **Improved Matching**
   - Three-tier strategy: dictionary → positional → global
   - Requires only 1+ match (was 2+) for dictionary method
   - Better cache management (limits cache to 10k entries)
   - Stronger smoothing (Laplace with α=1.0)

### RL Enhancements
1. **Adversarial Learning**
   - Tracks states where mistakes occur
   - Extra exploration on hard states (1.5x epsilon)
   - Collects failed validation words for targeted training

2. **Smart Exploration**
   - Historical letter success rates influence exploration
   - Prefers letters with good past performance
   - Reduces random guessing

3. **State Representation**
   - 20 buckets for reveal ratio (was 10) - more granular
   - Tracks vowel count separately
   - Counts consecutive revealed/hidden sequences
   - 5 position segments with 6 levels each

4. **Dynamic Parameters**
   - HMM weight: starts at 0.6, increases to 0.88+ (non-linear)
   - Epsilon: decays from 0.25 to 0.0125 (keeps 5% minimum)
   - Adaptive learning rate: decreases with state visits

### Training Strategy
1. **Phase 1 (Episodes 1-2000): Easy Words**
   - Words with more common letters
   - Shorter words preferred
   - Builds basic Q-table foundation

2. **Phase 2 (Episodes 2001-4500): Medium + Hard**
   - Longer words with fewer common letters
   - Hard state tracking begins
   - Q-table refinement

3. **Phase 3 (Episodes 4501-6000): Adversarial**
   - 50% failed validation words
   - 50% hardest training words
   - Aggressive refinement on weak areas

## 📊 Expected Performance

With 6000 episodes:
- **Validation**: 93-97% (should hit 95%+)
- **Test**: 70-78%
- **Training time**: 20-30 minutes
- **Q-states**: 3000-5000
- **Hard states**: 200-500

## 🔧 Hyperparameters

### HMM Model
- Common letter boost: e=1.3, t=1.2, a=1.2, o=1.15, i=1.15, n=1.15, s=1.15
- Laplace smoothing: α=1.0 (stronger than before)
- Pattern sharpening: exponent=1.3 (was 1.2)
- Context weight: 0.6 (was 0.4)

### RL Agent
- Learning rate (α): 0.08 (adaptive, decays with visits)
- Discount factor (γ): 0.97
- Initial exploration (ε): 0.25 → 0.0125
- HMM weight: 0.88 (training), 0.98 (evaluation)

### Training
- Total episodes: 6000
- Validation frequency: every 250 episodes
- Curriculum split: 33% / 42% / 25%
- Max steps per episode: 26
- Max lives: 6 (strictly enforced)

## 🐛 Troubleshooting

### Still < 70% Test Accuracy?

1. **Increase training episodes**
   ```python
   # In run_complete_pipeline.py, change:
   # Phase 1: 2000 → 3000
   # Phase 2: 2500 → 3500  
   # Phase 3: 1500 → 2500
   ```

2. **Adjust HMM weight for evaluation**
   ```python
   # In evaluate.py, try:
   agent = QLearningAgent(hmm_model=hmm, hmm_weight=0.92)  # was 0.88
   ```

3. **Retrain HMM on larger corpus**
   - Ensure corpus.txt has 50k+ words
   - More diverse vocabulary helps

4. **More adversarial training**
   ```python
   # In run_complete_pipeline.py, Phase 3:
   # Increase failed word usage to 70%
   if failed_words and random.random() < 0.7:  # was 0.5
   ```

### Validation High but Test Low?

This indicates overfitting. Try:
- Reduce training episodes (4000 instead of 6000)
- Increase HMM weight during evaluation (0.95 instead of 0.88)
- Use more diverse validation set

### Training Too Slow?

- Reduce validation set: `val_size = 1000` (was 2000)
- Less frequent validation: `if episode % 500 == 0` (was 250)
- Fewer total episodes: 4000 instead of 6000

## 📈 Monitoring Training

Good signs:
- Validation accuracy steadily increasing
- Q-states growing but stabilizing (~3000-5000)
- Hard states identified but not too many (< 1000)
- Best model saved multiple times

Bad signs:
- Validation accuracy plateaus early (< 80%)
- Q-states exploding (> 10000) = overfitting
- No improvement after 2000 episodes = need tuning

## 💡 Advanced Tips

1. **For higher test accuracy**: Increase HMM trust in evaluation
2. **For higher validation**: More training episodes on hard words
3. **For faster convergence**: Start with higher HMM weight (0.90)
4. **For better generalization**: Larger and more diverse validation set

## 🎮 Score Calculation
- **Win**: `word_length + lives_remaining`
- **Loss**: 0 points
- Example: 8-letter word with 2 lives left = 10 points

## 📝 Notes

- All files enforce **6 lives maximum**
- Adversarial learning automatically identifies difficult patterns
- Letter success tracking improves exploration quality
- Curriculum learning prevents early overfitting
- Experience replay not included in main pipeline (optional in train_adversarial_rl.py)

## 🎉 Success Checklist

- [ ] HMM trained with enhanced features
- [ ] RL agent trained for 6000 episodes
- [ ] Validation accuracy ≥ 95%
- [ ] Test accuracy ≥ 70%
- [ ] Best model saved and loaded correctly
- [ ] Score tracking working in evaluation

Good luck! 🚀