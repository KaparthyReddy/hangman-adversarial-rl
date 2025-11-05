import random
import pickle
import string
import numpy as np
from collections import defaultdict

class QLearningAgent:
    def __init__(self, hmm_model, alpha=0.08, gamma=0.97, epsilon=0.25, hmm_weight=0.88, use_hmm_weight=None):
        self.hmm_model = hmm_model
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon
        self.epsilon = epsilon
        self.hmm_weight = use_hmm_weight if use_hmm_weight is not None else hmm_weight
        self.q_table = {}
        self.common_letters = list('etaoinshrdlcumwfgypbvkjxqz')
        # Track letter performance
        self.letter_success = defaultdict(lambda: {'correct': 0, 'wrong': 0})
        # Adversarial: track hard states
        self.hard_states = set()
        self.state_visits = defaultdict(int)
        
    def _get_pattern_features(self, pattern):
        """Extract rich features from pattern"""
        length = len(pattern)
        revealed = sum(1 for c in pattern if c != '_')
        reveal_ratio = revealed / length if length > 0 else 0
        
        # Count consecutive revealed/hidden
        max_revealed_seq = 0
        max_hidden_seq = 0
        curr_revealed = 0
        curr_hidden = 0
        
        for ch in pattern:
            if ch != '_':
                curr_revealed += 1
                curr_hidden = 0
                max_revealed_seq = max(max_revealed_seq, curr_revealed)
            else:
                curr_hidden += 1
                curr_revealed = 0
                max_hidden_seq = max(max_hidden_seq, curr_hidden)
        
        # Vowel pattern
        vowel_count = sum(1 for c in pattern if c in 'aeiou')
        consonant_count = revealed - vowel_count
        
        return {
            'length': length,
            'revealed': revealed,
            'reveal_ratio': reveal_ratio,
            'max_revealed_seq': max_revealed_seq,
            'max_hidden_seq': max_hidden_seq,
            'vowels': vowel_count,
            'consonants': consonant_count
        }
    
    def _simplify_state(self, state):
        """Create a rich but generalized state representation"""
        pattern, wrong = state
        features = self._get_pattern_features(pattern)
        
        length = features['length']
        num_wrong = len(wrong)
        reveal_ratio = features['reveal_ratio']
        
        # Bucket length
        if length <= 3:
            len_bucket = length
        elif length <= 5:
            len_bucket = 4
        elif length <= 7:
            len_bucket = 6
        elif length <= 10:
            len_bucket = 8
        else:
            len_bucket = 11
        
        # Bucket reveal ratio (more granular)
        reveal_bucket = int(reveal_ratio * 20)  # 0-20
        
        # Pattern signature: revealed positions
        segs = min(5, length)
        seg_size = max(1, length // segs)
        sig = []
        for i in range(segs):
            s = i * seg_size
            e = min((i+1) * seg_size, length)
            revealed_count = sum(1 for j in range(s, e) if pattern[j] != '_')
            ratio = revealed_count / (e - s) if e > s else 0
            sig.append(int(ratio * 5))
        
        # Add vowel/consonant info
        vowel_bucket = min(3, features['vowels'])
        
        return (len_bucket, min(num_wrong, 6), reveal_bucket, vowel_bucket, tuple(sig))
    
    def get_qs(self, state):
        s = self._simplify_state(state)
        return self.q_table.setdefault(s, {a: 0.0 for a in string.ascii_lowercase})
    
    def choose_action(self, state, episode=1, total_episodes=1, training=True):
        pattern, wrong = state
        wrong_list = list(wrong)
        
        # Track state visits for adversarial training
        if training:
            self.state_visits[self._simplify_state(state)] += 1
        
        # Dynamic parameters
        if training and total_episodes > 1:
            progress = episode / total_episodes
            # Non-linear HMM weight increase (slow start, faster end)
            hmm_w = self.hmm_weight * (0.6 + 0.4 * (progress ** 0.7))
            # Epsilon decay with minimum
            eps = self.epsilon_start * max(0.05, (1 - 0.8 * progress))
        else:
            # For evaluation, trust HMM heavily
            hmm_w = min(0.98, self.hmm_weight * 1.1)
            eps = 0
        
        # Get available letters
        available = [c for c in string.ascii_lowercase 
                    if c not in wrong_list and c not in pattern]
        
        if not available:
            return 'e'
        
        # Adversarial: Extra exploration on hard states
        is_hard_state = self._simplify_state(state) in self.hard_states
        if training and is_hard_state:
            eps *= 1.5  # More exploration on hard states
        
        # Exploration
        if training and random.random() < eps:
            # Smart exploration: prefer letters with good historical performance
            letter_scores = []
            for letter in available:
                stats = self.letter_success[letter]
                total = stats['correct'] + stats['wrong']
                if total > 0:
                    success_rate = stats['correct'] / total
                else:
                    success_rate = 0.5
                letter_scores.append((letter, success_rate + random.random() * 0.3))
            
            return max(letter_scores, key=lambda x: x[1])[0]
        
        # Get Q-values and HMM probabilities
        q_values = self.get_qs(state)
        hmm_probs = self.hmm_model.predict_letter_probs(pattern, wrong_list)
        
        # Ensure HMM probs for all available
        for letter in available:
            if letter not in hmm_probs:
                hmm_probs[letter] = 1e-8
        
        # Normalize Q-values
        q_vals = [q_values[a] for a in available]
        if q_vals and max(q_vals) > min(q_vals):
            q_min, q_max = min(q_vals), max(q_vals)
            q_range = q_max - q_min
            q_norm = {a: (q_values[a] - q_min) / q_range for a in available}
        else:
            q_norm = {a: 0.5 for a in available}
        
        # Combine with adaptive weighting
        combined = {}
        for a in available:
            q_component = q_norm.get(a, 0.5)
            hmm_component = hmm_probs.get(a, 1e-8)
            
            # Boost based on historical success
            stats = self.letter_success[a]
            total = stats['correct'] + stats['wrong']
            if total >= 5:
                success_rate = stats['correct'] / total
                boost = 1 + (success_rate - 0.5) * 0.2  # -10% to +10%
            else:
                boost = 1.0
            
            combined[a] = ((1 - hmm_w) * q_component + hmm_w * hmm_component) * boost
        
        return max(combined, key=combined.get)
    
    def update_q(self, state, action, reward, next_state, correct=False):
        """Enhanced Q-learning update with adversarial tracking"""
        # Track letter performance
        if correct:
            self.letter_success[action]['correct'] += 1
        else:
            self.letter_success[action]['wrong'] += 1
        
        # Mark hard states (states where we made mistakes)
        if not correct and reward < 0:
            self.hard_states.add(self._simplify_state(state))
        
        # Standard Q-learning update
        if next_state is None:
            target = reward
        else:
            next_max = max(self.get_qs(next_state).values())
            target = reward + self.gamma * next_max
        
        old_q = self.get_qs(state)[action]
        
        # Adaptive learning rate based on state visits
        visits = self.state_visits[self._simplify_state(state)]
        adaptive_alpha = self.alpha / (1 + visits * 0.001)  # Decay with visits
        
        new_q = old_q + adaptive_alpha * (target - old_q)
        
        s = self._simplify_state(state)
        self.q_table[s][action] = new_q
    
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({
                'q_table': self.q_table,
                'alpha': self.alpha,
                'gamma': self.gamma,
                'epsilon': self.epsilon_start,
                'hmm_weight': self.hmm_weight,
                'letter_success': dict(self.letter_success),
                'hard_states': self.hard_states,
                'state_visits': dict(self.state_visits)
            }, f)
    
    def load(self, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            self.q_table = data.get('q_table', {})
            self.alpha = data.get('alpha', self.alpha)
            self.gamma = data.get('gamma', self.gamma)
            self.epsilon_start = data.get('epsilon', self.epsilon)
            self.hmm_weight = data.get('hmm_weight', self.hmm_weight)
            self.letter_success = defaultdict(lambda: {'correct': 0, 'wrong': 0}, 
                                             data.get('letter_success', {}))
            self.hard_states = data.get('hard_states', set())
            self.state_visits = defaultdict(int, data.get('state_visits', {}))
        else:
            self.q_table = data