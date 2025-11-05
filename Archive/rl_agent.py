import random
import string
import numpy as np
import pickle

class QLearningAgent:
    def __init__(self, hmm_model=None, epsilon=0.03, use_hmm_weight=0.95):  # Higher HMM trust
        self.hmm_model = hmm_model
        self.epsilon = epsilon
        self.use_hmm_weight = use_hmm_weight
        self.action_space = list(string.ascii_uppercase)
        self.q_table = {}
        
        # Optimized letter ordering
        self.common_letters = ['E', 'A', 'R', 'I', 'O', 'T', 'N', 'S', 'L', 'C', 
                               'U', 'D', 'P', 'M', 'H', 'G', 'B', 'F', 'Y', 'W', 
                               'K', 'V', 'X', 'Z', 'J', 'Q']

    def choose_action(self, state, training=True):
        """Choose action using HMM-dominant strategy"""
        # Get valid actions (not yet guessed)
        guessed_letters = set([c for c in state if c != "_"])
        valid_actions = [a for a in self.action_space if a not in guessed_letters]
        
        if not valid_actions:
            # Shouldn't happen, but fallback
            for letter in self.common_letters:
                if letter not in guessed_letters:
                    return letter
            return random.choice(self.action_space)

        # Epsilon-greedy exploration during training (very low epsilon)
        if training and random.random() < self.epsilon:
            return random.choice(valid_actions)

        # PRIMARY STRATEGY: Trust HMM almost completely
        if self.hmm_model:
            hmm_letter = self.hmm_model.predict_letter(state, guessed_letters)
            
            if hmm_letter and hmm_letter in valid_actions:
                # Use HMM prediction with very high probability
                if random.random() < self.use_hmm_weight or not training:
                    return hmm_letter
        
        # FALLBACK: Use Q-values or common letters
        state_key = self._state_to_key(state)
        q_values = {a: self.q_table.get((state_key, a), 0.0) for a in valid_actions}
        
        if q_values and max(q_values.values()) > 0:
            # Use Q-learning if we have positive Q-values
            best_action = max(q_values.items(), key=lambda x: x[1])[0]
            return best_action
        else:
            # Use common letter frequency as last resort
            for letter in self.common_letters:
                if letter in valid_actions:
                    return letter
        
        return random.choice(valid_actions)

    def update_q(self, state, action, reward, next_state, alpha=0.15, gamma=0.95):
        """Update Q-table using Q-learning update rule"""
        state_key = self._state_to_key(state)
        next_key = self._state_to_key(next_state)
        
        old_q = self.q_table.get((state_key, action), 0.0)
        
        # Get max Q-value for next state
        guessed_in_next = set([c for c in next_state if c != "_"])
        valid_next_actions = [a for a in self.action_space if a not in guessed_in_next]
        
        if valid_next_actions:
            next_qs = [self.q_table.get((next_key, a), 0.0) for a in valid_next_actions]
            max_next_q = max(next_qs)
        else:
            max_next_q = 0.0
        
        # Q-learning update with higher learning rate
        new_q = old_q + alpha * (reward + gamma * max_next_q - old_q)
        self.q_table[(state_key, action)] = new_q

    def _state_to_key(self, state):
        """Convert state to hashable key - simplified for better generalization"""
        length = len(state)
        num_revealed = sum(1 for c in state if c != '_')
        
        # Just use length and number of revealed letters
        # This allows better generalization across different words
        return f"{length}_{num_revealed}"

    def save(self, path):
        """Save Q-table to file"""
        with open(path, "wb") as f:
            pickle.dump(self.q_table, f)
        print(f"💾 RL agent saved to {path} ({len(self.q_table)} Q-values)")

    def load(self, path):
        """Load Q-table from file"""
        with open(path, "rb") as f:
            self.q_table = pickle.load(f)
        print(f"📂 RL agent loaded from {path} ({len(self.q_table)} Q-values)")