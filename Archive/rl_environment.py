import numpy as np
import random

class HangmanEnvironment:
    def __init__(self, word_list, max_attempts=12):  # Increased from 10 to 12
        self.word_list = word_list
        self.max_attempts = max_attempts
        self.reset()

    def reset(self, target_word=None):
        self.target_word = (target_word or random.choice(self.word_list)).upper()
        self.guessed_letters = set()
        self.correct_letters = set()
        self.attempts_left = self.max_attempts
        
        # NEW: Adaptive attempts based on word difficulty
        self.attempts_left = self._calculate_attempts(self.target_word)
        
        self.done = False
        self.reward = 0
        self.won = False
        self.wrong_guesses = 0
        self.repeated_guesses = 0
        self.current_state = self._get_observation()
        return self.current_state

    def _calculate_attempts(self, word):
        """Adaptive attempts based on word characteristics"""
        base_attempts = 10
        
        # Add attempts for:
        # - Long words (>10 chars): +2
        if len(word) > 10:
            base_attempts += 2
        
        # - Words with rare letters: +1 per rare letter
        rare_letters = set('JQXZWKVFYB')
        rare_count = sum(1 for c in word if c in rare_letters)
        base_attempts += rare_count
        
        # - Words with double letters: +1
        has_double = any(word[i] == word[i+1] for i in range(len(word)-1) if word[i].isalpha())
        if has_double:
            base_attempts += 1
        
        # - Few vowels (harder to guess): +1
        vowels = set('AEIOUY')
        vowel_count = sum(1 for c in word if c in vowels)
        if vowel_count < 2:
            base_attempts += 1
        
        return min(base_attempts, 15)  # Cap at 15

    def _get_observation(self):
        """Returns the current visible pattern of the word (e.g. 'A_P_E')."""
        return ''.join(
            [letter if letter in self.guessed_letters else '_' for letter in self.target_word]
        )

    def get_state(self):
        """Returns the current observation (alias for compatibility)."""
        return self._get_observation()

    def step(self, letter):
        letter = letter.upper()
        reward = 0
        info = {
            'attempts_left': self.attempts_left,
            'progress': sum(1 for c in self.target_word if c in self.guessed_letters) / len(self.target_word)
        }

        if self.done:
            return self.current_state, 0, True, info

        # Repeated guess - small penalty
        if letter in self.guessed_letters:
            reward = -2  # Slightly higher penalty
            self.repeated_guesses += 1
        else:
            self.guessed_letters.add(letter)
            # Correct guess
            if letter in self.target_word:
                occurrences = self.target_word.count(letter)
                self.correct_letters.add(letter)
                # Reward scales with occurrences
                reward = 12 * occurrences
            else:
                # Wrong guess penalty
                reward = -12
                self.attempts_left -= 1
                self.wrong_guesses += 1

        # Check win/loss
        if all(l in self.guessed_letters for l in self.target_word):
            # Bonus for winning with attempts remaining
            bonus = self.attempts_left * 5
            reward += 60 + bonus
            self.done = True
            self.won = True
        elif self.attempts_left <= 0:
            reward -= 60
            self.done = True
            self.won = False

        self.reward += reward
        self.current_state = self._get_observation()
        return self.current_state, reward, self.done, info
    
    def get_stats(self):
        """Return game statistics"""
        return {
            'word': self.target_word,
            'won': self.won,
            'attempts_left': self.attempts_left,
            'wrong_guesses': self.wrong_guesses,
            'repeated_guesses': self.repeated_guesses,
            'total_reward': self.reward,
            'completion': sum(1 for c in self.target_word if c in self.guessed_letters) / len(self.target_word)
        }