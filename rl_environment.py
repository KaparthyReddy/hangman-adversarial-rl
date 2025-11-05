import random

class HangmanEnv:
    """Unified Hangman Environment for both training and evaluation"""
    def __init__(self, words, max_lives=6, max_attempts=None):
        self.words = words
        self.max_lives = max_lives
        self.max_attempts = max_attempts or max_lives
        self.reset()
    
    def reset(self, target_word=None):
        """Reset environment, optionally with a specific target word"""
        self.word = target_word.lower() if target_word else random.choice(self.words).lower()
        self.pattern = ["_"] * len(self.word)
        self.wrong_letters = set()
        self.guessed_letters = set()
        self.lives = self.max_lives
        self.attempts_left = self.max_attempts
        self.done = False
        self.won = False
        self.wrong_guesses = 0
        return self.get_state()
    
    def get_state(self):
        """Return current game state"""
        return ("".join(self.pattern), tuple(sorted(self.wrong_letters)))
    
    def step(self, letter):
        """Execute one step in the environment"""
        letter = letter.lower()
        
        # Check if letter already guessed
        if letter in self.guessed_letters:
            return self.get_state(), -0.5, self.done, {'duplicate': True}
        
        self.guessed_letters.add(letter)
        reward = 0
        info = {}
        
        if letter in self.word:
            # Correct guess
            num_revealed = self.word.count(letter)
            for i, ch in enumerate(self.word):
                if ch == letter:
                    self.pattern[i] = letter
            
            # Reward scales with number of letters revealed
            reward += 1.5 * num_revealed
            info['correct'] = True
            info['num_revealed'] = num_revealed
        else:
            # Wrong guess
            self.wrong_letters.add(letter)
            self.lives -= 1
            self.wrong_guesses += 1
            self.attempts_left -= 1
            reward -= 1.2
            info['correct'] = False
        
        # Check win condition
        if "_" not in self.pattern:
            self.done = True
            self.won = True
            # Bonus for winning with lives remaining
            reward += 10 + (self.lives * 2)
            info['won'] = True
        # Check loss condition
        elif self.lives <= 0 or self.attempts_left <= 0:
            self.done = True
            self.won = False
            reward -= 10
            info['won'] = False
        
        return self.get_state(), reward, self.done, info


# Alias for backward compatibility
class HangmanEnvironment(HangmanEnv):
    """Alias for backward compatibility"""
    pass