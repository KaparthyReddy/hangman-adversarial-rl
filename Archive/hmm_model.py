import pickle
import string
from collections import defaultdict, Counter
import re

class HangmanHMM:
    def __init__(self):
        self.letter_freq = defaultdict(int)
        self.position_freq = defaultdict(lambda: defaultdict(int))
        self.bigram_freq = defaultdict(lambda: defaultdict(int))
        self.trigram_freq = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        self.word_lengths = defaultdict(list)
        self.total_words = 0
        
        # NEW: Track rare letter patterns
        self.rare_letter_contexts = defaultdict(lambda: defaultdict(int))
        self.double_letter_freq = defaultdict(int)
        
        # Strategic letter groups
        self.vowels = set('AEIOUY')
        self.common_consonants = set('TNRSLDHCMPFGWBVKXZJQ')
        self.rare_letters = set('JQXZWKVFYB')  # Prioritize these in late game
        
        # Optimized guessing order
        self.letter_order = ['E', 'T', 'A', 'O', 'I', 'N', 'S', 'H', 'R', 'D', 'L', 'U',
                            'C', 'M', 'W', 'F', 'G', 'Y', 'P', 'B', 'V', 'K', 'J', 'X', 'Q', 'Z']
        
    def train(self, words):
        """Train HMM on word corpus with enhanced features"""
        self.total_words = len(words)
        
        for word in words:
            word = word.upper()
            length = len(word)
            self.word_lengths[length].append(word)
            
            # Letter frequency
            for letter in word:
                if letter.isalpha():
                    self.letter_freq[letter] += 1
            
            # Position-specific frequency
            for pos, letter in enumerate(word):
                if letter.isalpha():
                    normalized_pos = pos / max(1, length - 1) if length > 1 else 0
                    pos_bucket = int(normalized_pos * 10)
                    self.position_freq[pos_bucket][letter] += 1
            
            # Bigram frequency
            for i in range(len(word) - 1):
                if word[i].isalpha() and word[i+1].isalpha():
                    self.bigram_freq[word[i]][word[i+1]] += 1
            
            # NEW: Trigram frequency for better context
            for i in range(len(word) - 2):
                if all(c.isalpha() for c in word[i:i+3]):
                    self.trigram_freq[word[i]][word[i+1]][word[i+2]] += 1
            
            # NEW: Double letter patterns (for ZZ, LL, MM, etc.)
            for i in range(len(word) - 1):
                if word[i].isalpha() and word[i] == word[i+1]:
                    self.double_letter_freq[word[i]] += 1
            
            # NEW: Rare letter contexts (what surrounds W, Y, Z, etc.)
            for i, letter in enumerate(word):
                if letter in self.rare_letters:
                    # Get surrounding context (prev 2 + next 2 chars)
                    context = []
                    if i > 0 and word[i-1].isalpha():
                        context.append(word[i-1])
                    if i < len(word)-1 and word[i+1].isalpha():
                        context.append(word[i+1])
                    if context:
                        self.rare_letter_contexts[letter][''.join(context)] += 1
        
        print(f"✅ HMM trained on {self.total_words} words")
        print(f"   - Double letter patterns: {len(self.double_letter_freq)}")
        print(f"   - Rare letter contexts: {sum(len(v) for v in self.rare_letter_contexts.values())}")
    
    def predict_letter(self, pattern, guessed_letters):
        """Enhanced prediction with rare letter detection"""
        length = len(pattern)
        scores = defaultdict(float)
        
        valid_letters = [l for l in string.ascii_uppercase if l not in guessed_letters]
        if not valid_letters:
            return None
        
        num_revealed = sum(1 for c in pattern if c != '_')
        completion_ratio = num_revealed / length if length > 0 else 0
        num_guessed = len(guessed_letters)
        
        # STRATEGY 1: Pattern matching (primary strategy)
        matching_weight = 0
        if length in self.word_lengths:
            matching_words = [w for w in self.word_lengths[length] 
                            if self._matches_pattern(w, pattern, guessed_letters)]
            
            if matching_words:
                letter_counts = Counter()
                for word in matching_words:
                    for letter in word:
                        if letter not in guessed_letters and letter.isalpha():
                            letter_counts[letter] += 1
                
                total = sum(letter_counts.values())
                if total > 0:
                    matching_weight = len(matching_words) / len(self.word_lengths[length])
                    for letter in valid_letters:
                        # Weight scales with match confidence
                        weight = 25.0 if len(matching_words) < 50 else 20.0
                        scores[letter] += weight * (letter_counts.get(letter, 0) / total)
        
        # STRATEGY 2: Trigram analysis (better than bigrams)
        for i in range(len(pattern) - 2):
            # Pattern like "A_C" - predict middle letter
            if pattern[i] != '_' and pattern[i+1] == '_' and pattern[i+2] != '_':
                char1, char3 = pattern[i], pattern[i+2]
                if char1 in self.trigram_freq and char3 in self.trigram_freq.get(char1, {}):
                    total = sum(self.trigram_freq[char1][char2].get(char3, 0) 
                               for char2 in self.trigram_freq[char1])
                    if total > 0:
                        for letter in valid_letters:
                            prob = self.trigram_freq[char1].get(letter, {}).get(char3, 0) / total
                            scores[letter] += 4.0 * prob
        
        # STRATEGY 3: Bigram analysis with both directions
        for i, char in enumerate(pattern):
            if char != '_' and char.isalpha():
                # Check left neighbor
                if i > 0 and pattern[i-1] == '_':
                    for letter in valid_letters:
                        if letter in self.bigram_freq and char in self.bigram_freq[letter]:
                            total = sum(self.bigram_freq[letter].values())
                            if total > 0:
                                prob = self.bigram_freq[letter][char] / total
                                scores[letter] += 3.0 * prob
                
                # Check right neighbor  
                if i < length - 1 and pattern[i+1] == '_':
                    if char in self.bigram_freq:
                        total = sum(self.bigram_freq[char].values())
                        if total > 0:
                            for letter in valid_letters:
                                prob = self.bigram_freq[char].get(letter, 0) / total
                                scores[letter] += 3.0 * prob
        
        # STRATEGY 4: Position-based probability
        for i, char in enumerate(pattern):
            if char == '_':
                normalized_pos = i / max(1, length - 1) if length > 1 else 0
                pos_bucket = int(normalized_pos * 10)
                
                if pos_bucket in self.position_freq:
                    total_at_pos = sum(self.position_freq[pos_bucket].values())
                    if total_at_pos > 0:
                        for letter in valid_letters:
                            prob = self.position_freq[pos_bucket].get(letter, 0) / total_at_pos
                            scores[letter] += 2.5 * prob
        
        # STRATEGY 5: Double letter detection
        for i in range(len(pattern) - 1):
            # If we see "_A" or "A_", consider if it might be "AA"
            if pattern[i] != '_' and pattern[i+1] == '_':
                letter = pattern[i]
                if letter in self.double_letter_freq:
                    double_prob = self.double_letter_freq[letter] / self.letter_freq[letter]
                    if double_prob > 0.05:  # If >5% chance of doubling
                        scores[letter] += 3.0 * double_prob
            elif pattern[i] == '_' and pattern[i+1] != '_':
                letter = pattern[i+1]
                if letter in self.double_letter_freq:
                    double_prob = self.double_letter_freq[letter] / self.letter_freq[letter]
                    if double_prob > 0.05:
                        scores[letter] += 3.0 * double_prob
        
        # STRATEGY 6: Rare letter context matching
        if completion_ratio > 0.5:  # Mid-to-late game
            for i, char in enumerate(pattern):
                if char != '_' and char.isalpha():
                    # Check if any rare letters fit the context
                    for rare_letter in self.rare_letters:
                        if rare_letter in valid_letters:
                            # Build context from known letters nearby
                            context_chars = []
                            if i > 0 and pattern[i-1] != '_':
                                context_chars.append(pattern[i-1])
                            if i < length-1 and pattern[i+1] != '_':
                                context_chars.append(pattern[i+1])
                            
                            if context_chars:
                                context = ''.join(context_chars)
                                if context in self.rare_letter_contexts[rare_letter]:
                                    freq = self.rare_letter_contexts[rare_letter][context]
                                    total = sum(self.rare_letter_contexts[rare_letter].values())
                                    if total > 0:
                                        scores[rare_letter] += 2.0 * (freq / total)
        
        # STRATEGY 7: Global frequency (base score)
        total_freq = sum(self.letter_freq.values())
        if total_freq > 0:
            for letter in valid_letters:
                scores[letter] += 1.0 * (self.letter_freq.get(letter, 0) / total_freq)
        
        # STRATEGY 8: Vowel/Consonant balance
        vowels_guessed = sum(1 for c in guessed_letters if c in self.vowels)
        consonants_guessed = sum(1 for c in guessed_letters if c in self.common_consonants)
        
        # Early game: prioritize vowels
        if num_guessed < 5:
            for letter in valid_letters:
                if letter in self.vowels:
                    scores[letter] += 2.5
        
        # Mid game: ensure we have basic vowels and consonants
        elif num_guessed < 10:
            if vowels_guessed < 3:
                for letter in valid_letters:
                    if letter in self.vowels:
                        scores[letter] += 2.0
            if consonants_guessed < 5:
                for letter in valid_letters:
                    if letter in 'TNRSLDHCMP':
                        scores[letter] += 1.5
        
        # STRATEGY 9: Late game - aggressive rare letter search
        if completion_ratio > 0.7 or num_guessed > 15:
            # If we're close to done but still missing letters, try rare ones
            remaining_blanks = pattern.count('_')
            
            if remaining_blanks <= 3:  # Very close to winning
                for letter in valid_letters:
                    if letter in self.rare_letters:
                        # Boost rare letters significantly in late game
                        scores[letter] += 5.0
            elif remaining_blanks <= 5:
                for letter in valid_letters:
                    if letter in self.rare_letters:
                        scores[letter] += 3.0
        
        # STRATEGY 10: Ultimate fallback - frequency order
        if not scores or max(scores.values()) < 0.1:
            for i, letter in enumerate(self.letter_order):
                if letter in valid_letters:
                    scores[letter] += (26 - i) * 0.3
        
        # Choose best letter
        if scores:
            best_letter = max(scores.items(), key=lambda x: x[1])[0]
            return best_letter
        
        # Final fallback
        for letter in self.letter_order:
            if letter in valid_letters:
                return letter
        
        return valid_letters[0] if valid_letters else None
    
    def _matches_pattern(self, word, pattern, guessed_letters):
        """Check if word matches the current pattern"""
        if len(word) != len(pattern):
            return False
        
        for w_char, p_char in zip(word, pattern):
            if not w_char.isalpha():
                continue
                
            if p_char == '_':
                if w_char in guessed_letters:
                    return False
            else:
                if w_char != p_char:
                    return False
        return True
    
    def save(self, path):
        """Save trained model"""
        # Convert nested defaultdicts to regular dicts for pickling
        position_freq_dict = {}
        for k, v in self.position_freq.items():
            position_freq_dict[k] = dict(v)
        
        bigram_freq_dict = {}
        for k, v in self.bigram_freq.items():
            bigram_freq_dict[k] = dict(v)
        
        trigram_freq_dict = {}
        for k1, v1 in self.trigram_freq.items():
            trigram_freq_dict[k1] = {}
            for k2, v2 in v1.items():
                trigram_freq_dict[k1][k2] = dict(v2)
        
        rare_letter_contexts_dict = {}
        for k, v in self.rare_letter_contexts.items():
            rare_letter_contexts_dict[k] = dict(v)
        
        with open(path, 'wb') as f:
            pickle.dump({
                'letter_freq': dict(self.letter_freq),
                'position_freq': position_freq_dict,
                'bigram_freq': bigram_freq_dict,
                'trigram_freq': trigram_freq_dict,
                'word_lengths': dict(self.word_lengths),
                'total_words': self.total_words,
                'rare_letter_contexts': rare_letter_contexts_dict,
                'double_letter_freq': dict(self.double_letter_freq)
            }, f)
        print(f"💾 HMM model saved to {path}")
    
    def load(self, path):
        """Load trained model"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        # Restore as defaultdicts
        self.letter_freq = defaultdict(int, data['letter_freq'])
        
        self.position_freq = defaultdict(lambda: defaultdict(int))
        for k, v in data['position_freq'].items():
            self.position_freq[k] = defaultdict(int, v)
        
        self.bigram_freq = defaultdict(lambda: defaultdict(int))
        for k, v in data.get('bigram_freq', {}).items():
            self.bigram_freq[k] = defaultdict(int, v)
        
        self.trigram_freq = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        for k1, v1 in data.get('trigram_freq', {}).items():
            self.trigram_freq[k1] = defaultdict(lambda: defaultdict(int))
            for k2, v2 in v1.items():
                self.trigram_freq[k1][k2] = defaultdict(int, v2)
        
        self.word_lengths = defaultdict(list, data['word_lengths'])
        self.total_words = data['total_words']
        
        self.rare_letter_contexts = defaultdict(lambda: defaultdict(int))
        for k, v in data.get('rare_letter_contexts', {}).items():
            self.rare_letter_contexts[k] = defaultdict(int, v)
        
        self.double_letter_freq = defaultdict(int, data.get('double_letter_freq', {}))
        
        print(f"📂 HMM model loaded from {path}")