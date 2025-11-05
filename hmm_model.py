import pickle
import string
import numpy as np
from collections import Counter, defaultdict

def _float_dict():
    return defaultdict(float)

class HangmanHMM:
    def __init__(self):
        self.letter_probs = None
        self.words_by_length = defaultdict(list)
        self.position_probs = defaultdict(_float_dict)
        self.bigram_probs = defaultdict(float)
        self.trigram_probs = defaultdict(float)
        self.pattern_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.word_set = set()
        self.length_letter_freq = defaultdict(Counter)
        # New: vowel-consonant patterns
        self.vc_patterns = defaultdict(Counter)
        # New: ending patterns (last 2-3 letters)
        self.ending_patterns = defaultdict(Counter)
        # New: beginning patterns (first 2-3 letters)
        self.beginning_patterns = defaultdict(Counter)
        # New: common letter pairs by position
        self.position_pairs = defaultdict(Counter)
        
    def _is_vowel(self, ch):
        return ch in 'aeiou'
    
    def train(self, words):
        """Train comprehensive language model for Hangman"""
        words = [w.lower() for w in words if w.isalpha() and len(w) >= 2]
        self.word_set = set(words)
        
        # Global letter frequencies with smoothing
        all_letters = [c for w in words for c in w]
        freq = Counter(all_letters)
        total = sum(freq.values())
        # Boost common letters
        common_boost = {'e': 1.3, 't': 1.2, 'a': 1.2, 'o': 1.15, 'i': 1.15, 'n': 1.15, 's': 1.15, 'h': 1.1, 'r': 1.1}
        self.letter_probs = {}
        for ch in string.ascii_lowercase:
            base_prob = freq[ch] / total if ch in freq else 1e-6
            boost = common_boost.get(ch, 1.0)
            self.letter_probs[ch] = base_prob * boost
        
        # Normalize
        total_prob = sum(self.letter_probs.values())
        self.letter_probs = {k: v/total_prob for k, v in self.letter_probs.items()}
        
        # Store words by length and analyze patterns
        for word in words:
            length = len(word)
            self.words_by_length[length].append(word)
            self.length_letter_freq[length].update(word)
            
            # Vowel-consonant pattern
            vc_pattern = ''.join(['V' if self._is_vowel(c) else 'C' for c in word])
            self.vc_patterns[length][vc_pattern] += 1
            
            # Ending patterns
            if length >= 2:
                self.ending_patterns[length][word[-2:]] += 1
            if length >= 3:
                self.ending_patterns[length][word[-3:]] += 1
            
            # Beginning patterns
            if length >= 2:
                self.beginning_patterns[length][word[:2]] += 1
            if length >= 3:
                self.beginning_patterns[length][word[:3]] += 1
            
            # Position pairs
            for i in range(length - 1):
                self.position_pairs[(length, i)][word[i:i+2]] += 1
        
        # Positional probabilities with strong smoothing
        for length, word_list in self.words_by_length.items():
            for pos in range(length):
                pos_letters = [w[pos] for w in word_list]
                pos_freq = Counter(pos_letters)
                pos_total = sum(pos_freq.values())
                for ch in string.ascii_lowercase:
                    # Stronger Laplace smoothing
                    count = pos_freq.get(ch, 0) + 1.0
                    self.position_probs[length][f"{pos}_{ch}"] = count / (pos_total + 26.0)
        
        # Bigram and trigram models
        bigram_counts = Counter()
        trigram_counts = Counter()
        
        for word in words:
            for i in range(len(word)-1):
                bigram_counts[word[i:i+2]] += 1
            for i in range(len(word)-2):
                trigram_counts[word[i:i+3]] += 1
        
        # Normalize with smoothing
        bigram_total = sum(bigram_counts.values())
        trigram_total = sum(trigram_counts.values())
        
        for bigram in bigram_counts:
            self.bigram_probs[bigram] = (bigram_counts[bigram] + 0.5) / (bigram_total + 0.5 * 676)
        
        for trigram in trigram_counts:
            self.trigram_probs[trigram] = (trigram_counts[trigram] + 0.5) / (trigram_total + 0.5 * 17576)
    
    def _matches_pattern(self, word, pattern):
        if len(word) != len(pattern):
            return False
        for w_char, p_char in zip(word, pattern):
            if p_char != '_' and p_char != w_char:
                return False
        return True
    
    def _get_matching_words(self, pattern, wrong_letters):
        key = (pattern, tuple(sorted(wrong_letters)))
        if key in self.pattern_cache:
            self.cache_hits += 1
            return self.pattern_cache[key]
        
        self.cache_misses += 1
        candidates = self.words_by_length.get(len(pattern), [])
        matching = [
            w for w in candidates
            if not any(ch in wrong_letters for ch in w)
            and self._matches_pattern(w, pattern)
        ]
        
        if len(matching) < 10000:
            self.pattern_cache[key] = matching
        
        return matching
    
    def _get_context_scores(self, pattern, available):
        """Enhanced context scoring with multiple features"""
        scores = defaultdict(float)
        length = len(pattern)
        
        # Bigram and trigram context
        for i, ch in enumerate(pattern):
            if ch != '_':
                # Left context
                if i > 0 and pattern[i-1] == '_':
                    for letter in available:
                        scores[letter] += self.bigram_probs.get(letter + ch, 0) * 5
                
                # Right context
                if i < length - 1 and pattern[i+1] == '_':
                    for letter in available:
                        scores[letter] += self.bigram_probs.get(ch + letter, 0) * 5
                
                # Trigram - left
                if i > 1 and pattern[i-1] != '_' and pattern[i-2] == '_':
                    for letter in available:
                        scores[letter] += self.trigram_probs.get(letter + pattern[i-1] + ch, 0) * 8
                
                # Trigram - right
                if i < length - 2 and pattern[i+1] != '_' and pattern[i+2] == '_':
                    for letter in available:
                        scores[letter] += self.trigram_probs.get(ch + pattern[i+1] + letter, 0) * 8
                
                # Trigram - middle
                if i > 0 and i < length - 1 and pattern[i-1] != '_' and pattern[i+1] == '_':
                    for letter in available:
                        scores[letter] += self.trigram_probs.get(pattern[i-1] + ch + letter, 0) * 8
        
        # Position pair context
        for i in range(length - 1):
            if pattern[i] == '_' and pattern[i+1] != '_':
                pair_counts = self.position_pairs.get((length, i), Counter())
                total = sum(pair_counts.values())
                if total > 0:
                    for letter in available:
                        pair = letter + pattern[i+1]
                        scores[letter] += (pair_counts.get(pair, 0) / total) * 3
            elif pattern[i] != '_' and pattern[i+1] == '_':
                pair_counts = self.position_pairs.get((length, i), Counter())
                total = sum(pair_counts.values())
                if total > 0:
                    for letter in available:
                        pair = pattern[i] + letter
                        scores[letter] += (pair_counts.get(pair, 0) / total) * 3
        
        return scores
    
    def predict_letter_probs(self, pattern, wrong_letters):
        available = [ch for ch in string.ascii_lowercase 
                     if ch not in wrong_letters and ch not in pattern]
        if not available:
            return {}

        length = len(pattern)
        
        # Strategy 1: Dictionary matching (if we have good matches)
        matching_words = self._get_matching_words(pattern, wrong_letters)
        
        if len(matching_words) >= 1:
            counts = Counter(ch for w in matching_words for ch in w if ch in available)
            total = sum(counts.values())
            
            if total > 0:
                probs = {ch: counts[ch] / total for ch in available}
                
                # Add context boosting
                context_scores = self._get_context_scores(pattern, available)
                if context_scores:
                    max_context = max(context_scores.values()) if context_scores else 1
                    if max_context > 0:
                        for ch in available:
                            boost = context_scores.get(ch, 0) / max_context * 0.6
                            probs[ch] = probs.get(ch, 0.001) * (1 + boost)
                
                # Normalize and sharpen
                s = sum(probs.values())
                if s > 0:
                    probs = {ch: (p/s)**1.3 for ch, p in probs.items()}
                    s = sum(probs.values())
                    return {ch: p/s for ch, p in probs.items()}
        
        # Strategy 2: Positional + context model
        pos_scores = defaultdict(float)
        length_freq = self.length_letter_freq.get(length, Counter())
        length_total = sum(length_freq.values()) or 1
        
        for i, ch in enumerate(pattern):
            if ch == '_':
                for letter in available:
                    # Position-specific
                    pos_scores[letter] += self.position_probs[length].get(f"{i}_{letter}", 0) * 3
                    # Length-specific
                    pos_scores[letter] += length_freq.get(letter, 0) / length_total * 2
        
        # Add context
        context_scores = self._get_context_scores(pattern, available)
        for letter in available:
            pos_scores[letter] += context_scores.get(letter, 0)
        
        if pos_scores:
            total = sum(pos_scores.values())
            if total > 0:
                return {ch: pos_scores[ch]/total for ch in available}
        
        # Strategy 3: Global frequencies (fallback)
        return {ch: self.letter_probs.get(ch, 1e-6) for ch in available}
    
    def suggest_next_letter(self, pattern, wrong_letters):
        probs = self.predict_letter_probs(pattern, wrong_letters)
        if not probs:
            return 'e'
        return max(probs, key=probs.get)
    
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)
    
    def load(self, path):
        with open(path, "rb") as f:
            obj = pickle.load(f)
        for attr in ['letter_probs', 'words_by_length', 'position_probs', 'bigram_probs', 
                     'trigram_probs', 'word_set', 'length_letter_freq', 'vc_patterns',
                     'ending_patterns', 'beginning_patterns', 'position_pairs']:
            setattr(self, attr, getattr(obj, attr, getattr(self, attr)))
        self.pattern_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0