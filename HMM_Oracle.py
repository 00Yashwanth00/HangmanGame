import string
from collections import defaultdict

class HMM_Oracle:
    def __init__(self):
        self.words_by_length = defaultdict(list)
        self.emission_probs = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))

        self.alphabet = set(string.ascii_lowercase)
        self.is_trained = False 


    def load_corpus(self, corpus_path="corpus.txt"):
        print(f"Loading corpus from {corpus_path}...")
        with open(corpus_path, 'r') as f:
            for line in f:
                word = line.strip().lower()
                if word and word.isalpha():
                    self.words_by_length[len(word)].append(word)
        print(f"Corpus loaded. Found words for {len(self.words_by_length)} different lengths.")


    def train(self):
        print("Training HMM (calculating emission probabilities)...")

        for length, words in self.words_by_length.items():
            total_words = len(words)

            for i in range(length):
                counts = defaultdict(int)
                for word in words:
                    counts[word[i]] += 1

                for letter in self.alphabet:
                    prob = (counts[letter] + 1) / (total_words + len(self.alphabet))
                    self.emission_probs[length][i][letter] = prob

        self.is_trained = True
        print("Training complete.")


    def _matches_pattern(self, word, pattern):
        for i, p_char in enumerate(pattern):
            w_char = word[i]
            # 1. If pattern has a letter, word must match
            if p_char != '_' and p_char != w_char:
                return False
            # 2. If pattern has a blank, word's letter cannot be in another *known* spot
            if p_char == '_' and w_char in pattern:
                return False
        return True
    

    def get_letter_probabilities(self, pattern, force_blind=False):
            """
            Gets letter probabilities.
            If 'force_blind' is True, it *only* uses the general
            statistical model, even if it knows the word.
            """
            length = len(pattern)
            if length not in self.words_by_length:
                return {}

            # --- 1. Filter ---
            possible_words = []
            
            # If we are NOT forcing blindness, use the smart filter
            if not force_blind:
                for word in self.words_by_length[length]:
                    if self._matches_pattern(word, pattern):
                        possible_words.append(word)

            # --- 2. Score ---
            
            # If the filter found no words OR we are forced to be blind,
            # use the "Blind Oracle" fallback.
            if not possible_words:
                final_probs_fallback = defaultdict(float)
                blank_indices = [i for i, char in enumerate(pattern) if char == '_']
                
                for i in blank_indices:
                    # Add the probabilities for this blank position
                    for letter in self.alphabet: # Make sure you fixed the typo!
                        final_probs_fallback[letter] += self.emission_probs[length][i][letter]
                
                # Normalize (optional but good)
                total_prob_sum = sum(final_probs_fallback.values())
                if total_prob_sum > 0:
                    for letter in final_probs_fallback:
                        final_probs_fallback[letter] /= total_prob_sum
                return final_probs_fallback

            # --- 2b. Score (Original "All-Knowing" Logic) ---
            word_scores = {}
            total_score = 0
            blank_indices = [i for i, char in enumerate(pattern) if char == '_']

            for word in possible_words:
                score = 1.0
                for i in blank_indices:
                    letter = word[i]
                    score *= self.emission_probs[length][i][letter] 
                
                word_scores[word] = score
                total_score += score

            if total_score == 0:
                return {}

            # --- 3. Normalize & 4. Calculate Final Probabilities ---
            final_probs = defaultdict(float)
            for word, score in word_scores.items():
                weight = score / total_score
                
                for i in blank_indices:
                    letter = word[i]
                    final_probs[letter] += weight

            return final_probs

# --- Example of how to use it ---
if __name__ == "__main__":
    
    # 1. Initialize and train the oracle (only happens once)
    oracle = HMM_Oracle()
    try:
        oracle.load_corpus("corpus.txt") # Uses the REAL corpus now
    except FileNotFoundError:
        print("Error: corpus.txt not found.")
        print("Please make sure the 50,000-word corpus.txt file is in the same directory.")
        exit() # Quit the program if no corpus is found
        
    oracle.train()

    print("\n--- HMM Oracle Interactive Test ---")
    print("Enter a pattern (e.g., '__P_E') or type 'quit' to exit.")

    # 2. Start an infinite loop to ask for user input
    while True:
        pattern = input("\nEnter pattern: ").lower() # .lower() to standardize

        # 3. Check for the quit command
        if pattern == 'quit':
            break

        # 4. Check for a valid pattern
        if not pattern:
            continue
        if any(char not in string.ascii_lowercase and char != '_' for char in pattern):
            print("Error: Invalid pattern. Use only letters and underscores '_'.")
            continue
            
        print(f"\n--- Oracle Probabilities for pattern: '{pattern}' ---")
        
        # 5. Get and display the probabilities
        probabilities = oracle.get_letter_probabilities(pattern)

        if not probabilities:
            print("No matching words found or no blanks to fill.")
            continue

        # Sort for readability
        sorted_probs = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
        
        count = 0
        for letter, prob in sorted_probs:
            # Only show letters that are not already in the pattern
            if letter not in pattern:
                print(f"  {letter}: {prob:.2%}")
                count += 1
            
            # Stop after showing the top ~10 most likely guesses
            if count >= 10:
                break