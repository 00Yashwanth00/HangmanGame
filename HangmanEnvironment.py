import random
import string
import os

class HangmanEnvironment:
    """
    A simple Hangman game environment.
    MODIFIED to use all lowercase letters to match HMM_Oracle.
    """
    
    def __init__(self, max_lives=6):
        self.word_list = []
        self.max_lives = max_lives
        self.alphabet = set(string.ascii_lowercase)
        
        # --- Current Game State ---
        self.secret_word = ""
        self.pattern = ""
        self.lives_left = 0
        self.guessed_letters = set()
        self.done = False # Is the game over?
        self.wrong_guesses = 0
        self.repeated_guesses = 0

    def load_corpus(self, corpus_path="corpus.txt"):
        """Loads the corpus file to be used for picking words."""
        print(f"Loading corpus from {corpus_path}...")
        try:
            with open(corpus_path, 'r') as f:
                for line in f:
                    word = line.strip().lower() # Use lowercase
                    if word and word.isalpha() and 4 <= len(word) <= 12:
                        self.word_list.append(word)
            
            if not self.word_list:
                print("Error: Corpus loaded but no valid words found.")
                return False
                
            print(f"Corpus loaded. {len(self.word_list)} words ready.")
            return True
        except FileNotFoundError:
            print(f"Error: {corpus_path} not found.")
            return False

    def reset(self):
        """Starts a new game (episode)."""
        if not self.word_list:
            raise Exception("Cannot reset: Word list is empty. Did you call load_corpus?")
            
        self.secret_word = random.choice(self.word_list)
        self.pattern = "_" * len(self.secret_word)
        self.lives_left = self.max_lives
        self.guessed_letters = set()
        self.done = False
        self.wrong_guesses = 0
        self.repeated_guesses = 0
        
        return self.pattern

    def step(self, guess):
        """
        Processes a single guess (action) from the player.
        Returns (new_pattern, reward, done)
        """
        guess = guess.lower() # Ensure lowercase
        
        reward = 0
        
        if self.done:
            return self.pattern, 0, self.done

        if guess not in self.alphabet:
            # Invalid action, but not a game-losing move
            self.repeated_guesses += 1
            reward = -2 # Penalty for invalid action (counts as repeated)
            return self.pattern, reward, self.done
            
        if guess in self.guessed_letters:
            self.repeated_guesses += 1
            reward = -2 # Penalty for repeated guess (as per PDF)
            return self.pattern, reward, self.done

        self.guessed_letters.add(guess)

        if guess in self.secret_word:
            reward = 5 # Positive reward for a hit
            new_pattern_list = list(self.pattern)
            for i, char in enumerate(self.secret_word):
                if char == guess:
                    new_pattern_list[i] = guess
            self.pattern = "".join(new_pattern_list)
        else:
            self.wrong_guesses += 1
            reward = -5 # Penalty for a miss (as per PDF)
            self.lives_left -= 1

        if self.pattern == self.secret_word:
            self.done = True
            reward += 2000 # Big bonus for winning
        elif self.lives_left <= 0:
            self.done = True
            reward = -100 # Extra penalty for losing the game

        return self.pattern, reward, self.done

    def get_state_tuple(self):
        """Returns the simple state for the Q-Table."""
        blanks = self.pattern.count('_')
        return (self.lives_left, blanks)