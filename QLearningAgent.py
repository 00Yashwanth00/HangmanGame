import random
from collections import defaultdict
import string

class QLearningAgent:
    """
    Implements the Q-Learning agent "brain".
    This agent learns a policy for *which* of the HMM's suggestions
    to pick, based on the current game state.
    """
    
    def __init__(self, oracle, alphabet, num_actions=6,
                 alpha=0.1, gamma=0.9, epsilon=0.1):
        """
        Initializes the agent.
        
        Args:
            oracle: A trained HMM_Oracle instance.
            alphabet: A set of lowercase letters (from string.ascii_lowercase).
            num_actions: Number of actions:
                         - 0-4: "Guess HMM's 1st/2nd/3rd/4th/5th best pick"
                         - 5: "Guess a random unguessed letter"
            alpha: Learning rate.
            gamma: Discount factor.
            epsilon: Exploration rate.
        """
        self.oracle = oracle
        self.alphabet = alphabet
        
        # Hyperparameters
        self.alpha = alpha  # Learning rate
        self.gamma = gamma  # Discount factor (how much to value future rewards)
        self.epsilon = epsilon # Exploration vs. Exploitation rate
        
        # Our "transformed" action space
        self.num_actions = num_actions # 0-4 for HMM picks, 5 for random
        
        # The Q-Table: self.q_table[(lives, blanks)][action_rank] = value
        self.q_table = defaultdict(lambda: defaultdict(float))

    def get_state(self, env):
        """Gets the simplified state (lives, blanks) from the environment."""
        return env.get_state_tuple()
        
    def get_ranked_guesses(self, pattern, guessed_letters, force_blind=False):
        """
        Asks the HMM for advice and returns a ranked list of
        *unguessed* letters.
        """
        # 1. Get probs from HMM (pass the force_blind flag)
        probs = self.oracle.get_letter_probabilities(pattern, force_blind=force_blind)
        
        # 2. Filter out already-guessed letters
        unguessed_probs = {letter: prob for letter, prob in probs.items() 
                           if letter not in guessed_letters}

        # 3. Sort by probability (highest first)
        sorted_probs = sorted(unguessed_probs.items(), 
                              key=lambda item: item[1], 
                              reverse=True)
        
        # 4. Return just the list of letters
        ranked_letters = [letter for letter, prob in sorted_probs]
        return ranked_letters

    def choose_action(self, state, ranked_letters, guessed_letters):
        """
        Chooses an action using an epsilon-greedy policy.
        Returns:
            action_rank (int): The index of the action (0-5).
            actual_guess (str): The letter to guess (e.t., 'e').
        """
        
        # --- 1. Exploration (choose a random action) ---
        if random.uniform(0, 1) < self.epsilon:
            action_rank = random.randint(0, self.num_actions - 1)
        
        # --- 2. Exploitation (choose the best-known action) ---
        else:
            q_values = self.q_table[state]
            if not q_values:
                # If we've never seen this state, just pick action 0
                action_rank = 0
            else:
                # Find the action_rank (0-5) with the highest Q-value
                action_rank = max(q_values, key=q_values.get)

        # --- 3. Map action_rank (0-5) to an actual letter ---
        
        # Actions 0-4: Try to map to the HMM's top 5 picks
        if action_rank < (self.num_actions - 1) and action_rank < len(ranked_letters):
            actual_guess = ranked_letters[action_rank]
        
        # Action 5 (or if HMM has no suggestions): Guess a random *unguessed* letter
        else:
            action_rank = self.num_actions - 1 # Ensure we learn this as the "random" action
            
            all_unguessed = self.alphabet - guessed_letters
            if all_unguessed:
                actual_guess = random.choice(list(all_unguessed))
            else:
                # This should never happen in a real game, but as a fallback:
                actual_guess = 'a' 

        return action_rank, actual_guess

    def learn(self, state, action_rank, reward, next_state):
        """
        Updates the Q-Table using the Q-Learning Bellman equation.
        """
        # 1. Get the Q-value for the action we *just* took
        old_q = self.q_table[state][action_rank]
        
        # 2. Get the *best* Q-value we can get from the *next* state
        next_max_q = 0.0
        if self.q_table[next_state]: # Check if next_state has any entries
             next_max_q = max(self.q_table[next_state].values())

        # 3. The Q-Learning formula
        # Q(s,a) = Q(s,a) + alpha * [reward + gamma * max(Q(s',a')) - Q(s,a)]
        new_q = old_q + self.alpha * (reward + self.gamma * next_max_q - old_q)
        
        # 4. Update the Q-Table
        self.q_table[state][action_rank] = new_q