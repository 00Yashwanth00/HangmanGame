import string
from HMM_Oracle import HMM_Oracle # Your HMM_Oracle.py file
from HangmanEnvironment import HangmanEnvironment # The updated hangman_env.py
from QLearningAgent import QLearningAgent # The new QLearningAgent.py
import pickle
import random # To save our trained Q-table

# --- 1. Initialization ---
print("Initializing all components...")
oracle = HMM_Oracle()
env = HangmanEnvironment()
agent = QLearningAgent(oracle=oracle, alphabet=set(string.ascii_lowercase))

# --- 2. Load Corpus & Train HMM ---
try:
    oracle.load_corpus("corpus.txt")
except FileNotFoundError:
    print("Error: corpus.txt not found. Exiting.")
    exit()
    
oracle.train()
env.load_corpus("corpus.txt")

# --- 3. Training Loop ---
NUM_EPISODES = 50000  # Number of games to play for training
print_every = 5000
total_reward = 0
total_wins = 0

print(f"Starting training for {NUM_EPISODES} episodes...")

for episode in range(1, NUM_EPISODES + 1):
    pattern = env.reset()
    state = agent.get_state(env)
    done = False

    while not done:
        # 1. Agent gets HMM advice and chooses an action
        ranked_guesses = agent.get_ranked_guesses(pattern, env.guessed_letters)
        action_rank, actual_guess = agent.choose_action(state, ranked_guesses, env.guessed_letters)
        
        # 2. Environment processes the action
        new_pattern, reward, done = env.step(actual_guess)
        
        # 3. Agent gets the new state
        next_state = agent.get_state(env)
        
        # 4. Agent learns from the transition
        agent.learn(state, action_rank, reward, next_state)
        
        # 5. Update for next loop
        state = next_state
        pattern = new_pattern
        
    # --- End of Episode ---
    total_reward += (reward if env.pattern == env.secret_word else -env.max_lives * 5) # Track rewards
    if env.pattern == env.secret_word:
        total_wins += 1

    # Print progress
    if episode % print_every == 0:
        print(f"Episode: {episode}/{NUM_EPISODES}")
        print(f"  Avg. Reward (last {print_every}): {total_reward / print_every:.2f}")
        print(f"  Win Rate (last {print_every}): {total_wins / print_every:.2%}")
        total_reward = 0
        total_wins = 0

print("Training complete.")

# --- 4. Save the trained Q-Table ---
with open("q_table.pkl", "wb") as f:
    pickle.dump(dict(agent.q_table), f)
print("Trained Q-Table saved to q_table.pkl")


# --- 5. Evaluation Loop ---
print("\nStarting evaluation...")
NUM_EVAL_GAMES = 2000 # As per PDF
agent.epsilon = 0.0 # Turn off exploration, full exploitation!

eval_wins = 0
total_wrong_guesses = 0
total_repeated_guesses = 0

for _ in range(NUM_EVAL_GAMES):
    pattern = env.reset()
    state = agent.get_state(env)
    done = False
    
    # --- HYBRID TRAINING: 50/50 split ---
    # force_blind = True:  Agent learns to play like "guato" (general stats)
    # force_blind = False: Agent learns to play like "paragenesia" (specific filter)
    force_blind = (random.random() < 0.5)

    while not done:
        # 1. Agent gets HMM advice and chooses an action
        ranked_guesses = agent.get_ranked_guesses(pattern, env.guessed_letters, force_blind=force_blind)
        action_rank, actual_guess = agent.choose_action(state, ranked_guesses, env.guessed_letters)
        
        # 2. Environment processes the action
        new_pattern, reward, done = env.step(actual_guess)
        
        # 3. Agent gets the new state
        next_state = agent.get_state(env)
        
        # 4. Agent learns from the transition
        agent.learn(state, action_rank, reward, next_state)
        
        # 5. Update for next loop
        state = next_state
        pattern = new_pattern
        
    # Game over, record stats
    if env.pattern == env.secret_word:
        eval_wins += 1
    
    total_wrong_guesses += env.wrong_guesses
    total_repeated_guesses += env.repeated_guesses

print("Evaluation complete.")

# --- 6. Final Score Calculation ---
success_rate = eval_wins / NUM_EVAL_GAMES
avg_wrong = total_wrong_guesses / NUM_EVAL_GAMES
avg_repeated = total_repeated_guesses / NUM_EVAL_GAMES

# From PDF: Final Score = (Success Rate * 2000) - (Total Wrong Guesses * 5) - (Total Repeated Guesses * 2)
# Note: The PDF is ambiguous if (Success Rate * 2000) uses the % (0-1) or (0-100).
# Based on the example, 1000 games, it seems to be the percentage.
# Let's use the formula exactly as written.
final_score = (success_rate * 2000) - (total_wrong_guesses * 5) - (total_repeated_guesses * 2)

print("\n--- FINAL RESULTS ---")
print(f"Games Played: {NUM_EVAL_GAMES}")
print(f"Success Rate: {success_rate:.2%}")
print(f"Avg. Wrong Guesses: {avg_wrong:.2f}")
print(f"Avg. Repeated Guesses: {avg_repeated:.2f}")
print("---")
print(f"Total Wrong Guesses: {total_wrong_guesses}")
print(f"Total Repeated Guesses: {total_repeated_guesses}")
print(f"\nFINAL SCORE: {final_score:.2f}")