"""
Interactive Demo Script
For viva and demonstration purposes
"""

import os
import sys

try:
    from hmm_model import HangmanHMM
    from Hackman.rl_environment import HangmanEnvironment
    from Hackman.rl_agent import QLearningAgent
except ImportError:
    print("Error: Make sure all module files are in the same directory")
    sys.exit(1)


def play_demo_game(agent, word=None):
    """Play a single game with visualization"""
    # Load words if no word specified
    if word is None:
        with open('data/corpus.txt', 'r') as f:
            words = [line.strip() for line in f if line.strip()]
        import random
        word = random.choice(words)
    
    env = HangmanEnvironment([word], max_wrong_guesses=6)
    state = env.reset(word)
    
    print("\n" + "="*60)
    print("PLAYING HANGMAN - DEMO MODE")
    print("="*60)
    
    step = 0
    while not state['game_over']:
        step += 1
        print(f"\n--- Step {step} ---")
        env.render()
        
        # Get HMM probabilities
        hmm_probs = agent.hmm.get_letter_probabilities(
            state['masked_word'],
            state['guessed_letters']
        )
        
        # Show top 5 HMM predictions
        if hmm_probs:
            sorted_probs = sorted(hmm_probs.items(), key=lambda x: x[1], reverse=True)[:5]
            print(f"\nHMM Top 5 Predictions:")
            for letter, prob in sorted_probs:
                print(f"  {letter}: {prob:.3f}")
        
        # Agent chooses action
        action = agent.choose_action(state, training=False)
        
        if action is None:
            print("No valid actions remaining!")
            break
        
        print(f"\nAgent guesses: '{action}'")
        input("Press Enter to continue...")
        
        # Take action
        state, reward, done, info = env.step(action)
        print(f"Result: {'✓ CORRECT' if info['correct'] else '✗ WRONG'}")
        print(f"Reward: {reward:+.1f}")
    
    print("\n" + "="*60)
    env.render()
    print("="*60)
    
    return env.won, env.wrong_guesses


def compare_strategies(hmm, agent, test_words, num_games=10):
    """Compare HMM-only vs RL agent"""
    print("\n" + "="*60)
    print("STRATEGY COMPARISON")
    print("="*60)
    
    from Hackman.rl_environment import SimpleAgent
    
    # Test HMM-only
    print("\nTesting HMM-only strategy...")
    hmm_agent = SimpleAgent(hmm)
    env = HangmanEnvironment(test_words, max_wrong_guesses=6)
    
    hmm_wins = 0
    hmm_wrong_total = 0
    
    for _ in range(num_games):
        state = env.reset()
        done = False
        
        while not done:
            action = hmm_agent.choose_action(state)
            if action is None:
                break
            state, reward, done, info = env.step(action)
        
        if env.won:
            hmm_wins += 1
        hmm_wrong_total += env.wrong_guesses
    
    # Test RL agent
    print("Testing RL agent...")
    rl_wins = 0
    rl_wrong_total = 0
    
    for _ in range(num_games):
        state = env.reset()
        done = False
        
        while not done:
            action = agent.choose_action(state, training=False)
            if action is None:
                break
            state, reward, done, info = env.step(action)
        
        if env.won:
            rl_wins += 1
        rl_wrong_total += env.wrong_guesses
    
    # Display results
    print(f"\n{'Strategy':<20} {'Win Rate':<15} {'Avg Wrong':<15}")
    print("-" * 50)
    print(f"{'HMM Only':<20} {hmm_wins/num_games:>6.1%}{'':>8} {hmm_wrong_total/num_games:>6.2f}{'':>8}")
    print(f"{'RL Agent':<20} {rl_wins/num_games:>6.1%}{'':>8} {rl_wrong_total/num_games:>6.2f}{'':>8}")
    print("-" * 50)
    improvement = ((rl_wins - hmm_wins) / num_games) * 100
    print(f"Improvement: {improvement:+.1f} percentage points")


def interactive_mode(agent):
    """Interactive mode - user provides words"""
    print("\n" + "="*60)
    print("INTERACTIVE MODE")
    print("="*60)
    print("\nYou can watch the agent play any word you want!")
    print("Type 'quit' to exit.\n")
    
    while True:
        word = input("Enter a word (or 'quit'): ").strip().lower()
        
        if word == 'quit':
            break
        
        if not word.isalpha():
            print("Please enter a valid word (letters only)")
            continue
        
        won, wrong = play_demo_game(agent, word)
        
        print(f"\nResult: {'WON' if won else 'LOST'}")
        print(f"Wrong guesses: {wrong}/6")
        print()


def quick_stats():
    """Show quick statistics about the models"""
    print("\n" + "="*60)
    print("MODEL STATISTICS")
    print("="*60)
    
    # HMM stats
    if os.path.exists('models/hmm_model.pkl'):
        hmm = HangmanHMM.load('models/hmm_model.pkl')
        print(f"\nHMM Model:")
        print(f"  Total words in corpus: {len(hmm.all_words)}")
        print(f"  Word lengths: {min(len(w) for w in hmm.all_words)} to {max(len(w) for w in hmm.all_words)}")
        print(f"  Pattern database size: {sum(len(patterns) for patterns in hmm.word_patterns.values())}")
    
    # Agent stats
    if os.path.exists('models/agent_final.pkl'):
        import pickle
        with open('models/agent_final.pkl', 'rb') as f:
            agent_data = pickle.load(f)
        
        print(f"\nRL Agent:")
        print(f"  Q-table size: {len(agent_data['q_table'])} state-action pairs")
        print(f"  Final epsilon: {agent_data['epsilon']:.4f}")
        print(f"  Learning rate (α): {agent_data['alpha']}")
        print(f"  Discount factor (γ): {agent_data['gamma']}")
        
        if 'training_stats' in agent_data and agent_data['training_stats']:
            stats = agent_data['training_stats']
            if 'wins' in stats and stats['wins']:
                final_1000_wins = sum(stats['wins'][-1000:])
                print(f"  Final 1000 episodes win rate: {final_1000_wins/10:.1f}%")


def main_menu():
    """Main menu for demo"""
    # Check if models exist
    if not os.path.exists('models/hmm_model.pkl'):
        print("Error: HMM model not found!")
        print("Please run: python 1_hmm_model.py")
        return
    
    if not os.path.exists('models/agent_final.pkl'):
        print("Error: Trained agent not found!")
        print("Please run: python 4_train.py")
        return
    
    # Load models
    print("Loading models...")
    hmm = HangmanHMM.load('models/hmm_model.pkl')
    agent = QLearningAgent(hmm)
    agent.load('models/agent_final.pkl')
    agent.epsilon = 0.0  # No exploration in demo
    
    # Load test words
    with open('data/test.txt' if os.path.exists('data/test.txt') else 'data/corpus.txt', 'r') as f:
        test_words = [line.strip().lower() for line in f if line.strip()][:100]
    
    print("Models loaded successfully!")
    
    while True:
        print("\n" + "="*60)
        print("HANGMAN AI - DEMO MENU")
        print("="*60)
        print("\n1. Watch agent play a random game")
        print("2. Interactive mode (you choose the word)")
        print("3. Compare HMM-only vs RL agent")
        print("4. Show model statistics")
        print("5. Quick evaluation (10 games)")
        print("6. Exit")
        
        choice = input("\nSelect option (1-6): ").strip()
        
        if choice == '1':
            play_demo_game(agent)
        elif choice == '2':
            interactive_mode(agent)
        elif choice == '3':
            compare_strategies(hmm, agent, test_words, num_games=20)
        elif choice == '4':
            quick_stats()
        elif choice == '5':
            print("\nRunning quick evaluation...")
            env = HangmanEnvironment(test_words, max_wrong_guesses=6)
            wins = 0
            wrong_total = 0
            
            for i in range(10):
                state = env.reset()
                done = False
                while not done:
                    action = agent.choose_action(state, training=False)
                    if action is None:
                        break
                    state, reward, done, info = env.step(action)
                
                if env.won:
                    wins += 1
                wrong_total += env.wrong_guesses
                print(f"  Game {i+1}: {'WON' if env.won else 'LOST'} ({env.wrong_guesses} wrong)")
            
            print(f"\nResults: {wins}/10 wins, {wrong_total/10:.1f} avg wrong guesses")
        elif choice == '6':
            print("\nGoodbye!")
            break
        else:
            print("Invalid option. Please try again.")


if __name__ == "__main__":
    try:
        main_menu()
    except KeyboardInterrupt:
        print("\n\nDemo interrupted. Goodbye!")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()