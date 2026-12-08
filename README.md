# BlackjackZero

A compact reinforcement-learning project that teaches an agent to play a casino-style blackjack variant with tabular Q-learning.

BlackjackZero trains on a custom Gymnasium environment with **double down** and **split** support, uses epsilon-greedy exploration with legal-action masks, and applies the off-policy Q-learning update. After training it plots diagnostics and plays a handful of greedy evaluation hands in a rendered window.

## Results

![Training metrics after 100,000 episodes](docs/training_metrics.png)

The plot shows a 100,000-episode run:

- Moving-average episode reward climbs from roughly `-0.5` to about `-0.05` to `-0.1`.
- Per-hand win rate settles around **40-43%**.
- Epsilon decays linearly to its final value of `0.1`.
- The moving-average TD error shrinks toward zero as learning stabilizes.

Per-hand win rate is not the same as expected value: pushes are not wins, while naturals pay `3:2` and doubled hands pay twice the unit bet. With a fixed unit bet, even near-optimal play still has a small negative expectation. This project is an RL exercise, not a casino-beating system.

## Project structure

```text
.
├── main.py                          # hyperparameters, training loop, orchestration
├── requirements.txt                 # pinned dependencies
├── docs/
│   └── training_metrics.png         # example training run
├── src/
│   ├── agent.py                     # action-masked tabular Q-learning agent
│   ├── blackjack.py                 # classic/casino environment factories
│   ├── casino_blackjack.py          # casino rules, hand state, environment
│   ├── evaluation.py                # greedy rendered evaluation
│   └── plotting.py                  # training-metric plots
└── tests/
    ├── test_agent.py
    ├── test_casino_blackjack.py
    └── test_training_integration.py
```

| Path | Purpose |
| --- | --- |
| `main.py` | Defines hyperparameters, trains the agent, and calls plotting/evaluation. |
| `src/agent.py` | Q-table, masked epsilon-greedy action selection, Bellman/TD update, epsilon decay. |
| `src/blackjack.py` | Creates the classic `Blackjack-v1` environment or the casino variant. |
| `src/casino_blackjack.py` | Casino rules, multi-hand state, double/split logic, action masks, settlement. |
| `src/evaluation.py` | Runs greedy evaluation episodes and reports per-hand outcomes. |
| `src/plotting.py` | Computes moving averages and saves/displays the four-panel metrics figure. |
| `tests/` | Unit and integration tests for the agent and environment. |

## Setup

Requirements:

- **Python 3.12+** (`numpy==2.5.5` requires Python >= 3.12; tested with Python 3.14.10 on Linux)
- A graphical display for the evaluation window

```bash
git clone git@github.com:anthonyliao77/BlackjackZero.git
cd BlackjackZero
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Rendering uses Gymnasium's pygame backend. `requirements.txt` pins `pygame-ce`, a drop-in replacement that provides the `pygame` module with working image support on Python 3.14.

## Usage

Run from the repository root:

```bash
python main.py
```

By default, the script trains the casino variant (`ENV_VARIANT = "casino"` in `main.py`). Set `ENV_VARIANT = "classic"` to train on Gymnasium's simplified `Blackjack-v1` baseline instead.

The script:

1. Trains for `100,000` episodes with a progress bar.
2. Saves and displays `training_metrics.png` (close the plot window to continue).
3. Plays `5` greedy evaluation episodes in a pygame window.
4. Prints each episode's hands and an average-reward summary.

Training itself completes quickly; the rendered evaluation runs at 4 frames per second and is usually the slower part.

Run the test suite with:

```bash
python -m unittest discover -s tests -t . -v
```

## How it works

### Environment

The casino environment uses an infinite deck and the following rules:

- A natural blackjack pays `3:2`; naturals push against a dealer natural.
- Dealer stands on soft 17 and peeks for blackjack on an Ace or 10 upcard.
- Double down is allowed on any first two cards; double after split is enabled.
- Split is allowed on equal-value cards up to 2 hands.
- Split aces receive one card each and cannot be hit or resplit.
- Fixed unit bet, no insurance, no card counting.

The action space is `Discrete(4)`:

| Action | Meaning |
| --- | --- |
| `0` | Stick |
| `1` | Hit |
| `2` | Double down |
| `3` | Split |

Legal actions vary by state, so every `reset()` and `step()` returns `info["action_mask"]`. Natural and dealer-blackjack hands enter a short pending-terminal state where only stick is legal; the following step returns the final reward.

The observation is a fixed-length tuple:

```text
(
  dealer_upcard,
  active_hand_index,
  number_of_hands,
  for each hand slot:
      hand_sum,
      usable_ace,
      done,
      doubled,
  can_double,
  can_split,
)
```

Unused hand slots are zero-padded. At the terminal state, `active_hand_index = max_hands`, all hand slots are done, and the action mask is empty.

### Q-learning

For each step, the agent updates the Q-value of the action it took:

```text
Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
```

The bootstrap term is disabled on terminal transitions, so a final win/loss uses only the immediate reward. Illegal next actions are excluded from the bootstrap target, and terminal updates never evaluate an all-false mask.

Action selection is masked epsilon-greedy:

- With probability `epsilon`, choose a random **legal** action to explore.
- Otherwise choose the highest-Q **legal** action to exploit.

Epsilon decays linearly once per episode:

```text
epsilon <- max(epsilon_final, epsilon - epsilon_decay)
```

### Hyperparameters

All values live at the top of `main.py`.

| Parameter | Value | Notes |
| --- | --- | --- |
| `ENV_VARIANT` | `"casino"` | Use `"classic"` for the Gymnasium baseline |
| `LEARNING_RATE` | `0.01` | Q-learning step size |
| `N_EPISODES` | `100_000` | Training episodes |
| `EPSILON_INITIAL` | `1.0` | Start fully exploratory |
| `EPSILON_DECAY` | `1.0 / (100_000 / 2)` | Linear decay per episode |
| `EPSILON_FINAL` | `0.1` | Minimum exploration |
| `DISCOUNT_FACTOR` | `1.0` | No discounting for short episodic hands |
| `EVAL_EPISODES` | `5` | Rendered demo episodes |

## Evaluation

`src/evaluation.py` creates a fresh rendered environment and plays greedy episodes (`greedy=True`, no exploration). For the casino variant it reports each hand's outcome, the episode's net result, and a win/push/loss summary with average reward per hand.

Five rendered episodes are only a demo. For a statistically meaningful win-rate or expected-value estimate, run many more episodes without rendering and aggregate the terminal `info["hand_results"]`.

## Limitations and roadmap

- The environment is still simplified: no insurance, no betting spread, no card counting, and at most 2 split hands.
- Split rules use card values, so all ten-value cards are treated as the same split rank.
- Split aces cannot be resplit.
- The Q-table is tabular and grows as new states are visited; split states are relatively rare.
- Fixed-bet play against these rules still has negative expectation.
- Planned extensions:
  - an optional finite shoe with count-aware observations and bet sizing for an advantage-play experiment
  - configurable 4-hand splits and resplit-aces rules
  - headless evaluation utilities for larger sample sizes

## Troubleshooting

- **`ModuleNotFoundError: No module named 'src'`** — run `python main.py` from the repository root, not from inside `src/`.
- **Training appears stuck after the progress bar** — the matplotlib window is open; close it to continue to evaluation.
- **Pygame/display errors** — the evaluation step needs a graphical display. `SDL_VIDEODRIVER=dummy` can be used for non-visual smoke tests.
- **`File is not a Windows BMP file`** — a source-built `pygame` is missing image support. Reinstall from `requirements.txt` so `pygame-ce` is used.

## License

No license is currently specified for this project.
