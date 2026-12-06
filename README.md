# BlackjackZero

A compact reinforcement-learning project that teaches an agent to play blackjack with tabular Q-learning.

BlackjackZero trains on Gymnasium's `Blackjack-v1`, uses epsilon-greedy exploration and the off-policy Q-learning update, then plots training diagnostics and plays a handful of greedy evaluation hands in a rendered window.

## Results

![Training metrics after 100,000 episodes](docs/training_metrics.png)

The plot shows a 100,000-episode run:

- Moving-average episode reward climbs from roughly `-0.4` to about `-0.05` to `-0.1`.
- Win rate settles around **40-45%**.
- Epsilon decays linearly to its final value of `0.1`.
- The moving-average TD error shrinks toward zero as learning stabilizes.

These numbers are expected. `Blackjack-v1` is a simplified game (no double, split, insurance, or betting), so even near-optimal fixed-bet play has a negative expected value. This project is an RL exercise, not a casino-beating system.

## Project structure

```text
.
├── main.py                     # hyperparameters, training loop, orchestration
├── requirements.txt            # pinned dependencies
├── docs/
│   └── training_metrics.png    # example training run
└── src/
    ├── agent.py                # tabular Q-learning agent
    ├── blackjack.py            # environment factory and reset helper
    ├── evaluation.py           # greedy rendered evaluation
    └── plotting.py             # training-metric plots
```

| Path | Purpose |
| --- | --- |
| `main.py` | Defines hyperparameters, trains the agent, and calls plotting/evaluation. |
| `src/agent.py` | Q-table, epsilon-greedy action selection, Bellman/TD update, epsilon decay. |
| `src/blackjack.py` | Creates `Blackjack-v1` (optionally with a render mode) and resets episodes. |
| `src/evaluation.py` | Runs greedy evaluation episodes in a human-rendered environment. |
| `src/plotting.py` | Computes moving averages and saves/displays the four-panel metrics figure. |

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

The script:

1. Trains for `100,000` episodes with a progress bar.
2. Saves and displays `training_metrics.png` (close the plot window to continue).
3. Plays `5` greedy evaluation episodes in a pygame window.
4. Prints each result and an average-reward summary.

Training itself completes quickly; the rendered evaluation runs at 4 frames per second and is usually the slower part.

## How it works

### Environment

- Gymnasium `Blackjack-v1` with `sab=True`
- Infinite deck (cards are drawn with replacement)
- Actions: `0` = stick, `1` = hit
- Observation: `(player_sum, dealer_upcard, usable_ace)`
- Terminal rewards: `+1` win, `0` draw, `-1` loss
- No double, split, insurance, or betting; a natural blackjack pays `1:1`

The environment follows Example 5.1 from Sutton and Barto's *Reinforcement Learning: An Introduction*.

### Q-learning

For each step, the agent updates the Q-value of the action it took:

```text
Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
```

The bootstrap term is disabled on terminal transitions, so a final win/loss uses only the immediate reward.

Action selection is epsilon-greedy:

- With probability `epsilon`, choose a random action to explore.
- Otherwise choose the action with the highest Q-value to exploit.

Epsilon decays linearly once per episode:

```text
epsilon <- max(epsilon_final, epsilon - epsilon_decay)
```

### Hyperparameters

All values live at the top of `main.py`.

| Parameter | Value | Notes |
| --- | --- | --- |
| `LEARNING_RATE` | `0.01` | Q-learning step size |
| `N_EPISODES` | `100_000` | Training episodes |
| `EPSILON_INITIAL` | `1.0` | Start fully exploratory |
| `EPSILON_DECAY` | `1.0 / (100_000 / 2)` | Linear decay per episode |
| `EPSILON_FINAL` | `0.1` | Minimum exploration |
| `DISCOUNT_FACTOR` | `1.0` | No discounting for short episodic hands |
| `EVAL_EPISODES` | `5` | Rendered demo episodes |

## Evaluation

`src/evaluation.py` creates a fresh environment with `render_mode="human"` and plays greedy episodes (`greedy=True`, no exploration). It prints the outcome of each hand and a win/draw/loss summary with average reward.

Five rendered episodes are only a demo. For a statistically meaningful win-rate or expected-value estimate, run many more episodes headless and aggregate the terminal rewards.

## Limitations and roadmap

- The environment is deliberately simplified: no double, split, 3:2 naturals, insurance, betting, or card counting.
- The Q-table is tabular and grows as new states are visited.
- Fixed-bet play against these rules has negative expectation; the agent cannot beat the house edge.
- Planned extensions:
  - a custom casino-style environment with double, split, and 3:2 naturals
  - an optional finite shoe with count-aware observations and bet sizing for a genuine advantage-play experiment

## Troubleshooting

- **Training appears stuck after the progress bar** — the matplotlib window is open; close it to continue to evaluation.
- **Pygame/display errors** — the evaluation step needs a graphical display. `SDL_VIDEODRIVER=dummy` can be used for non-visual smoke tests.
- **`File is not a Windows BMP file`** — a source-built `pygame` is missing image support. Reinstall from `requirements.txt` so `pygame-ce` is used.

## License

No license is currently specified for this project.
