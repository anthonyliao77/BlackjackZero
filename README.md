# BlackjackZero

A compact reinforcement-learning project that teaches agents to play a casino-style blackjack variant with tabular Q-learning and a PyTorch Deep Q-Network (DQN).

BlackjackZero trains on a custom Gymnasium environment with **double down** and **split** support, uses epsilon-greedy exploration with legal-action masks, and applies off-policy learning. Tabular Q-learning remains the default; DQN is available with `--agent dqn`. After training, the selected agent is plotted and evaluated with greedy rendered hands.

## Results

### Tabular Q-learning

![Tabular training metrics after 100,000 episodes](docs/training_metrics.png)

The plot shows a 100,000-episode tabular run:

- Moving-average episode reward climbs from roughly `-0.5` to about `-0.05` to `-0.1`.
- Per-hand win rate settles around **40-43%**.
- Epsilon decays linearly to its final value of `0.1`.
- The moving-average TD error shrinks toward zero as learning stabilizes.

Per-hand win rate is not the same as expected value: pushes are not wins, while naturals pay `3:2` and doubled hands pay twice the unit bet. With a fixed unit bet, even near-optimal play still has a small negative expectation. This project is an RL exercise, not a casino-beating system.

### DQN

![DQN training metrics after 100,000 episodes](docs/dqn_training_metrics.png)

The DQN plot shows a 100,000-episode run with about 36,000 gradient updates:

- Moving-average episode reward improves from roughly `-0.55` to about `-0.05` to `-0.1`, with more variance than the tabular run.
- Per-hand win rate rises from roughly **28-30%** early in training and settles around **40-43%**.
- Epsilon decays linearly from `1.0` to `0.05` over the first 50,000 episodes.
- The moving-average TD error rises sharply early and then trends down toward roughly `0.64` by the end of training.

The DQN's TD-error x-axis is **gradient updates**, not episodes, because the network is updated once every four environment steps. Results vary with random seed and hyperparameters.

## Project structure

```text
.
├── main.py                          # CLI, shared training loop, orchestration
├── requirements.txt                 # pinned dependencies
├── docs/
│   ├── training_metrics.png         # example tabular training run
│   └── dqn_training_metrics.png     # example DQN training run
├── src/
│   ├── agent.py                     # action-masked tabular Q-learning agent
│   ├── blackjack.py                 # classic/casino environment factories
│   ├── casino_blackjack.py          # casino rules, hand state, environment
│   ├── dqn/
│   │   ├── agent.py                 # PyTorch DQN agent
│   │   ├── config.py                # DQN hyperparameters
│   │   ├── observation_encoder.py   # 13-value observation to 88 features
│   │   ├── q_network.py             # MLP Q-network
│   │   └── replay_memory.py         # transition replay buffer
│   ├── evaluation.py                # shared greedy rendered evaluation
│   └── plotting.py                  # training-metric plots
└── tests/
    ├── test_agent.py
    ├── test_casino_blackjack.py
    ├── test_dqn_agent.py
    ├── test_dqn_config.py
    ├── test_main.py
    ├── test_observation_encoder.py
    └── test_training_integration.py
```

| Path | Purpose |
| --- | --- |
| `main.py` | Parses CLI options, builds the selected agent, runs the shared masked loop, and calls plotting/evaluation. |
| `src/agent.py` | Q-table, masked epsilon-greedy action selection, Bellman/TD update, epsilon decay. |
| `src/blackjack.py` | Creates the classic `Blackjack-v1` environment or the casino variant. |
| `src/casino_blackjack.py` | Casino rules, multi-hand state, double/split logic, action masks, settlement. |
| `src/dqn/agent.py` | PyTorch DQN with replay, masked targets, target-network synchronization, and checkpoint support. |
| `src/dqn/config.py` | Validated DQN hyperparameters and epsilon schedule. |
| `src/dqn/observation_encoder.py` | Converts the environment tuple into the network's 88-feature vector. |
| `src/dqn/q_network.py` | Two-hidden-layer MLP mapping observations to action values. |
| `src/dqn/replay_memory.py` | Fixed-capacity replay buffer and uniform sampling. |
| `src/evaluation.py` | Runs greedy evaluation episodes for either agent and reports per-hand outcomes. |
| `src/plotting.py` | Computes moving averages and saves/displays the four-panel metrics figure. |
| `tests/` | Unit and integration tests for the environment, agents, encoder, CLI, and training loop. |

## Setup

Requirements:

- **Python 3.12+** (`numpy==2.5.5` requires Python >= 3.12; tested with Python 3.14.10 on Linux)
- PyTorch, installed from `requirements.txt`
- A graphical display for the evaluation window

```bash
git clone git@github.com:anthonyliao77/BlackjackZero.git
cd BlackjackZero
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For a CPU-only PyTorch installation, install the CPU wheel first:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

DQN training automatically uses CUDA when available. Use `--device cpu` or `--device cuda` to override that choice.

Rendering uses Gymnasium's pygame backend. `requirements.txt` pins `pygame-ce`, a drop-in replacement that provides the `pygame` module with working image support on Python 3.14.

## Usage

Run from the repository root. The default is the tabular agent:

```bash
python main.py
```

Train the DQN agent instead:

```bash
python main.py --agent dqn
```

For a short headless smoke run:

```bash
python main.py --agent dqn --episodes 1000 --eval-episodes 1 --no-render
```

The casino variant is the default (`ENV_VARIANT = "casino"` in `main.py`). Set `ENV_VARIANT = "classic"` to train the tabular agent on Gymnasium's simplified `Blackjack-v1` baseline instead. DQN currently supports the casino variant only because its observation encoder relies on the casino environment rules.

| Option | Default | Meaning |
| --- | --- | --- |
| `--agent {tabular,dqn}` | `tabular` | Agent implementation to train |
| `--episodes N` | `100000` | Training episodes |
| `--eval-episodes N` | `5` | Rendered greedy evaluation episodes |
| `--device {auto,cpu,cuda}` | `auto` | DQN compute device |
| `--seed N` | none | Seeds Python, NumPy, PyTorch, and the first environment reset |
| `--no-render` | off | Skip rendered evaluation |
| `--load PATH` | none | Load DQN weights before training |
| `--save PATH` | `dqn_model.pt` | Save the DQN checkpoint after training |

`--load` and `--save` are only valid with `--agent dqn`.

The selected agent is trained with a progress bar, then its metrics are saved and displayed:

- Tabular: `training_metrics.png`.
- DQN: `dqn_training_metrics.png` and `dqn_model.pt`.

Unless `--no-render` is set, the script then plays the requested number of greedy evaluation episodes in a pygame window and prints each episode's hands and an average-reward summary. Tabular training is fast; DQN training and rendered evaluation are slower. Close the matplotlib window to continue to evaluation.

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

### Tabular Q-learning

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

Tabular values live at the top of `main.py`; DQN defaults live in `src/dqn/config.py`.

| Parameter | Value | Notes |
| --- | --- | --- |
| `ENV_VARIANT` | `"casino"` | Use `"classic"` for the Gymnasium baseline |
| `LEARNING_RATE` | `0.01` | Tabular Q-learning step size |
| `N_EPISODES` | `100_000` | Default training episodes |
| `EPSILON_INITIAL` | `1.0` | Start fully exploratory |
| `EPSILON_FINAL` | `0.1` | Tabular minimum exploration |
| `DISCOUNT_FACTOR` | `1.0` | No discounting for short episodic hands |
| `EVAL_EPISODES` | `5` | Default rendered demo episodes |

Tabular epsilon decays linearly over the first half of the configured episode count. Changing `--episodes` therefore also adjusts the decay schedule for short runs.

DQN defaults:

| Parameter | Value |
| --- | --- |
| Hidden sizes | `(128, 128)` |
| Learning rate | `1e-3` |
| Discount factor | `1.0` |
| Batch size | `64` |
| Replay capacity | `100_000` |
| Warmup | `1_000` environment steps |
| Train frequency | `1` gradient step every `4` environment steps |
| Target sync | Every `1_000` gradient steps |
| Epsilon | `1.0` to `0.05` over `50_000` episodes |
| Loss | Huber |
| Gradient clipping | `10.0` |

### Deep Q-learning (DQN)

The DQN replaces the Q-table with a small PyTorch MLP. The 13-value casino observation is expanded to 88 one-hot/binary features by `CasinoObservationEncoder`:

- Dealer upcard: 10 features.
- Active hand index and hand count: 3 features each.
- Each hand: 32-value sum one-hot plus usable-ace, done, and doubled flags.
- Global double and split availability: 2 features.

The network maps 88 inputs through two 128-unit ReLU layers to 4 action values. A separate target network is synchronized periodically.

Training uses:

- A replay buffer of recent transitions, sampled uniformly in batches.
- Masked epsilon-greedy exploration so only legal actions are chosen.
- Masked Bellman targets, with terminal transitions bootstrapping from nothing.
- Huber loss, gradient clipping, and periodic target-network updates.

The checkpoint `dqn_model.pt` stores the online network weights. Loading restores the online and target networks for inference or starting another training run; optimizer state, epsilon, and step count are not resumed.

## Evaluation

`src/evaluation.py` accepts either agent through the shared `get_action(observation, action_mask, greedy)` interface. It creates a fresh rendered environment and plays greedy episodes (`greedy=True`, no exploration). For the casino variant it reports each hand's outcome, the episode's net result, and a win/push/loss summary with average reward per hand.

Five rendered episodes are only a demo. For a statistically meaningful win-rate or expected-value estimate, run many more episodes without rendering and aggregate the terminal `info["hand_results"]`.

## Limitations and roadmap

- The environment is still simplified: no insurance, no betting spread, no card counting, and at most 2 split hands.
- Split rules use card values, so all ten-value cards are treated as the same split rank.
- Split aces cannot be resplit.
- The tabular Q-table grows as new states are visited; split states are relatively rare.
- DQN training can be less stable and slower than the tabular baseline, especially on CPU.
- The DQN checkpoint does not include optimizer state or the epsilon schedule.
- Fixed-bet play against these rules still has negative expectation.
- Planned extensions:
  - an optional finite shoe with count-aware observations and bet sizing for an advantage-play experiment
  - configurable 4-hand splits and resplit-aces rules
  - headless evaluation utilities for larger sample sizes
  - full DQN resume checkpoints and additional network architectures

## Troubleshooting

- **`ModuleNotFoundError: No module named 'src'`** — run `python main.py` from the repository root, not from inside `src/`.
- **Training appears stuck after the progress bar** — the matplotlib window is open; close it to continue to evaluation.
- **`--device cuda` fails** — CUDA PyTorch is not installed or no GPU is available. Use `--device cpu` or `--device auto`.
- **DQN training is slow on CPU** — use `--episodes` for smoke runs and CUDA if available; the 100,000-episode default is intended for GPU or longer runs.
- **Pygame/display errors** — the evaluation step needs a graphical display. `SDL_VIDEODRIVER=dummy` can be used for non-visual smoke tests; `--no-render` skips evaluation entirely.
- **`File is not a Windows BMP file`** — a source-built `pygame` is missing image support. Reinstall from `requirements.txt` so `pygame-ce` is used.

## License

No license is currently specified for this project.
