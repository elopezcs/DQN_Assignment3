# RL Assignment 3: DQN on Pong

This package contains a submission-ready implementation for the Pong DQN assignment.

## Files

- `dqn_pong_common.py` - shared DQN, replay buffer, preprocessing integration, training loop, evaluation
- `dqn_pong_demo.py` - faster demo configuration
- `dqn_pong_full.py` - longer training configuration for stronger performance
- `run_experiments.py` - required assignment experiments
- `plot_results.py` - generates plots from CSV logs
- `assignment3_utils.py` - provided utility file from the assignment

## Expected input shape

The implementation uses 4 stacked grayscale frames with shape:

`(4, 84, 80)`

This matches the assignment note that when cropping is used, the per-frame shape becomes `84 x 80`.

## Install

Create a virtual environment, then install the required packages:

```bash
pip install -r requirements.txt
```

This will install PyTorch, Gymnasium, ALE, matplotlib, numpy, and pandas.

If Atari ROM support is missing in your local setup, install the accepted ROM package or follow ALE/Gymnasium instructions for the version you have installed.

## Quick test run

```bash
python dqn_pong_demo.py
```

## Full training run

```bash
python dqn_pong_full.py
```

## Run assignment experiments

Batch size experiment:

```bash
python run_experiments.py --experiment batch_size
```

Target update experiment:

```bash
python run_experiments.py --experiment target_update
```

Run both:

```bash
python run_experiments.py --experiment all
```

## Outputs

Each run saves:

- `*_training_log.csv`
- `*_eval_log.csv`
- `*_best.pt`
- `*_final.pt`
- `config.txt`

The plots script generates:

- `score_per_episode.png`
- `avg_reward_last_5.png`

## Notes

- Batch size defaults to `8`
- Target network update defaults to every `10` episodes
- Gamma defaults to `0.95`
- Epsilon follows the assignment rule: start `1.0`, decay by `0.995`, minimum `0.05`
- Reward is passed through `transform_reward(...)` from the provided helper
