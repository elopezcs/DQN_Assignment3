# Deep Q-Network for Atari Pong

## Overview

This project implements a Deep Q-Network (DQN) agent to play Atari Pong
using raw pixel inputs. The agent learns to control the paddle and win
against the built-in opponent through reinforcement learning.

## Key Features

-   CNN-based DQN architecture
-   Experience replay buffer
-   Target network stabilization
-   Epsilon-greedy exploration
-   Frame preprocessing and stacking (4 frames)

## Environment

-   ALE/Pong-v5 (configured to replicate PongDeterministic-v4)
-   Frame skip: 4
-   Deterministic setup

## Installation

``` bash
pip install -r requirements.txt
```

## Usage

### Run demo

``` bash
python dqn_pong_demo.py
```

### Full training

``` bash
python dqn_pong_full.py
```

### Run experiments

``` bash
python run_experiments.py --experiment all
```

### Generate plots

``` bash
python plot_results.py --runs label=path_to_csv
```

## Results

-   Final training reward: \~16--18
-   Evaluation reward: 20 (perfect score)
-   Agent consistently wins

## Experiments

-   Batch size: 8 vs 16 → batch 16 performs better
-   Target update: 10 vs 3 → update every 3 episodes performs better

## Project Structure

    dqn_pong_common.py
    dqn_pong_demo.py
    dqn_pong_full.py
    run_experiments.py
    plot_results.py
    assignment3_utils.py

## Conclusion

The DQN agent successfully learns to play Pong and achieves near-optimal
performance. Hyperparameter tuning significantly impacts learning
efficiency.

## Author

Edwin López
