from __future__ import annotations

import argparse
import csv
import math
import os
import random
from collections import deque, namedtuple
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import gymnasium as gym
import ale_py

gym.register_envs(ale_py)

from assignment3_utils import process_frame, transform_reward

Transition = namedtuple("Transition", ["state", "action", "reward", "next_state", "done"])


@dataclass
class TrainConfig:
    # Keep the assignment environment id as the requested target.
    # If it is unavailable in the installed Gymnasium/ALE version,
    # make_env() will fall back to an equivalent ALE configuration.
    env_id: str = "PongDeterministic-v4"

    seed: int = 42
    gamma: float = 0.95
    batch_size: int = 8
    learning_rate: float = 1e-4

    replay_capacity: int = 100_000
    min_replay_size: int = 5_000

    target_update_episodes: int = 10

    epsilon_start: float = 1.0
    epsilon_decay: float = 0.995
    epsilon_min: float = 0.05

    num_episodes: int = 1_500
    max_steps_per_episode: int = 10_000
    train_frequency: int = 4

    frame_stack: int = 4
    image_height: int = 84
    image_width: int = 80
    hidden_dim: int = 512

    save_dir: str = "outputs/default"
    run_name: str = "dqn_pong"
    save_model: bool = True

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    render: bool = False
    eval_episodes: int = 5
    fire_reset: bool = True
    grad_clip: float = 10.0

    @property
    def image_shape(self) -> Tuple[int, int]:
        return (self.image_height, self.image_width)

    @property
    def state_shape(self) -> Tuple[int, int, int]:
        return (self.frame_stack, self.image_height, self.image_width)


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.buffer: Deque[Transition] = deque(maxlen=capacity)

    def append(self, *args) -> None:
        self.buffer.append(Transition(*args))

    def sample(self, batch_size: int) -> Transition:
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))

    def __len__(self) -> int:
        return len(self.buffer)


class DQNCNN(nn.Module):
    def __init__(self, input_shape: Tuple[int, int, int], num_actions: int, hidden_dim: int = 512) -> None:
        super().__init__()
        channels, height, width = input_shape

        self.features = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, channels, height, width)
            flat_dim = self.features(dummy).view(1, -1).size(1)

        self.head = nn.Sequential(
            nn.Linear(flat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.head(x)


class DQNAgent:
    def __init__(self, state_shape: Tuple[int, int, int], num_actions: int, config: TrainConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.num_actions = num_actions

        self.online_net = DQNCNN(state_shape, num_actions, config.hidden_dim).to(self.device)
        self.target_net = DQNCNN(state_shape, num_actions, config.hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=config.learning_rate)
        self.loss_fn = nn.MSELoss()

    def act(self, state: np.ndarray, epsilon: float) -> int:
        if random.random() < epsilon:
            return random.randrange(self.num_actions)

        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.online_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def train_step(self, replay_buffer: ReplayBuffer, batch_size: int, gamma: float, grad_clip: float) -> float:
        batch = replay_buffer.sample(batch_size)

        states = torch.tensor(np.array(batch.state), dtype=torch.float32, device=self.device)
        actions = torch.tensor(batch.action, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.tensor(batch.reward, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor(np.array(batch.next_state), dtype=torch.float32, device=self.device)
        dones = torch.tensor(batch.done, dtype=torch.float32, device=self.device).unsqueeze(1)

        current_q = self.online_net(states).gather(1, actions)

        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            target_q = rewards + gamma * max_next_q * (1.0 - dones)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), grad_clip)
        self.optimizer.step()

        return float(loss.item())

    def update_target_network(self) -> None:
        self.target_net.load_state_dict(self.online_net.state_dict())

    def save(self, model_path: Path) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.online_net.state_dict(), model_path)

    def load(self, model_path: Path) -> None:
        state_dict = torch.load(model_path, map_location=self.device)
        self.online_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Deterministic mode is helpful for coursework reproducibility.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FrameProcessor:
    def __init__(self, image_shape: Tuple[int, int]) -> None:
        self.image_shape = image_shape

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        processed = process_frame(observation, self.image_shape)
        return processed.squeeze(0).squeeze(-1).astype(np.float32)


class FrameStackState:
    def __init__(self, stack_size: int, image_shape: Tuple[int, int]) -> None:
        self.stack_size = stack_size
        self.frames: Deque[np.ndarray] = deque(maxlen=stack_size)
        self.zero_frame = np.zeros(image_shape, dtype=np.float32)

    def reset(self, first_frame: np.ndarray) -> np.ndarray:
        self.frames.clear()
        for _ in range(self.stack_size - 1):
            self.frames.append(self.zero_frame.copy())
        self.frames.append(first_frame)
        return self.get_state()

    def append(self, frame: np.ndarray) -> np.ndarray:
        self.frames.append(frame)
        return self.get_state()

    def get_state(self) -> np.ndarray:
        return np.stack(list(self.frames), axis=0).astype(np.float32)


def make_env(config: TrainConfig):
    """
    Assignment target: PongDeterministic-v4

    Compatibility behavior:
    - First try the exact legacy id.
    - If unavailable in the installed Gymnasium/ALE version, fall back to
      ALE/Pong-v5 with settings that approximate the deterministic legacy setup.
    """
    render_mode = "human" if config.render else None

    if config.env_id == "PongDeterministic-v4":
        try:
            return gym.make("PongDeterministic-v4", render_mode=render_mode)
        except Exception:
            pass

    return gym.make(
        "ALE/Pong-v5",
        render_mode=render_mode,
        frameskip=4,
        repeat_action_probability=0.0,
        full_action_space=False,
    )


def get_action_meanings(env) -> List[str]:
    try:
        return env.unwrapped.get_action_meanings()
    except Exception:
        return []


def reset_env(
    env,
    frame_processor: FrameProcessor,
    state_stack: FrameStackState,
    seed: Optional[int],
    config: TrainConfig,
) -> Tuple[np.ndarray, Dict]:
    obs, info = env.reset(seed=seed)

    if config.fire_reset:
        meanings = get_action_meanings(env)
        if "FIRE" in meanings:
            fire_idx = meanings.index("FIRE")
            obs, _, terminated, truncated, info = env.step(fire_idx)
            if terminated or truncated:
                obs, info = env.reset(seed=seed)

    first_frame = frame_processor(obs)
    state = state_stack.reset(first_frame)
    return state, info


def epsilon_update(current_epsilon: float, decay: float, epsilon_min: float) -> float:
    """Apply decay to epsilon, ensuring it does not go below the minimum."""
    if current_epsilon >= epsilon_min:
        return max(current_epsilon * decay, epsilon_min)
    return epsilon_min


def warmup_replay_buffer(env, replay_buffer: ReplayBuffer, frame_processor: FrameProcessor, config: TrainConfig) -> None:
    """Fill the replay buffer with random transitions until it reaches the minimum size."""
    
    print(f"Filling replay buffer to {config.min_replay_size} transitions...")
    state_stack = FrameStackState(config.frame_stack, config.image_shape)
    state, _ = reset_env(env, frame_processor, state_stack, seed=config.seed, config=config)

    while len(replay_buffer) < config.min_replay_size:
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        reward = float(transform_reward(reward))
        next_frame = frame_processor(next_obs)
        next_state = state_stack.append(next_frame)

        replay_buffer.append(state, action, reward, next_state, done)
        state = next_state

        if done:
            state, _ = reset_env(env, frame_processor, state_stack, seed=None, config=config)

    print("Replay buffer warmup complete.")


def save_config(config: TrainConfig, save_dir: Path) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "config.txt", "w", encoding="utf-8") as f:
        for key, value in asdict(config).items():
            f.write(f"{key}: {value}\n")


def write_csv(rows: List[Dict], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_dqn(config: TrainConfig) -> Dict[str, Path]:
    """Train a DQN agent on the specified environment using the provided configuration."""

    set_global_seed(config.seed)

    save_dir = Path(config.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, save_dir)

    env = make_env(config)
    frame_processor = FrameProcessor(config.image_shape)
    replay_buffer = ReplayBuffer(config.replay_capacity)
    warmup_replay_buffer(env, replay_buffer, frame_processor, config)

    num_actions = env.action_space.n
    agent = DQNAgent(config.state_shape, num_actions, config)

    print(f"Using device: {agent.device}")
    if agent.device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("\nNetwork architecture:\n")
    print(agent.online_net)
    print(f"\nNumber of actions: {num_actions}\n")

    epsilon = config.epsilon_start
    global_steps = 0
    rows: List[Dict] = []

    best_reward = -math.inf
    best_model_path = save_dir / f"{config.run_name}_best.pt"
    final_model_path = save_dir / f"{config.run_name}_final.pt"

    for episode in range(1, config.num_episodes + 1):
        state_stack = FrameStackState(config.frame_stack, config.image_shape)
        state, _ = reset_env(env, frame_processor, state_stack, seed=None, config=config)

        episode_reward = 0.0
        episode_loss_values: List[float] = []
        episode_steps = 0
        done = False

        while not done and episode_steps < config.max_steps_per_episode:
            action = agent.act(state, epsilon)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            reward = float(transform_reward(reward))
            next_frame = frame_processor(next_obs)
            next_state = state_stack.append(next_frame)

            replay_buffer.append(state, action, reward, next_state, done)

            state = next_state
            episode_reward += reward
            global_steps += 1
            episode_steps += 1

            if global_steps % config.train_frequency == 0 and len(replay_buffer) >= config.batch_size:
                loss = agent.train_step(replay_buffer, config.batch_size, config.gamma, config.grad_clip)
                episode_loss_values.append(loss)

        if episode % config.target_update_episodes == 0:
            agent.update_target_network()

        epsilon = epsilon_update(epsilon, config.epsilon_decay, config.epsilon_min)

        rolling_rewards = [r["episode_reward"] for r in rows[-4:]] + [episode_reward]
        avg_last_5 = float(np.mean(rolling_rewards))
        mean_loss = float(np.mean(episode_loss_values)) if episode_loss_values else 0.0

        row = {
            "episode": episode,
            "global_steps": global_steps,
            "episode_steps": episode_steps,
            "episode_reward": episode_reward,
            "average_reward_last_5": avg_last_5,
            "epsilon": epsilon,
            "mean_loss": mean_loss,
            "replay_size": len(replay_buffer),
        }
        rows.append(row)

        print(
            f"Episode {episode:4d}/{config.num_episodes} | "
            f"steps={global_steps:8d} | "
            f"score={episode_reward:6.1f} | "
            f"avg_last_5={avg_last_5:6.2f} | "
            f"eps={epsilon:0.3f} | "
            f"loss={mean_loss:0.5f}"
        )

        if config.save_model and episode_reward >= best_reward:
            best_reward = episode_reward
            agent.save(best_model_path)

    if config.save_model:
        agent.save(final_model_path)

    train_csv = save_dir / f"{config.run_name}_training_log.csv"
    write_csv(rows, train_csv)

    env.close()

    artifacts = {
        "train_csv": train_csv,
        "best_model": best_model_path if best_model_path.exists() else final_model_path,
        "final_model": final_model_path,
        "config": save_dir / "config.txt",
    }
    return artifacts


def evaluate_agent(config: TrainConfig, model_path: str | Path, episodes: Optional[int] = None) -> Path:
    """Evaluate a trained DQN agent and log the results to a CSV file."""
    
    eval_episodes = episodes or config.eval_episodes

    env = make_env(config)
    frame_processor = FrameProcessor(config.image_shape)

    agent = DQNAgent(config.state_shape, env.action_space.n, config)
    agent.load(Path(model_path))

    rows: List[Dict] = []
    total_steps = 0

    for episode in range(1, eval_episodes + 1):
        state_stack = FrameStackState(config.frame_stack, config.image_shape)
        state, _ = reset_env(env, frame_processor, state_stack, seed=config.seed + episode, config=config)

        done = False
        episode_reward = 0.0
        episode_steps = 0

        while not done and episode_steps < config.max_steps_per_episode:
            action = agent.act(state, epsilon=0.0)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            reward = float(transform_reward(reward))
            next_frame = frame_processor(next_obs)
            state = state_stack.append(next_frame)

            episode_reward += reward
            episode_steps += 1
            total_steps += 1

        rows.append(
            {
                "episode": episode,
                "global_steps": total_steps,
                "episode_steps": episode_steps,
                "episode_reward": episode_reward,
            }
        )

        print(
            f"[Eval] Episode {episode}/{eval_episodes} | "
            f"score={episode_reward:.1f} | "
            f"steps={episode_steps}"
        )

    env.close()

    eval_path = Path(config.save_dir) / f"{config.run_name}_eval_log.csv"
    write_csv(rows, eval_path)
    return eval_path


def build_arg_parser(defaults: TrainConfig) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train DQN on Atari Pong with DQN")
    parser.add_argument("--save-dir", type=str, default=defaults.save_dir)
    parser.add_argument("--run-name", type=str, default=defaults.run_name)
    parser.add_argument("--env-id", type=str, default=defaults.env_id)
    parser.add_argument("--num-episodes", type=int, default=defaults.num_episodes)
    parser.add_argument("--max-steps-per-episode", type=int, default=defaults.max_steps_per_episode)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--target-update-episodes", type=int, default=defaults.target_update_episodes)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--epsilon-start", type=float, default=defaults.epsilon_start)
    parser.add_argument("--epsilon-decay", type=float, default=defaults.epsilon_decay)
    parser.add_argument("--epsilon-min", type=float, default=defaults.epsilon_min)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--replay-capacity", type=int, default=defaults.replay_capacity)
    parser.add_argument("--min-replay-size", type=int, default=defaults.min_replay_size)
    parser.add_argument("--train-frequency", type=int, default=defaults.train_frequency)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--eval-episodes", type=int, default=defaults.eval_episodes)
    parser.add_argument("--device", type=str, default=defaults.device)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace, defaults: TrainConfig) -> TrainConfig:
    return TrainConfig(
        env_id=args.env_id,
        seed=args.seed,
        gamma=args.gamma,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        replay_capacity=args.replay_capacity,
        min_replay_size=args.min_replay_size,
        target_update_episodes=args.target_update_episodes,
        epsilon_start=args.epsilon_start,
        epsilon_decay=args.epsilon_decay,
        epsilon_min=args.epsilon_min,
        num_episodes=args.num_episodes,
        max_steps_per_episode=args.max_steps_per_episode,
        train_frequency=args.train_frequency,
        frame_stack=defaults.frame_stack,
        image_height=defaults.image_height,
        image_width=defaults.image_width,
        hidden_dim=defaults.hidden_dim,
        save_dir=args.save_dir,
        run_name=args.run_name,
        save_model=True,
        device=args.device,
        render=args.render,
        eval_episodes=args.eval_episodes,
        fire_reset=defaults.fire_reset,
        grad_clip=defaults.grad_clip,
    )