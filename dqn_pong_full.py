from __future__ import annotations

from dqn_pong_common import TrainConfig, build_arg_parser, config_from_args, evaluate_agent, train_dqn


def main() -> None:
    defaults = TrainConfig(
        num_episodes=500,
        min_replay_size=5_000,
        replay_capacity=100_000,
        learning_rate=1e-4,
        save_dir="outputs/full",
        run_name="pong_full",
        eval_episodes=5,
    )
    parser = build_arg_parser(defaults)
    args = parser.parse_args()
    config = config_from_args(args, defaults)

    artifacts = train_dqn(config)
    if not args.skip_eval:
        evaluate_agent(config, artifacts["best_model"], config.eval_episodes)


if __name__ == "__main__":
    main()
