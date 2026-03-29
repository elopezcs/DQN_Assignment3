from dqn_pong_common import (
    TrainConfig,
    build_arg_parser,
    config_from_args,
    evaluate_agent,
    train_dqn,
)


def main() -> None:
    defaults = TrainConfig(
        save_dir="outputs/full",
        run_name="pong_full",
        num_episodes=2000,
        replay_capacity=100_000,
        min_replay_size=5_000,
        eval_episodes=5,
        render=False,
    )

    parser = build_arg_parser(defaults)
    args = parser.parse_args()
    config = config_from_args(args, defaults)

    artifacts = train_dqn(config)

    if not args.skip_eval:
        evaluate_agent(config, artifacts["best_model"], episodes=config.eval_episodes)


if __name__ == "__main__":
    main()