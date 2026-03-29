from dqn_pong_common import (
    TrainConfig,
    build_arg_parser,
    config_from_args,
    evaluate_agent,
    train_dqn,
)


def main() -> None:
    defaults = TrainConfig(
        save_dir="outputs/demo",
        run_name="pong_demo",
        num_episodes=60,
        replay_capacity=20_000,
        min_replay_size=1_000,
        eval_episodes=3,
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