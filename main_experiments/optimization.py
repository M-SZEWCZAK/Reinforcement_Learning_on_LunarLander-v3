
from __future__ import annotations

import optuna
import numpy as np


from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.evaluation import evaluate_policy

from environments import EnvBuilder
import os


def optimize_ppo(space,study_name,gravity=-10.0,turbulence_power=1.5,enable_wind=False,wind_power=15.0,max_episode_steps=None,total_timesteps=100000):
    train_seeds = (42, 144, 2137)
    eval_seeds = (1001, 1002, 1003)
    eval_episodes = 1
    n_trials = 2
    os.makedirs("results", exist_ok=True)
    storage = "sqlite:///results/optuna.db"
    builder=EnvBuilder()
    def objective(trial: optuna.Trial):


        params = {
            "learning_rate": trial.suggest_float(
                "learning_rate", 1e-5, 1e-3, log=True
            ),
            "n_steps": trial.suggest_categorical(
                "n_steps", [512, 1024, 2048, 4096]
            ),
            "batch_size": trial.suggest_categorical(
                "batch_size", [64, 128, 256]
            ),
            "gamma": trial.suggest_float(
                "gamma", 0.95, 0.999
            ),
            "gae_lambda": trial.suggest_float(
                "gae_lambda", 0.90, 0.99
            ),
            "ent_coef": trial.suggest_float(
                "ent_coef", 1e-8, 0.02, log=True
            ),
        }

        # 2. Run independent training experiments

        all_rewards = []
        seed_rewards = []

        for train_seed in train_seeds:

            train_env = DummyVecEnv([
                lambda seed=train_seed: builder.make_env(
                    space=space,
                    env_idx=0,
                    seed=seed,
                    gravity=gravity,
                    turbulence_power=turbulence_power,
                    enable_wind=enable_wind,
                    wind_power=wind_power,
                    max_episode_steps=max_episode_steps,
                )
            ])

            try:
                model = PPO(
                    "MlpPolicy",
                    train_env,
                    seed=train_seed,
                    verbose=0,
                    **params,
                )

                model.learn(
                    total_timesteps=total_timesteps
                )

                # 3. Evaluate the trained agent

                current_seed_rewards = []

                for eval_seed in eval_seeds:

                    eval_env = DummyVecEnv([
                        lambda seed=eval_seed: builder.make_env(
                            space=space,
                            env_idx=1,
                            seed=seed,
                            gravity=gravity,
                            turbulence_power=turbulence_power,
                            enable_wind=enable_wind,
                            wind_power=wind_power,
                            max_episode_steps=max_episode_steps,
                        )
                    ])

                    try:
                        # Set seed for the next environment reset
                        eval_env.seed(eval_seed)

                        mean_reward, _ = evaluate_policy(
                            model,
                            eval_env,
                            n_eval_episodes=eval_episodes,
                            deterministic=True,
                        )

                        current_seed_rewards.append(mean_reward)

                    finally:
                        eval_env.close()

                seed_mean = float(
                    np.mean(current_seed_rewards)
                )

                seed_rewards.append(seed_mean)
                all_rewards.extend(current_seed_rewards)

            finally:
                train_env.close()

        # 4. Aggregate results

        mean_reward = float(np.mean(all_rewards))
        std_reward = float(np.std(all_rewards))

        trial.set_user_attr(
            "reward_std", std_reward
        )

        trial.set_user_attr(
            "seed_rewards", seed_rewards
        )

        trial.set_user_attr(
            "individual_rewards", all_rewards
        )

        print(
            f"Trial {trial.number} | "
            f"Mean: {mean_reward:.2f} | "
            f"Std: {std_reward:.2f}"
        )

        return mean_reward

    # 5. Create Optuna study

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=storage is not None,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    # 6. Run optimization

    study.optimize(
        objective,
        n_trials=n_trials,
    )

    return study
