from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from environments import EnvBuilder


# def run_ppo_scenario(space,seed,total_timesteps, n_eval_episodes,base_dir=None,**params):
#     root = base_dir if base_dir is not None else Path.cwd()
#     train_log_dir = root / "logs" / f"main_ppo_{space}_seed_{seed}" / "train"
#     model_path = root / "models" / f"main_ppo_{space}_seed_{seed}"
#     model_path.parent.mkdir(parents=True, exist_ok=True)
#     builder = EnvBuilder()
#     train_env = DummyVecEnv(
#         [
#             lambda: builder.make_env(
#                 space=space,
#                 env_idx=0,
#                 seed=seed,
#                 log_dir=str(train_log_dir),
#             )
#         ]
#     )
#     model = PPO("MlpPolicy", train_env, seed=seed, verbose=1,**params)
#     model.learn(total_timesteps=total_timesteps)
#     model.save(str(model_path))
#     train_env.close()
#     eval_env = builder.make_env(space=space, env_idx=0, seed=10_000 + seed, log_dir=None)
#     returns = []
#
#     try:
#         for ep in range(n_eval_episodes):
#             obs, info = eval_env.reset(seed=10_000 + seed + ep)
#             ep_return = 0.0
#             done = False
#
#             while not done:
#                 action, _ = model.predict(obs, deterministic=True)
#                 obs, reward, terminated, truncated, info = eval_env.step(action)
#                 ep_return += float(reward)
#                 done = terminated or truncated
#
#             returns.append(ep_return)
#     finally:
#         eval_env.close()
#
#     returns_arr = np.array(returns)
#     print(
#         f"[PPO | {space} | seed={seed} | steps={total_timesteps}] "
#         f"Mean: {returns_arr.mean():.2f} | Std: {returns_arr.std():.2f} | "
#         f"Min: {returns_arr.min():.2f} | Max: {returns_arr.max():.2f}"
#     )
#     return returns_arr


def run_ppo_scenario(
    space,
    seed,
    total_timesteps,
    n_eval_episodes,
    base_dir=None,
    checkpoint_freq=10_000,
    eval_freq=10_000,
    resume=False,
    **params,
):
    root = Path(base_dir) if base_dir is not None else Path.cwd()
    run_name = f"main_ppo_{space}_seed_{seed}"
    train_log_dir = root / "logs" / run_name / "train"
    model_path = root / "models" / run_name
    checkpoint_dir = root / "models" / f"{run_name}_ckpt"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    builder = EnvBuilder()
    train_env = DummyVecEnv(
        [
            lambda: builder.make_env(
                space=space, env_idx=0, seed=seed, log_dir=str(train_log_dir)
            )
        ]
    )
    select_env = DummyVecEnv(
        [
            lambda: Monitor(
                builder.make_env(space=space, env_idx=0, seed=20_000 + seed, log_dir=None)
            )
        ]
    )

    callbacks = [
        CheckpointCallback(
            save_freq=checkpoint_freq,
            save_path=str(checkpoint_dir),
            name_prefix="ppo",
        ),
        EvalCallback(
            select_env,
            best_model_save_path=str(checkpoint_dir / "best"),
            log_path=str(checkpoint_dir / "eval"),
            eval_freq=eval_freq,
            n_eval_episodes=5,
            deterministic=True,
        ),
    ]

    try:
        checkpoints = list(checkpoint_dir.glob("ppo_*_steps.zip"))
        if resume and checkpoints:
            latest = max(checkpoints, key=lambda p: int(p.stem.split("_")[-2]))
            # Hyperparameters come from the checkpoint; **params is not applied
            model = PPO.load(latest, env=train_env)
            print(f"Resuming from {latest} at {model.num_timesteps} steps")
        else:
            model = PPO("MlpPolicy", train_env, seed=seed, verbose=1, **params)

        remaining = total_timesteps - model.num_timesteps
        if remaining > 0:
            model.learn(
                total_timesteps=remaining,
                callback=callbacks,
                reset_num_timesteps=model.num_timesteps == 0,
            )
        model.save(str(model_path))
    finally:
        train_env.close()
        select_env.close()

    eval_env = builder.make_env(space=space, env_idx=0, seed=10_000 + seed, log_dir=None)
    returns = []

    try:
        for ep in range(n_eval_episodes):
            obs, info = eval_env.reset(seed=10_000 + seed + ep)
            ep_return = 0.0
            done = False

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = eval_env.step(action)
                ep_return += float(reward)
                done = terminated or truncated

            returns.append(ep_return)
    finally:
        eval_env.close()

    returns_arr = np.array(returns)
    print(
        f"[PPO | {space} | seed={seed} | steps={total_timesteps}] "
        f"Mean: {returns_arr.mean():.2f} | Std: {returns_arr.std():.2f} | "
        f"Min: {returns_arr.min():.2f} | Max: {returns_arr.max():.2f}"
    )
    return returns_arr
def load_ppo_model(space: str, seed: int, base_dir=None, device: str = "auto"):
    root = Path(base_dir) if base_dir is not None else Path.cwd()
    model_path = root / "models" / f"main_ppo_{space}_seed_{seed}.zip"
    return PPO.load(str(model_path), device=device)

def run_inference(space: str, seed: int, n_episodes: int = 5, base_dir=None):
    model = load_ppo_model(space=space, seed=seed, base_dir=base_dir)
    builder = EnvBuilder()
    env = builder.make_env(space=space, env_idx=0, seed=20_000 + seed, log_dir=None)
    try:
        for _ in range(n_episodes):
            obs, info = env.reset()
            done = False
            ep_return = 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_return += float(reward)
                done = terminated or truncated
            print(f"Episode return: {ep_return:.2f}")
    finally:
        env.close()
def evaluate_model_on_multiple_seeds(model,space,episodes_per_seed=100,eval_seeds=None,verbose=False):
    builder = EnvBuilder()
    if eval_seeds is not None:
        evaluation_seeds=eval_seeds
    else:
        evaluation_seeds=[1,13,49,169,1025,2004,2006,25000,45000]
    ct=0
    results={seed:[] for seed in evaluation_seeds}
    for seed in evaluation_seeds:
        env = builder.make_env(space=space, env_idx=ct, seed=seed, log_dir=None)
        try:
            for _ in range(episodes_per_seed):
                obs, info = env.reset()
                done = False
                ep_return = 0.0
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    ep_return += float(reward)
                    done = terminated or truncated
                if verbose:
                    print(f"Episode return: {ep_return:.2f}")
                results[seed].append(ep_return)
        finally:
            env.close()
        ct+=1
    return results