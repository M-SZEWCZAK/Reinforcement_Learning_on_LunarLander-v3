import optuna
import pandas as pd
import matplotlib.pyplot as plt
import optuna.visualization as vis

def plot_learning_curve_from_log(path,title=None,save_path=None):
    df = pd.read_csv(path, skiprows=1)

    timesteps = df["l"].cumsum()
    rewards = df["r"]

    plt.figure(figsize=(12, 6))

    plt.plot(timesteps, rewards, alpha=0.2, label="Episode reward")

    plt.plot(
        timesteps,
        rewards.rolling(50, min_periods=1).mean(),
        linewidth=2,
        label="50-episode moving average"
    )

    plt.xlabel("Training timesteps")
    plt.ylabel("Episode reward")
    if title is not None:
        plt.title(title)
    else:
        plt.title("PPO Training Learning Curve")
    plt.legend()
    plt.grid()
    if save_path is not None:
        plt.savefig(save_path)
    plt.show()
def inspect_optuna_study(study_name,storage="sqlite:///results/optuna.db"):
    study = optuna.load_study(
        study_name=study_name,
        storage=storage,
    )
    for trial in study.trials:
        print(f"\nTrial {trial.number}")
        print(f"Value: {trial.value}")
        print(f"Parameters: {trial.params}")
        print(f"User attributes: {trial.user_attrs}")
    print("\nBest trial:")
    print(study.best_trial)
    print("\nBest parameters:")
    print(study.best_params)
    print("\nBest reward:")
    print(study.best_value)
    vis.plot_optimization_history(study).show()
    vis.plot_param_importances(study).show()
    vis.plot_slice(study).show()
    vis.plot_parallel_coordinate(study).show()
