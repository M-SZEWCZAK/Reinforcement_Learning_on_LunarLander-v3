import pandas as pd
import matplotlib.pyplot as plt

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