"""
Evaluation and Regret tracking logic.
"""
import matplotlib.pyplot as plt
import numpy as np

class ExperimentTracker:
    def __init__(self, model_name: str, total_steps: int):
        self.model_name = model_name
        self.selections = np.zeros(total_steps, dtype=int)
        self.rewards = np.zeros(total_steps, dtype=int)
        self.regrets = np.zeros(total_steps, dtype=float)
        self.step = 0

    def record(self, arm_index: int, reward: int, regret: float):
        self.selections[self.step] = arm_index
        self.rewards[self.step] = reward
        self.regrets[self.step] = regret
        self.step += 1

    def get_cumulative_regret(self) -> np.ndarray:
        return np.cumsum(self.regrets)

    def get_total_conversions(self) -> int:
        return np.sum(self.rewards)


def plot_regret_curves(ab_tracker: ExperimentTracker, ts_tracker: ExperimentTracker, save_path: str = "regret_curve.png"):
    """Plots the cumulative regret comparison."""
    plt.figure(figsize=(10, 6))
    plt.plot(ab_tracker.get_cumulative_regret(), label="Traditional A/B Test", color="red", linewidth=2)
    plt.plot(ts_tracker.get_cumulative_regret(), label="Thompson Sampling (MAB)", color="blue", linewidth=2)
    
    plt.title("Cumulative Regret: Traditional A/B vs. Multi-Armed Bandit", fontsize=14)
    plt.xlabel("User Traffic (Time)", fontsize=12)
    plt.ylabel("Cumulative Regret (Lost Conversions)", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Plot successfully saved to {save_path}")