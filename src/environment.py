"""
Live Environment Simulator.
"""
import numpy as np

try:
    from ..config.settings import ExperimentConfig
except ImportError:
    from bandit_optimize.config.settings import ExperimentConfig

class LiveEnvironment:
    """Simulates user interactions based on hidden conversion rates."""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.optimal_rate = max(config.TRUE_RATES)
        np.random.seed(config.RANDOM_SEED)
        
    def pull_arm(self, arm_index: int) -> int:
        """
        Simulates showing a specific variant to a user.
        Returns 1 (Conversion) or 0 (No Conversion).
        """
        true_rate = self.config.TRUE_RATES[arm_index]
        return np.random.binomial(n=1, p=true_rate)
        
    def calculate_regret(self, arm_index: int) -> float:
        """
        Calculates the theoretical regret of choosing this arm over the optimal arm.
        Regret = (Best Possible Conversion Rate) - (Chosen Arm Conversion Rate)
        """
        return self.optimal_rate - self.config.TRUE_RATES[arm_index]