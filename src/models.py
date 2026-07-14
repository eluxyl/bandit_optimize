"""
Experimentation Models: Traditional A/B vs. Bayesian Thompson Sampling.
"""
import numpy as np

class TraditionalABTest:
    """
    Routes traffic evenly during exploration phase. 
    After exploration, it routes 100% of traffic to the statistical winner.
    """
    def __init__(self, n_arms: int, exploration_steps: int):
        self.n_arms = n_arms
        self.exploration_steps = exploration_steps
        self.current_step = 0
        self.successes = np.zeros(n_arms)
        self.trials = np.zeros(n_arms)
        self.best_arm = None

    def select_arm(self) -> int:
        if self.current_step < self.exploration_steps:
            # Round-robin even distribution during the test phase
            return self.current_step % self.n_arms
        else:
            # Exploit phase: commit to the winner
            if self.best_arm is None:
                conversion_rates = self.successes / np.maximum(self.trials, 1)
                self.best_arm = int(np.argmax(conversion_rates))
            return self.best_arm

    def update(self, arm_index: int, reward: int):
        self.trials[arm_index] += 1
        self.successes[arm_index] += reward
        self.current_step += 1


class ThompsonSamplingBandit:
    """
    Dynamically routes traffic using Bayesian Beta distributions.
    Balances exploration and exploitation in real-time to minimize regret.
    """
    def __init__(self, n_arms: int):
        self.n_arms = n_arms
        # Initialize priors for Beta distribution: Beta(1, 1) represents a uniform prior
        self.alphas = np.ones(n_arms)
        self.betas = np.ones(n_arms)

    def select_arm(self) -> int:
        # Sample from the posterior distribution of each arm
        # Formula: theta_i ~ Beta(alpha_i, beta_i)
        samples = [np.random.beta(self.alphas[i], self.betas[i]) for i in range(self.n_arms)]
        return int(np.argmax(samples))

    def update(self, arm_index: int, reward: int):
        # Bayesian update rule for Beta-Binomial conjugate prior
        self.alphas[arm_index] += reward
        self.betas[arm_index] += (1 - reward)