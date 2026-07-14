"""
BanditOptimize: Dynamic Experimentation Pipeline.
Author: Gongyao Xu
"""

import os
import sys
import logging

if __package__ in (None, ""):
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    PARENT_ROOT = os.path.dirname(PROJECT_ROOT)
    if PARENT_ROOT not in sys.path:
        sys.path.insert(0, PARENT_ROOT)

    from bandit_optimize.config.settings import ExperimentConfig
    from bandit_optimize.src.environment import LiveEnvironment
    from bandit_optimize.src.models import TraditionalABTest, ThompsonSamplingBandit
    from bandit_optimize.src.evaluation import ExperimentTracker, plot_regret_curves
else:
    from .config.settings import ExperimentConfig
    from .src.environment import LiveEnvironment
    from .src.models import TraditionalABTest, ThompsonSamplingBandit
    from .src.evaluation import ExperimentTracker, plot_regret_curves

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")
logger = logging.getLogger("BanditOptimize")

def main():
    config = ExperimentConfig()
    logger.info(f"Initializing Experiment with {config.TOTAL_USERS} total simulated users.")
    logger.info(f"Variant Ground Truths: {list(zip(config.ARM_NAMES, config.TRUE_RATES))}")
    
    env = LiveEnvironment(config)
    n_arms = len(config.ARM_NAMES)
    
    # Initialize Models
    exploration_steps = int(config.TOTAL_USERS * config.AB_TEST_EXPLORATION_RATIO)
    ab_model = TraditionalABTest(n_arms=n_arms, exploration_steps=exploration_steps)
    ts_model = ThompsonSamplingBandit(n_arms=n_arms)
    
    # Initialize Trackers
    ab_tracker = ExperimentTracker("A/B Test", config.TOTAL_USERS)
    ts_tracker = ExperimentTracker("Thompson Sampling", config.TOTAL_USERS)
    
    logger.info(f"Running Traditional A/B Test (Exploration locked to first {exploration_steps} users)...")
    for _ in range(config.TOTAL_USERS):
        # A/B Test Loop
        ab_choice = ab_model.select_arm()
        ab_reward = env.pull_arm(ab_choice)
        ab_regret = env.calculate_regret(ab_choice)
        ab_model.update(ab_choice, ab_reward)
        ab_tracker.record(ab_choice, ab_reward, ab_regret)
        
    logger.info("Running Bayesian Thompson Sampling Bandit (Dynamic Routing)...")
    for _ in range(config.TOTAL_USERS):
        # Thompson Sampling Loop
        ts_choice = ts_model.select_arm()
        ts_reward = env.pull_arm(ts_choice)
        ts_regret = env.calculate_regret(ts_choice)
        ts_model.update(ts_choice, ts_reward)
        ts_tracker.record(ts_choice, ts_reward, ts_regret)
        
    # Results output
    print("\n" + "="*50)
    print("        EXPERIMENTATION RESULTS SUMMARY")
    print("="*50)
    
    ab_conversions = ab_tracker.get_total_conversions()
    ts_conversions = ts_tracker.get_total_conversions()
    ab_total_regret = ab_tracker.get_cumulative_regret()[-1]
    ts_total_regret = ts_tracker.get_cumulative_regret()[-1]
    
    print(f"Traditional A/B Test:")
    print(f"  - Total Conversions : {ab_conversions}")
    print(f"  - Total Regret      : {ab_total_regret:.2f} (Theoretical lost conversions)")
    
    print(f"\nThompson Sampling Bandit:")
    print(f"  - Total Conversions : {ts_conversions}")
    print(f"  - Total Regret      : {ts_total_regret:.2f} (Theoretical lost conversions)")
    
    conversion_lift = ts_conversions - ab_conversions
    print(f"\nBusiness Impact:")
    print(f"  - The Bandit drove {conversion_lift} MORE conversions than static A/B testing.")
    print("="*50 + "\n")
    
    logger.info("Generating evaluation visualization...")
    plot_regret_curves(ab_tracker, ts_tracker)
    logger.info("Pipeline execution complete.")

if __name__ == "__main__":
    main()