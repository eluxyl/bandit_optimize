"""
Configuration settings for the BanditOptimize pipeline.
"""
from dataclasses import dataclass, field
from typing import List

@dataclass(frozen=True)
class ExperimentConfig:
    # Experiment timeline
    TOTAL_USERS: int = 15000
    
    # Traditional A/B Testing Parameters
    # How much of the traffic is strictly reserved for the A/B test before declaring a winner?
    # 30% of 15,000 means 5,000 users are randomly tested, then 10,000 get the winner.
    AB_TEST_EXPLORATION_RATIO: float = 0.30  
    
    # Hidden "Ground Truth" Conversion Rates (The environment)
    ARM_NAMES: List[str] = field(default_factory=lambda: ['Design_A (Control)', 'Design_B', 'Design_C'])
    TRUE_RATES: List[float] = field(default_factory=lambda: [0.040, 0.045, 0.065])
    
    RANDOM_SEED: int = 42