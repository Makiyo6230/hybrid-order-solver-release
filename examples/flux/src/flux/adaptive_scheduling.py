"""
Adaptive Full Step Scheduling for Sparse Diffusion

This module implements adaptive scheduling strategies that dynamically
determine the optimal placement of Full Steps based on content complexity.

Author: ICME 2026 Project
"""

import torch
from typing import List, Optional, Tuple
from chipmunk.util.config import GLOBAL_CONFIG


class AdaptiveScheduler:
    """
    Adaptive scheduler that determines Full Step placement based on
    content complexity estimated from early diffusion steps.
    """
    
    def __init__(self, 
                 num_steps: int = 50,
                 min_full_steps: int = 5,
                 max_full_steps: int = 12,
                 complexity_threshold_low: float = 0.3,
                 complexity_threshold_high: float = 0.7):
        """
        Initialize adaptive scheduler.
        
        Args:
            num_steps: Total number of diffusion steps
            min_full_steps: Minimum number of Full Steps
            max_full_steps: Maximum number of Full Steps
            complexity_threshold_low: Below this, use minimal Full Steps
            complexity_threshold_high: Above this, use maximum Full Steps
        """
        self.num_steps = num_steps
        self.min_full_steps = min_full_steps
        self.max_full_steps = max_full_steps
        self.complexity_threshold_low = complexity_threshold_low
        self.complexity_threshold_high = complexity_threshold_high
        
        # Complexity tracking
        self.estimated_complexity = None
        self.block_scores_history = []
        
    def estimate_complexity_from_attention(self, block_scores: torch.Tensor) -> float:
        """
        Estimate content complexity from attention block scores.
        
        High complexity = attention is distributed across many tokens (high entropy)
        Low complexity = attention is concentrated on few tokens (low entropy)
        
        Args:
            block_scores: Attention block scores from dense_colsum_attn
            
        Returns:
            Complexity score between 0 and 1
        """
        # Normalize block scores
        bs_normalized = block_scores / (block_scores.sum(dim=-1, keepdim=True) + 1e-8)
        
        # Compute entropy as complexity measure
        entropy = -(bs_normalized * (bs_normalized + 1e-8).log()).sum(dim=-1)
        max_entropy = torch.log(torch.tensor(block_scores.shape[-1], dtype=torch.float32))
        
        # Normalize to [0, 1]
        normalized_entropy = (entropy / max_entropy).mean().item()
        
        return normalized_entropy
    
    def generate_schedule(self, complexity: float) -> List[int]:
        """
        Generate Full Step schedule based on complexity.
        
        Args:
            complexity: Estimated complexity score (0-1)
            
        Returns:
            List of step indices that should be Full Steps
        """
        # Determine number of Full Steps based on complexity
        if complexity < self.complexity_threshold_low:
            # Simple content: use minimal Front-Loaded
            num_full = self.min_full_steps
            strategy = "minimal_frontloaded"
        elif complexity > self.complexity_threshold_high:
            # Complex content: use maximum Front-Loaded
            num_full = self.max_full_steps
            strategy = "maximum_frontloaded"
        else:
            # Medium complexity: interpolate
            ratio = (complexity - self.complexity_threshold_low) / \
                    (self.complexity_threshold_high - self.complexity_threshold_low)
            num_full = int(self.min_full_steps + ratio * (self.max_full_steps - self.min_full_steps))
            strategy = "adaptive_frontloaded"
        
        # Generate Front-Loaded schedule
        # Strategy: Exponential spacing with more steps early
        schedule = self._generate_frontloaded_schedule(num_full)
        
        print(f"🎯 [AdaptiveScheduler] Complexity: {complexity:.3f}, Strategy: {strategy}, Full Steps: {schedule}")
        
        return schedule
    
    def _generate_frontloaded_schedule(self, num_full: int) -> List[int]:
        """
        Generate Front-Loaded schedule with given number of Full Steps.
        
        Distribution: 60% in first 20%, 25% in middle 40%, 15% in last 40%
        """
        schedule = [0]  # Always start with Full Step
        
        if num_full <= 1:
            return schedule
        
        remaining = num_full - 1
        
        # Distribute across phases
        early_count = max(1, int(remaining * 0.6))  # 60% in early phase (steps 1-10)
        mid_count = max(1, int(remaining * 0.25))   # 25% in mid phase (steps 11-30)
        late_count = remaining - early_count - mid_count  # Rest in late phase (steps 31-49)
        
        # Early phase: steps 1-10 (exponential spacing)
        early_steps = [1, 2, 3, 5, 7, 10][:early_count]
        schedule.extend(early_steps)
        
        # Mid phase: steps 11-30 (linear spacing)
        if mid_count > 0:
            mid_spacing = 20 // (mid_count + 1)
            mid_steps = [10 + (i + 1) * mid_spacing for i in range(mid_count)]
            schedule.extend(mid_steps)
        
        # Late phase: steps 31-49 (linear spacing)
        if late_count > 0:
            late_spacing = 19 // (late_count + 1)
            late_steps = [30 + (i + 1) * late_spacing for i in range(late_count)]
            schedule.extend(late_steps)
        
        # Ensure we don't exceed num_steps
        schedule = [s for s in schedule if s < self.num_steps]
        
        return sorted(list(set(schedule)))
    
    def update_global_config(self, schedule: List[int]):
        """
        Update global config with the new schedule.
        """
        GLOBAL_CONFIG['attn']['full_step_schedule'] = schedule
        GLOBAL_CONFIG['mlp']['full_step_schedule'] = schedule


# Pre-defined schedules for different complexity levels
SCHEDULES = {
    'simple': [0, 2, 10, 25, 40],  # 5 Full Steps, spread out
    'medium': [0, 1, 2, 5, 10, 20, 35],  # 7 Full Steps, Front-Loaded
    'complex': [0, 1, 2, 3, 5, 7, 10, 15, 25, 35, 45],  # 11 Full Steps, heavily Front-Loaded
    'uniform': lambda n: list(range(0, 50, 50 // n)),  # Uniform distribution
}


def get_schedule_for_prompt(prompt: str) -> List[int]:
    """
    Simple heuristic to select schedule based on prompt characteristics.
    
    Args:
        prompt: Text prompt for image generation
        
    Returns:
        Full Step schedule
    """
    # Count complexity indicators
    complexity_keywords = ['detailed', 'complex', 'intricate', 'realistic', 
                          'photorealistic', 'hyperrealistic', 'city', 'crowd',
                          'many', 'multiple', 'scene', 'landscape']
    simple_keywords = ['simple', 'minimal', 'basic', 'single', 'one', 'solo',
                      'portrait', 'face', 'close-up']
    
    prompt_lower = prompt.lower()
    
    complexity_score = sum(1 for kw in complexity_keywords if kw in prompt_lower)
    simplicity_score = sum(1 for kw in simple_keywords if kw in prompt_lower)
    
    # Also consider prompt length
    word_count = len(prompt.split())
    length_factor = min(word_count / 20, 1.0)  # Normalize to [0, 1]
    
    # Combined score
    net_complexity = complexity_score - simplicity_score + length_factor * 2
    
    if net_complexity <= 0:
        schedule = SCHEDULES['simple']
        strategy = 'simple'
    elif net_complexity <= 2:
        schedule = SCHEDULES['medium']
        strategy = 'medium'
    else:
        schedule = SCHEDULES['complex']
        strategy = 'complex'
    
    print(f"🎯 [PromptScheduler] Prompt: '{prompt[:40]}...', Complexity: {net_complexity:.1f}, Strategy: {strategy}")
    print(f"   Full Steps: {schedule}")
    
    return schedule


# Singleton scheduler instance
adaptive_scheduler = AdaptiveScheduler()
