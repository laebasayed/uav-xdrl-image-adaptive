#!/usr/bin/env python3
"""
LIME EXPLAINABILITY ANALYSIS
==============================

Local Interpretable Model-Agnostic Explanations (LIME):
Analyzes which state features are most important for agent actions.

Usage:
    python lime_analysis.py --data ./eval_results/fog_0.4
    python lime_analysis.py --data ./eval_results/fog_0.4 --samples 500
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

try:
    import lime
    import lime.lime_tabular
except ImportError:
    print("ERROR: lime package not found. Install with:")
    print("  pip install lime")
    sys.exit(1)


# State and action feature names
STATE_FEATURES = [
    'x_position',
    'y_position', 
    'distance_to_goal',
    'velocity_xy',
    'velocity_z',
    'yaw_rate'
]

ACTION_FEATURES = [
    'forward_velocity',
    'vertical_velocity',
    'yaw_rate'
]


class LIMEAnalyzer:
    """LIME-based explainability for RL agent."""
    
    def __init__(self, states, actions):
        """
        Initialize LIME analyzer.
        
        Args:
            states: (N, 6) array of state observations
            actions: (N, 3) array of corresponding actions
        """
        self.states = states
        self.actions = actions
        self.n_samples = len(states)
        
        print(f"\n{'='*60}")
        print(f"LIME EXPLAINABILITY ANALYSIS")
        print(f"{'='*60}")
        print(f"Loaded {self.n_samples} state-action pairs")
        print(f"State shape: {states.shape}")
        print(f"Action shape: {actions.shape}")
        
        # Create explainer for each action dimension
        self.explainers = []
        for action_dim in range(actions.shape[1]):
            explainer = lime.lime_tabular.LimeTabularExplainer(
                training_data=states,
                feature_names=STATE_FEATURES,
                mode='regression',
                verbose=False
            )
            self.explainers.append(explainer)
            print(f"✓ Created LIME explainer for action {action_dim}: {ACTION_FEATURES[action_dim]}")
    
    def explain_instance(self, state, action_idx, num_features=6):
        """
        Explain a single state's influence on an action.
        
        Args:
            state: (6,) state vector
            action_idx: which action dimension (0=forward, 1=vertical, 2=yaw)
            num_features: number of top features to show
        
        Returns:
            exp: LIME explanation object
            feature_contributions: dict of {feature_name: importance_value}
        """
        # Prediction function for this action dimension
        def predict_action(states_batch):
            """Dummy predictor - return corresponding action values."""
            indices = np.sum(np.abs(self.states[:, None, :] - states_batch[None, :, :]), axis=2).argmin(axis=0)
            return self.actions[indices, action_idx]
        
        # Get LIME explanation
        exp = self.explainers[action_idx].explain_instance(
            state,
            predict_action,
            num_features=num_features
        )
        
        # Extract feature contributions
        feature_contrib = {}
        for feature, weight in exp.as_list():
            feature_contrib[feature] = weight
        
        return exp, feature_contrib
    
    def analyze_action_patterns(self, num_samples=10):
        """
        Statistical analysis: which states matter for which actions?
        
        Samples random state-action pairs and analyzes feature importance.
        """
        print(f"\n{'─'*60}")
        print(f"ANALYZING ACTION PATTERNS (sampling {num_samples} instances)")
        print(f"{'─'*60}")
        
        action_feature_importance = {action: {state: [] for state in STATE_FEATURES} 
                                    for action in ACTION_FEATURES}
        
        # Sample instances
        sample_indices = np.random.choice(self.n_samples, size=min(num_samples, self.n_samples), 
                                         replace=False)
        
        for idx, sample_idx in enumerate(sample_indices):
            state = self.states[sample_idx]
            
            for action_dim in range(len(ACTION_FEATURES)):
                try:
                    exp, contrib = self.explain_instance(state, action_dim)
                    
                    for feature_name, importance in contrib.items():
                        # Parse feature name to get state feature
                        for state_feat in STATE_FEATURES:
                            if state_feat in feature_name:
                                action_feature_importance[ACTION_FEATURES[action_dim]][state_feat].append(
                                    abs(importance)
                                )
                                break
                except Exception as e:
                    print(f"Warning: Error explaining action {action_dim}: {e}")
        
        # Compute average importance per action
        print(f"\nAverage State Feature Importance per Action:")
        print(f"{'─'*60}")
        
        importance_summary = {}
        
        for action_name in ACTION_FEATURES:
            print(f"\n{action_name}:")
            importance_summary[action_name] = {}
            
            for state_feat in STATE_FEATURES:
                importances = action_feature_importance[action_name][state_feat]
                if importances:
                    avg_importance = np.mean(importances)
                    std_importance = np.std(importances)
                    importance_summary[action_name][state_feat] = avg_importance
                    print(f"  {state_feat:20s}: {avg_importance:.4f} (±{std_importance:.4f})")
                else:
                    importance_summary[action_name][state_feat] = 0.0
                    print(f"  {state_feat:20s}: [No data]")
        
        return importance_summary
    
    def plot_feature_importance(self, importance_summary, output_dir):
        """Visualize feature importance for each action."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        
        for action_idx, action_name in enumerate(ACTION_FEATURES):
            ax = axes[action_idx]
            
            features = list(importance_summary[action_name].keys())
            importances = list(importance_summary[action_name].values())
            
            # Sort by importance
            sorted_pairs = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)
            features_sorted = [p[0] for p in sorted_pairs]
            importances_sorted = [p[1] for p in sorted_pairs]
            
            # Plot
            colors = plt.cm.RdYlGn(np.array(importances_sorted) / max(importances_sorted + [1e-5]))
            bars = ax.barh(features_sorted, importances_sorted, color=colors)
            
            ax.set_xlabel('Average Importance')
            ax.set_title(f'State Features for {action_name}')
            ax.grid(axis='x', alpha=0.3)
            
            # Add value labels
            for bar, imp in zip(bars, importances_sorted):
                width = bar.get_width()
                ax.text(width, bar.get_y() + bar.get_height()/2,
                       f'{width:.4f}', ha='left', va='center', fontsize=9)
        
        plt.tight_layout()
        plot_path = output_path / "lime_feature_importance.png"
        plt.savefig(plot_path, dpi=150)
        print(f"✓ Saved feature importance plot to {plot_path}")
        plt.close()
    
    def analyze_state_ranges(self):
        """Analyze state value ranges and distributions."""
        print(f"\n{'─'*60}")
        print(f"STATE DISTRIBUTION ANALYSIS")
        print(f"{'─'*60}\n")
        
        for i, feature_name in enumerate(STATE_FEATURES):
            values = self.states[:, i]
            print(f"{feature_name}:")
            print(f"  Min: {np.min(values):10.4f}")
            print(f"  Max: {np.max(values):10.4f}")
            print(f"  Mean: {np.mean(values):10.4f}")
            print(f"  Std: {np.std(values):10.4f}")
            print()
    
    def plot_state_distributions(self, output_dir):
        """Plot distributions of state features."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, feature_name in enumerate(STATE_FEATURES):
            ax = axes[i]
            values = self.states[:, i]
            
            ax.hist(values, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
            ax.axvline(np.mean(values), color='r', linestyle='--', label=f'Mean: {np.mean(values):.3f}')
            ax.set_xlabel(feature_name)
            ax.set_ylabel('Frequency')
            ax.set_title(f'{feature_name} Distribution')
            ax.legend()
            ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plot_path = output_path / "lime_state_distributions.png"
        plt.savefig(plot_path, dpi=150)
        print(f"✓ Saved state distribution plot to {plot_path}")
        plt.close()
    
    def plot_action_distributions(self, output_dir):
        """Plot distributions of actions."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        for i, action_name in enumerate(ACTION_FEATURES):
            ax = axes[i]
            values = self.actions[:, i]
            
            ax.hist(values, bins=30, edgecolor='black', alpha=0.7, color='coral')
            ax.axvline(np.mean(values), color='r', linestyle='--', label=f'Mean: {np.mean(values):.3f}')
            ax.set_xlabel(action_name)
            ax.set_ylabel('Frequency')
            ax.set_title(f'{action_name} Distribution')
            ax.legend()
            ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plot_path = output_path / "lime_action_distributions.png"
        plt.savefig(plot_path, dpi=150)
        print(f"✓ Saved action distribution plot to {plot_path}")
        plt.close()
    
    def generate_report(self, importance_summary, output_dir):
        """Generate LIME analysis report."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        report = f"""
{'='*70}
LIME EXPLAINABILITY ANALYSIS REPORT
{'='*70}

Dataset Information:
  Number of samples: {self.n_samples}
  State dimension: {self.states.shape[1]}
  Action dimension: {self.actions.shape[1]}

STATE FEATURES:
  {', '.join(STATE_FEATURES)}

ACTION FEATURES:
  {', '.join(ACTION_FEATURES)}

{'─'*70}
FEATURE IMPORTANCE ANALYSIS
{'─'*70}

For each action, the importance scores indicate how much each state
feature influences the agent's decision for that action. Higher scores
mean the state feature has a stronger influence.

"""
        
        # Add importance table
        for action_name in ACTION_FEATURES:
            report += f"\n{action_name.upper()}:\n"
            report += f"{'  Feature':<25} {'Importance':>15}\n"
            report += f"  {'-'*40}\n"
            
            features = list(importance_summary[action_name].keys())
            importances = list(importance_summary[action_name].values())
            sorted_pairs = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)
            
            for feature, importance in sorted_pairs:
                report += f"  {feature:<25} {importance:>15.6f}\n"
        
        # Add state distribution info
        report += f"""

{'─'*70}
STATE DISTRIBUTION SUMMARY
{'─'*70}

"""
        
        for i, feature_name in enumerate(STATE_FEATURES):
            values = self.states[:, i]
            report += f"\n{feature_name}:\n"
            report += f"  Min:  {np.min(values):12.4f}\n"
            report += f"  Max:  {np.max(values):12.4f}\n"
            report += f"  Mean: {np.mean(values):12.4f}\n"
            report += f"  Std:  {np.std(values):12.4f}\n"
        
        report += f"""

{'─'*70}
INTERPRETATION GUIDE
{'─'*70}

LIME provides local explanations: for each state, it tells us which
state features have the strongest influence on the agent's action choice.

High Importance Scores:
  - Indicate that the state feature significantly affects the action
  - The agent considers this feature when making decisions
  - Changes to this feature would cause the agent to change actions

Low Importance Scores:
  - Indicate that the state feature has minimal impact on the action
  - The agent largely ignores this feature
  - Changes to this feature would not affect the action much

RECOMMENDED ACTIONS FOR IMPROVEMENT:
  
1. If distance_to_goal has LOW importance:
   - Agent may not be properly focused on reaching the goal
   - Consider adjusting reward function
   
2. If velocity features have LOW importance:
   - Agent may not be considering current dynamics
   - Velocity information should be important for planning
   
3. If position features have HIGH importance:
   - Agent may be static/location-dependent
   - Should generalize better to new environments

{'='*70}
Analysis Complete
{'='*70}
"""
        
        report_path = output_path / "lime_analysis_report.txt"
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"\n{report}")
        print(f"✓ Saved report to {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description="LIME explainability analysis for RL agent"
    )
    
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Directory containing states_eval.npy and actions_eval.npy'
    )
    
    parser.add_argument(
        '--samples',
        type=int,
        default=10,
        help='Number of samples to analyze (default: 10)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output directory (default: same as --data)'
    )
    
    args = parser.parse_args()
    
    # Set output directory
    if args.output is None:
        args.output = args.data
    
    # Load data
    data_path = Path(args.data)
    states_file = data_path / "states_eval.npy"
    actions_file = data_path / "actions_eval.npy"
    
    if not states_file.exists() or not actions_file.exists():
        print(f"ERROR: Could not find data files:")
        print(f"  {states_file}")
        print(f"  {actions_file}")
        sys.exit(1)
    
    print(f"Loading data from: {data_path}")
    states = np.load(states_file)
    actions = np.load(actions_file)
    
    # Handle case where data might be wrapped in list
    if isinstance(states, np.ndarray) and states.dtype == object:
        states = np.array([s if isinstance(s, np.ndarray) else s[0] for s in states])
    if isinstance(actions, np.ndarray) and actions.dtype == object:
        actions = np.array([a if isinstance(a, np.ndarray) else a[0] for a in actions])
    
    # Ensure correct shape
    if states.ndim > 2:
        states = states.reshape(states.shape[0], -1)
    if actions.ndim > 2:
        actions = actions.reshape(actions.shape[0], -1)
    
    # Create analyzer
    analyzer = LIMEAnalyzer(states, actions)
    
    # Run analyses
    analyzer.analyze_state_ranges()
    importance_summary = analyzer.analyze_action_patterns(num_samples=args.samples)
    
    # Generate visualizations
    analyzer.plot_state_distributions(args.output)
    analyzer.plot_action_distributions(args.output)
    analyzer.plot_feature_importance(importance_summary, args.output)
    
    # Generate report
    analyzer.generate_report(importance_summary, args.output)
    
    print(f"\n{'='*60}")
    print(f"✓ LIME ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"Results saved to: {args.output}")
    print(f"\nGenerated files:")
    print(f"  - lime_feature_importance.png")
    print(f"  - lime_state_distributions.png")
    print(f"  - lime_action_distributions.png")
    print(f"  - lime_analysis_report.txt")


if __name__ == '__main__':
    main()
