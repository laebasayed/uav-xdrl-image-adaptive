#!/usr/bin/env python3
"""
SHAP EXPLAINABILITY ANALYSIS
==============================

SHapley Additive exPlanations (SHAP):
Uses Shapley values to explain agent decisions with game theory principles.

Usage:
    python shap_analysis.py --data ./eval_results/fog_0.4
    python shap_analysis.py --data ./eval_results/fog_0.4 --background 100
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

try:
    import shap
except ImportError:
    print("ERROR: shap package not found. Install with:")
    print("  pip install shap")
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


class SHAPAnalyzer:
    """SHAP-based explainability for RL agent."""
    
    def __init__(self, states, actions, background_samples=None):
        """
        Initialize SHAP analyzer.
        
        Args:
            states: (N, 6) array of state observations
            actions: (N, 3) array of corresponding actions
            background_samples: number of background samples for SHAP (default: 100)
        """
        self.states = states
        self.actions = actions
        self.n_samples = len(states)
        self.background_samples = background_samples or min(100, len(states) // 2)
        
        print(f"\n{'='*60}")
        print(f"SHAP EXPLAINABILITY ANALYSIS")
        print(f"{'='*60}")
        print(f"Loaded {self.n_samples} state-action pairs")
        print(f"State shape: {states.shape}")
        print(f"Action shape: {actions.shape}")
        print(f"Background samples: {self.background_samples}")
        
        # Select background dataset for SHAP
        bg_indices = np.random.choice(len(states), size=self.background_samples, replace=False)
        self.background = states[bg_indices]
        print(f"✓ Created background dataset with {self.background_samples} samples")
    
    def create_prediction_function(self, action_dim):
        """
        Create a prediction function for a specific action dimension.
        
        Args:
            action_dim: which action (0=forward, 1=vertical, 2=yaw)
        
        Returns:
            predict_fn: function that takes state batch and returns action values
        """
        def predict_fn(states_batch):
            """Find nearest known states and return their actions."""
            # For each state in batch, find nearest state in self.states
            predictions = np.zeros(len(states_batch))
            
            for i, state in enumerate(states_batch):
                # Compute distances to all known states
                distances = np.linalg.norm(self.states - state, axis=1)
                nearest_idx = np.argmin(distances)
                predictions[i] = self.actions[nearest_idx, action_dim]
            
            return predictions
        
        return predict_fn
    
    def analyze_with_kernel_explainer(self, output_dir):
        """Comprehensive SHAP analysis using KernelExplainer."""
        print(f"\n{'─'*60}")
        print(f"SHAP KERNEL EXPLAINER ANALYSIS")
        print(f"{'─'*60}\n")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        all_shap_values = {}
        
        for action_dim, action_name in enumerate(ACTION_FEATURES):
            print(f"Analyzing {action_name}...")
            
            # Create prediction function
            predict_fn = self.create_prediction_function(action_dim)
            
            # Create SHAP explainer
            explainer = shap.KernelExplainer(
                model=predict_fn,
                data=self.background,
                feature_names=STATE_FEATURES
            )
            
            # Select sample to explain (use median rewards/distances)
            center_idx = len(self.states) // 2
            sample_states = self.states[
                np.random.choice(len(self.states), size=min(50, len(self.states)), replace=False)
            ]
            
            # Calculate SHAP values
            print(f"  Computing SHAP values (this may take a moment)...")
            shap_values = explainer.shap_values(sample_states, nsamples=100)
            
            all_shap_values[action_name] = {
                'explainer': explainer,
                'shap_values': shap_values,
                'sample_states': sample_states
            }
            
            print(f"  ✓ Computed SHAP values for {action_name}")
            print(f"    SHAP shape: {np.array(shap_values).shape}")
        
        return all_shap_values
    
    def plot_force_plots(self, shap_values_dict, output_dir):
        """Generate SHAP force plots."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'─'*60}")
        print(f"Generating SHAP Force Plots")
        print(f"{'─'*60}")
        
        for action_name, data in shap_values_dict.items():
            explainer = data['explainer']
            shap_values = data['shap_values']
            base_value = explainer.expected_value
            
            # Plot base value explanation
            title = f"Force Plot: {action_name}"
            
            # Save data for potential later visualization
            force_path = output_path / f"shap_force_{action_name}.txt"
            with open(force_path, 'w') as f:
                f.write(f"SHAP Force Plot Data: {action_name}\n")
                f.write(f"Base Value (Expected): {base_value:.4f}\n")
                f.write(f"SHAP Values Shape: {np.array(shap_values).shape}\n")
                f.write(f"Mean |SHAP|: {np.abs(shap_values).mean(axis=0)}\n")
            
            print(f"✓ Saved force plot data for {action_name}")
    
    def plot_summary_plots(self, shap_values_dict, output_dir):
        """Generate SHAP summary plots."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'─'*60}")
        print(f"Generating SHAP Summary Plots")
        print(f"{'─'*60}")
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for action_idx, (action_name, data) in enumerate(shap_values_dict.items()):
            ax = axes[action_idx]
            shap_values = np.array(data['shap_values'])
            
            # Mean absolute SHAP values (feature importance)
            mean_shap = np.abs(shap_values).mean(axis=0)
            
            # Sort by importance
            feature_importance = list(zip(STATE_FEATURES, mean_shap))
            feature_importance.sort(key=lambda x: x[1], reverse=True)
            
            features = [f[0] for f in feature_importance]
            importances = [f[1] for f in feature_importance]
            
            # Plot
            colors = plt.cm.RdYlGn(np.array(importances) / max(importances + [1e-5]))
            bars = ax.barh(features, importances, color=colors)
            
            ax.set_xlabel('Mean |SHAP Value|')
            ax.set_title(f'SHAP Feature Importance: {action_name}')
            ax.grid(axis='x', alpha=0.3)
            
            # Add value labels
            for bar, imp in zip(bars, importances):
                width = bar.get_width()
                ax.text(width, bar.get_y() + bar.get_height()/2,
                       f'{width:.4f}', ha='left', va='center', fontsize=9)
        
        plt.tight_layout()
        plot_path = output_path / "shap_summary_importance.png"
        plt.savefig(plot_path, dpi=150)
        print(f"✓ Saved summary importance plot to {plot_path}")
        plt.close()
    
    def plot_dependence_plots(self, shap_values_dict, output_dir):
        """Generate dependence plots for top features."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'─'*60}")
        print(f"Generating SHAP Dependence Plots")
        print(f"{'─'*60}")
        
        for action_idx, (action_name, data) in enumerate(shap_values_dict.items()):
            shap_values = np.array(data['shap_values'])
            sample_states = data['sample_states']
            
            # Find top 2 important features
            mean_shap = np.abs(shap_values).mean(axis=0)
            top_features_idx = np.argsort(mean_shap)[-2:][::-1]
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            for plot_idx, feat_idx in enumerate(top_features_idx):
                ax = axes[plot_idx]
                
                # Scatter plot: feature value vs SHAP value
                ax.scatter(sample_states[:, feat_idx], shap_values[:, feat_idx],
                          alpha=0.6, s=50)
                ax.set_xlabel(f'{STATE_FEATURES[feat_idx]} Value')
                ax.set_ylabel(f'SHAP Value')
                ax.set_title(f'{action_name}: Dependence on {STATE_FEATURES[feat_idx]}')
                ax.grid(alpha=0.3)
                
                # Fit trend line
                z = np.polyfit(sample_states[:, feat_idx], shap_values[:, feat_idx], 1)
                p = np.poly1d(z)
                x_line = np.linspace(sample_states[:, feat_idx].min(),
                                    sample_states[:, feat_idx].max(), 100)
                ax.plot(x_line, p(x_line), "r--", linewidth=2, label='Trend')
                ax.legend()
            
            plt.tight_layout()
            plot_path = output_path / f"shap_dependence_{action_name}.png"
            plt.savefig(plot_path, dpi=150)
            print(f"✓ Saved dependence plot for {action_name}")
            plt.close()
    
    def generate_report(self, shap_values_dict, output_dir):
        """Generate comprehensive SHAP analysis report."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        report = f"""
{'='*70}
SHAP EXPLAINABILITY ANALYSIS REPORT
{'='*70}

Dataset Information:
  Number of samples analyzed: {self.n_samples}
  Background samples: {self.background_samples}
  State dimension: {self.states.shape[1]}
  Action dimension: {self.actions.shape[1]}

STATE FEATURES:
  {', '.join(STATE_FEATURES)}

ACTION FEATURES:
  {', '.join(ACTION_FEATURES)}

{'─'*70}
SHAP FEATURE IMPORTANCE
{'─'*70}

SHAP values represent the contribution of each state feature to the
model's prediction. Positive values increase the output, negative values
decrease it. Larger absolute values indicate stronger features.

"""
        
        # Add importance table
        for action_name, data in shap_values_dict.items():
            shap_values = np.array(data['shap_values'])
            
            report += f"\n{action_name.upper()}:\n"
            report += f"  {'Feature':<25} {'Mean |SHAP|':>15} {'Std':>10}\n"
            report += f"  {'-'*50}\n"
            
            mean_shap = np.abs(shap_values).mean(axis=0)
            std_shap = np.abs(shap_values).std(axis=0)
            
            # Sort by importance
            feature_importance = list(zip(STATE_FEATURES, mean_shap, std_shap))
            feature_importance.sort(key=lambda x: x[1], reverse=True)
            
            for feature, mean_val, std_val in feature_importance:
                report += f"  {feature:<25} {mean_val:>15.6f} {std_val:>10.6f}\n"
        
        report += f"""

{'─'*70}
SHAP VALUE INTERPRETATION GUIDE
{'─'*70}

MEAN ABSOLUTE SHAP VALUE:
  - Measures feature importance
  - Higher = more important for action decisions
  - Average impact of feature on model output

POSITIVE SHAP VALUES:
  - Push the prediction higher (increase action magnitude)
  - In navigation: encourage forward movement, altitude change, turning

NEGATIVE SHAP VALUES:
  - Push the prediction lower (decrease action magnitude)
  - In navigation: discourage movement, maintain current state

FEATURE INTERDEPENDENCIES:
  Different features may be important in different situations:
  - When close to goal: distance_to_goal becomes very important
  - When far from goal: position and velocity may be more important
  - Wall/obstacle avoidance: position becomes critical

{'─'*70}
ACTION-SPECIFIC INSIGHTS
{'─'*70}

"""
        
        for action_name, data in shap_values_dict.items():
            shap_values = np.array(data['shap_values'])
            mean_shap = np.abs(shap_values).mean(axis=0)
            
            report += f"\n{action_name}:\n"
            
            top_feature_idx = np.argmax(mean_shap)
            top_feature = STATE_FEATURES[top_feature_idx]
            top_importance = mean_shap[top_feature_idx]
            
            report += f"  Most important feature: {top_feature} ({top_importance:.4f})\n"
            
            # Interpretation
            if action_name == 'forward_velocity':
                if top_feature == 'distance_to_goal':
                    report += f"  → Agent prioritizes reaching goal\n"
                elif top_feature in ['velocity_xy', 'velocity_z']:
                    report += f"  → Agent tracks dynamic state\n"
                elif top_feature in ['x_position', 'y_position']:
                    report += f"  → Agent may be location-dependent\n"
            
            elif action_name == 'vertical_velocity':
                if top_feature == 'distance_to_goal':
                    report += f"  → Agent uses altitude to navigate\n"
                elif top_feature == 'velocity_z':
                    report += f"  → Agent maintains altitude stability\n"
                elif top_feature in ['x_position', 'y_position']:
                    report += f"  → Agent terrain-aware, altitude depends on location\n"
            
            elif action_name == 'yaw_rate':
                if top_feature == 'distance_to_goal':
                    report += f"  → Agent orients toward goal\n"
                elif top_feature == 'yaw_rate':
                    report += f"  → Agent maintains heading smoothly\n"
        
        report += f"""

{'─'*70}
RECOMMENDATIONS FOR IMPROVEMENT
{'─'*70}

1. FEATURE BALANCE:
   If only 1-2 features have high importance, agent may not be
   utilizing full state information. Consider reward shaping.

2. CONVERGENCE SPEED:
   If distance_to_goal has LOW importance in early episodes,
   agent may take longer to learn goal-seeking behavior.

3. ROBUSTNESS:
   If position features (x, y) have HIGH importance, agent
   may not generalize to new environments. Use domain randomization.

4. SAFETY:
   If crash-related features don't strongly influence actions,
   consider adding termination penalty or obstacle avoidance term.

{'='*70}
Analysis Complete
{'='*70}
"""
        
        report_path = output_path / "shap_analysis_report.txt"
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"\n{report}")
        print(f"✓ Saved report to {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description="SHAP explainability analysis for RL agent"
    )
    
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Directory containing states_eval.npy and actions_eval.npy'
    )
    
    parser.add_argument(
        '--background',
        type=int,
        default=100,
        help='Number of background samples for SHAP (default: 100)'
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
    analyzer = SHAPAnalyzer(states, actions, background_samples=args.background)
    
    # Run SHAP analysis
    shap_values_dict = analyzer.analyze_with_kernel_explainer(args.output)
    
    # Generate visualizations
    analyzer.plot_summary_plots(shap_values_dict, args.output)
    analyzer.plot_dependence_plots(shap_values_dict, args.output)
    analyzer.plot_force_plots(shap_values_dict, args.output)
    
    # Generate report
    analyzer.generate_report(shap_values_dict, args.output)
    
    print(f"\n{'='*60}")
    print(f"✓ SHAP ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"Results saved to: {args.output}")
    print(f"\nGenerated files:")
    print(f"  - shap_summary_importance.png")
    print(f"  - shap_dependence_*.png")
    print(f"  - shap_force_*.txt")
    print(f"  - shap_analysis_report.txt")


if __name__ == '__main__':
    main()
