"""
Tests for the CognitiveIdentification class.
"""

import unittest
import pandas as pd
import numpy as np
import torch
from framework.cognitive_identification import CognitiveIdentification
from framework.markov_blanket import MarkovBlanket, DynamicMarkovBlanket


class TestCognitiveIdentification(unittest.TestCase):
    def setUp(self):
        """Set up test cases."""
        # Create synthetic test data with known structure
        np.random.seed(42)
        n_samples = 200
        n_vars = 6
        
        # Create a causal graph with a cognitive structure:
        # X0, X1: Sensory nodes (input)
        # X2: Internal state integrating the senses
        # X3: Internal context state (no sensory input)
        # X4, X5: Action nodes (output)
        # Structure: X0 -> X2 <- X1, X2 -> X4, X2 -> X5 <- X3
        #
        # Every orientation around X2 is identifiable from observational data:
        # X0 -> X2 <- X1 and X2 -> X5 <- X3 are unshielded colliders, and Meek's
        # rule R1 orients X2 -> X4. Target X2 therefore has parents {X0, X1},
        # children {X4, X5} and spouse {X3}. With weights 0.8 and noise 0.8 the
        # detector recovers exactly these roles in 96% of 300 independent
        # seeds at n = 200 (DMBD/benchmarks/run_manuscript_analysis.py);
        # the remaining errors are alpha-level false positives.
        #
        # An earlier version used two fully crossed layers with near-
        # deterministic noise (0.1-0.2). Its X1 - X2 edge had a smallest
        # population partial correlation of 0.014 over conditioning sets, so
        # no conditional-independence test could recover it at this n.
        data = np.zeros((n_samples, n_vars))

        # Generate sensory nodes and the context state (independent roots)
        data[:, 0] = np.random.randn(n_samples)  # X0
        data[:, 1] = np.random.randn(n_samples)  # X1
        data[:, 3] = 0.8 * np.random.randn(n_samples)  # X3

        # Internal state integrates both senses
        data[:, 2] = 0.8 * data[:, 0] + 0.8 * data[:, 1] + 0.8 * np.random.randn(n_samples)  # X2

        # Action nodes depend on the internal states
        data[:, 4] = 0.8 * data[:, 2] + 0.8 * np.random.randn(n_samples)  # X4
        data[:, 5] = 0.8 * data[:, 2] + 0.8 * data[:, 3] + 0.8 * np.random.randn(n_samples)  # X5

        # Create DataFrame
        self.data = pd.DataFrame(data, columns=[f'X{i}' for i in range(n_vars)])
        
        # Initialize MarkovBlanket
        self.mb = MarkovBlanket(self.data)
        
        # Initialize CognitiveIdentification
        self.ci = CognitiveIdentification(self.data, self.mb)
    
    def test_identify_cognitive_structures(self):
        """Test identify_cognitive_structures method."""
        # Test for target X2 (internal state node)
        target_idx = 2
        structures = self.ci.identify_cognitive_structures(target_idx, threshold=0.1)
        
        # Check structure of result
        self.assertIn('sensory', structures)
        self.assertIn('action', structures)
        self.assertIn('internal_state', structures)
        
        # X0 -> X2 <- X1: both senses are oriented parents (sensory)
        self.assertEqual(structures['sensory'], [0, 1])
        # X2 -> X4 and X2 -> X5: both are oriented children (action)
        self.assertEqual(structures['action'], [4, 5])
        # X3 co-parents X5 with X2: a spouse, labelled internal state
        self.assertEqual(structures['internal_state'], [3])
        self.assertEqual(structures['unresolved'], [])
        self.assertEqual(structures['below_threshold'], [])

    def test_threshold_moves_weak_neighbours(self):
        """A threshold above every link moves oriented neighbours aside."""
        structures = self.ci.identify_cognitive_structures(2, threshold=10.0)
        self.assertEqual(structures['sensory'], [])
        self.assertEqual(structures['action'], [])
        self.assertEqual(structures['below_threshold'], [0, 1, 4, 5])
        self.assertEqual(structures['internal_state'], [3])
    
    def test_compute_information_flow(self):
        """Test _compute_information_flow method."""
        # Flow is keyed by source node and averages over the targets.
        flows = self.ci._compute_information_flow([0, 1], [2, 3])
        self.assertEqual(set(flows), {0, 1})
        for flow in flows.values():
            self.assertGreaterEqual(flow, 0)

        expected = np.mean([self.mb.compute_mutual_information(0, 2),
                            self.mb.compute_mutual_information(0, 3)])
        self.assertAlmostEqual(flows[0], expected, places=12)

        # A single source index is accepted.
        self.assertEqual(set(self.ci._compute_information_flow(0, [2, 3])), {0})
    
    def test_compute_average_influence(self):
        """Test _compute_average_influence method."""
        # Compute influence of X2 on [X4, X5]
        node_idx = 2
        other_nodes = [4, 5]
        
        # This is a protected method, but we're testing it directly for thoroughness
        influence = self.ci._compute_average_influence(node_idx, other_nodes)
        
        # Influence should be positive
        self.assertGreaterEqual(influence, 0)
        
        # Empty other_nodes should return 0
        influence_empty = self.ci._compute_average_influence(node_idx, [])
        self.assertEqual(influence_empty, 0)
    
    def test_compute_cognitive_metrics(self):
        """Test compute_cognitive_metrics method."""
        # Identify cognitive structures first
        target_idx = 2
        structures = self.ci.identify_cognitive_structures(target_idx, threshold=0.1)
        
        # Compute metrics
        metrics = self.ci.compute_cognitive_metrics(structures)
        
        # Check keys
        self.assertIn('cognitive_capacity', metrics)
        self.assertIn('integration', metrics)
        self.assertIn('complexity', metrics)
        
        # Metrics should be non-negative
        for metric in metrics.values():
            self.assertGreaterEqual(metric, 0)
    
    def test_identify_temporal_cognitive_structures(self):
        """Test identify_temporal_cognitive_structures method."""
        # Create a DynamicMarkovBlanket first
        dmb = DynamicMarkovBlanket(self.data, lag=1)
        
        # Identify temporal structures
        target_idx = 2
        temporal_structures = self.ci.identify_temporal_cognitive_structures(
            target_idx, dynamic_blanket=dmb, threshold=0.1
        )
        
        # Check structure of result
        self.assertIsInstance(temporal_structures, dict)
        
        # Should have current time point
        self.assertIn('current', temporal_structures)
        
        # Current time point should have cognitive structures
        current = temporal_structures['current']
        self.assertIn('sensory', current)
        self.assertIn('action', current)
        self.assertIn('internal_state', current)

    def test_temporal_structures_exclude_target_self_lag(self):
        """The target's own lag is not labelled as its sensory input."""
        rng = np.random.default_rng(7)
        n = 250
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = 0.95 * x[t - 1] + rng.normal(scale=0.3)
        y = 0.8 * x + rng.normal(scale=0.3, size=n)
        data = pd.DataFrame({'x': x, 'y': y})

        dmb = DynamicMarkovBlanket(data, lag=1)
        target_idx = 0
        components = dmb.detect_dynamic_blanket(target_idx)['dynamic_components']
        self.assertIn(target_idx, components['lag_1']['parents'])

        temporal_structures = CognitiveIdentification(data).identify_temporal_cognitive_structures(
            target_idx, dynamic_blanket=dmb, threshold=0.0
        )
        for time_key, structures in temporal_structures.items():
            for label, nodes in structures.items():
                self.assertNotIn(target_idx, nodes, msg=f'{time_key}/{label}')
    
    def test_compute_component_interaction(self):
        """Test _compute_component_interaction method."""
        # Compute interaction between sensory [X0, X1] and internal [X2, X3]
        comp1 = [0, 1]
        comp2 = [2, 3]
        
        # This is a protected method, but we're testing it directly for thoroughness
        interaction = self.ci._compute_component_interaction(comp1, comp2)
        
        # Interaction should be positive
        self.assertGreaterEqual(interaction, 0)
        
        # Empty components should return 0
        interaction_empty = self.ci._compute_component_interaction([], comp2)
        self.assertEqual(interaction_empty, 0)
        
        interaction_empty = self.ci._compute_component_interaction(comp1, [])
        self.assertEqual(interaction_empty, 0)
    
    def test_constructor_with_tensor(self):
        """Test construction with a PyTorch tensor."""
        # Create tensor from data
        tensor_data = torch.tensor(self.data.values, dtype=torch.float32)
        
        # Create MarkovBlanket with tensor
        mb_tensor = MarkovBlanket(tensor_data)
        
        # Initialize with tensor
        ci_tensor = CognitiveIdentification(tensor_data, mb_tensor)
        
        # Test basic functionality
        structures = ci_tensor.identify_cognitive_structures(2, threshold=0.1)
        
        # Check structure of result
        self.assertIn('sensory', structures)
        self.assertIn('action', structures)
        self.assertIn('internal_state', structures)


if __name__ == '__main__':
    unittest.main()
