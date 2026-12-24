"""
Cognitive Identification in Markov Blankets
===========================================

Labels the members of an estimated Markov blanket with a descriptive
"sensory / action / internal state" vocabulary and summarises them with
Gaussian mutual-information scores.

The mapping is a repository convention, not a derivation of the
free-energy-principle partition into sensory, active, internal, and external
states (Friston 2013; Parr et al. 2022). In this module, for a target node:

* ``sensory``: oriented parents of the target (``j -> target``);
* ``action``: oriented children of the target (``target -> j``);
* ``internal_state``: spouses (other parents of the target's children);
* ``unresolved``: neighbours whose edge direction is not identified;
* ``below_threshold``: oriented parents/children whose Gaussian mutual
  information with the target is below ``threshold``.

Pearl's graphical blanket and the FEP's dynamical blanket are distinct
constructs (Bruineberg et al. 2022); results here describe the former.
"""

import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Union, Optional, Any
from .markov_blanket import MarkovBlanket, DynamicMarkovBlanket


class CognitiveIdentification:
    """
    Identifies cognitive structures within Markov blankets using 
    information-theoretic and causal measures.
    """
    
    def __init__(self, data: Union[pd.DataFrame, torch.Tensor], markov_blanket: Optional[MarkovBlanket] = None):
        """
        Initialize the cognitive identification system.
        
        Args:
            data: Input data as pandas DataFrame or PyTorch tensor
            markov_blanket: Optional pre-computed MarkovBlanket instance
        """
        if isinstance(data, pd.DataFrame):
            self.data = data
            self.tensor_data = torch.tensor(np.ascontiguousarray(data.to_numpy(dtype=float)), dtype=torch.float32)
        elif isinstance(data, torch.Tensor):
            self.tensor_data = data
            self.data = pd.DataFrame(data.numpy())
        else:
            raise TypeError("Data must be either a pandas DataFrame or a PyTorch tensor")
        
        # Create or store Markov blanket
        self.markov_blanket = markov_blanket or MarkovBlanket(data)
    
    @staticmethod
    def _structures_from_roles(roles: Dict[str, List[int]],
                               strength: Optional[Dict[int, float]] = None,
                               threshold: float = 0.0) -> Dict[str, List[int]]:
        """Map blanket roles onto the sensory / action / internal-state labels."""
        def strong(node: int) -> bool:
            return strength is None or strength.get(node, np.inf) >= threshold

        parents = roles.get('parents', [])
        children = roles.get('children', [])
        # A lagged variable can be both a parent and a child of the target
        # (feedback across time steps); such two-way couplings are labelled
        # internal state, as are spouses.
        feedback = [n for n in parents if n in children]
        sensory = [n for n in parents if n not in feedback and strong(n)]
        action = [n for n in children if n not in feedback and strong(n)]
        below = sorted({n for n in parents + children
                        if n not in feedback and n not in sensory and n not in action})
        labelled = set(sensory) | set(action) | set(below)
        internal = sorted({n for n in feedback + roles.get('spouses', [])
                           if n not in labelled})
        unresolved = [n for n in roles.get('undirected', [])
                      if n not in labelled and n not in internal]
        return {
            'sensory': sensory,
            'action': action,
            'internal_state': internal,
            'unresolved': unresolved,
            'below_threshold': below,
        }

    def identify_cognitive_structures(self, target_idx: int, threshold: float = 0.0) -> Dict[str, List[int]]:
        """
        Label the members of a target's Markov blanket.

        Args:
            target_idx: Index of the target variable.
            threshold: Minimum Gaussian mutual information (nats) between the
                target and an oriented parent or child for it to be labelled
                ``sensory`` or ``action``; weaker ones go to ``below_threshold``.

        Returns:
            Dictionary with ``sensory``, ``action``, ``internal_state``,
            ``unresolved`` and ``below_threshold`` index lists (see module
            docstring).
        """
        roles = self.markov_blanket.detect_roles(target_idx)
        strength = {node: self.markov_blanket.compute_mutual_information(target_idx, node)
                    for node in roles['parents'] + roles['children']}
        return self._structures_from_roles(roles, strength, threshold)

    def _compute_information_flow(self, source_nodes: Union[int, List[int]], 
                                 target_nodes: Union[int, List[int]]) -> Dict[int, float]:
        """
        Compute information flow from source nodes to target nodes.
        
        Args:
            source_nodes: Source node index or list of indices
            target_nodes: Target node index or list of indices
            
        Returns:
            info_flow: Dictionary mapping source nodes to information flow values
        """
        # Convert single indices to lists
        if isinstance(source_nodes, int):
            source_nodes = [source_nodes]
        if isinstance(target_nodes, int):
            target_nodes = [target_nodes]
        
        info_flow = {}
        for source in source_nodes:
            flow_values = []
            for target in target_nodes:
                # Use mutual information as a measure of information flow
                mi = self.markov_blanket.compute_mutual_information(source, target)
                flow_values.append(mi)
            
            # Average flow across all targets
            info_flow[source] = np.mean(flow_values) if flow_values else 0.0
        
        return info_flow
    
    def _compute_average_influence(self, source_nodes: Union[int, List[int]], 
                                  target_nodes: List[int]) -> float:
        """
        Compute average influence from source nodes to target nodes.
        
        Args:
            source_nodes: Source node index or list of indices
            target_nodes: List of target node indices
            
        Returns:
            avg_influence: Average influence value
        """
        # Convert single index to list
        if isinstance(source_nodes, int):
            source_nodes = [source_nodes]
        
        if not source_nodes or not target_nodes:
            return 0.0
        
        total_influence = 0.0
        count = 0
        
        for source in source_nodes:
            for target in target_nodes:
                if source == target:
                    continue  # a variable's information about itself is unbounded
                # Use mutual information as a measure of influence
                mi = self.markov_blanket.compute_mutual_information(source, target)
                total_influence += mi
                count += 1
        
        return total_influence / count if count > 0 else 0.0
    
    def compute_cognitive_metrics(self, structures: Dict[str, List[int]]) -> Dict[str, float]:
        """
        Compute descriptive summary scores for labelled blanket members.

        The scores combine average pairwise Gaussian mutual information
        between groups with group sizes. They are heuristic summaries chosen
        by this repository, not established measures of cognition,
        integration, or autonomy.

        Args:
            structures: Output of :meth:`identify_cognitive_structures`.

        Returns:
            metrics: Dictionary of non-negative scores.
        """
        sensory_nodes = structures.get('sensory', [])
        action_nodes = structures.get('action', [])
        internal_state_nodes = structures.get('internal_state', [])
        
        # Compute information flow between components
        sensory_to_internal = self._compute_average_influence(sensory_nodes, internal_state_nodes)
        internal_to_action = self._compute_average_influence(internal_state_nodes, action_nodes)
        internal_recurrence = self._compute_average_influence(internal_state_nodes, internal_state_nodes)
        
        # Compute cognitive capacity (information processing capability)
        cognitive_capacity = len(sensory_nodes) * sensory_to_internal + len(action_nodes) * internal_to_action
        
        # Compute integration (internal connectivity)
        integration = internal_recurrence * len(internal_state_nodes)
        
        # Compute complexity (balance between integration and segregation)
        complexity = cognitive_capacity * integration
        
        # Compute autonomy (ratio of internal to external influence)
        external_influence = sensory_to_internal * len(sensory_nodes)
        internal_influence = internal_recurrence * len(internal_state_nodes)
        autonomy = internal_influence / (external_influence + 1e-10)
        
        return {
            'cognitive_capacity': cognitive_capacity,
            'integration': integration,
            'complexity': complexity,
            'autonomy': autonomy,
            'sensory_to_internal': sensory_to_internal,
            'internal_to_action': internal_to_action,
            'internal_recurrence': internal_recurrence
        }
    
    def identify_temporal_cognitive_structures(self, target_idx: int, 
                                             dynamic_blanket: Optional[DynamicMarkovBlanket] = None,
                                             threshold: float = 0.0) -> Dict[str, Dict[str, List[int]]]:
        """
        Identify cognitive structures in a dynamic Markov blanket.
        
        Args:
            target_idx: Index of the target variable
            dynamic_blanket: Optional pre-initialized DynamicMarkovBlanket instance
            threshold: Minimum Gaussian mutual information (nats) for an
                oriented parent or child to be labelled sensory or action. For
                lag ``k`` it is computed between ``target_t`` and ``j_{t-k}``
                (parents) or between ``i_t`` and ``target_{t-k}`` (children).

        Returns:
            temporal_structures: Labels for ``'current'`` and each ``'lag_k'``.
        """
        # Initialize or use provided DynamicMarkovBlanket
        if dynamic_blanket is None:
            dynamic_blanket = DynamicMarkovBlanket(self.data)
        
        # Get dynamic Markov blanket
        dynamic_result = dynamic_blanket.detect_dynamic_blanket(target_idx)
        dynamic_components = dynamic_result['dynamic_components']
        
        # Label each time key with the same convention as the static case;
        # lagged edges are oriented by time, so only 'current' can be unresolved.
        def gaussian_mi(r: float) -> float:
            return float(-0.5 * np.log(max(1.0 - r * r, 1e-12)))

        n_vars = dynamic_blanket.n_vars
        corr = dynamic_blanket.lagged_corr_matrix
        temporal_structures = {}
        for time_key, components in dynamic_components.items():
            # A node's own lag stays in the raw lag components so coefficient
            # estimation can use it, but the target is never a member of its
            # own blanket or cognitive labels.
            roles = {
                key: [node for node in nodes if node != target_idx]
                for key, nodes in components.items()
            }
            if time_key == 'current':
                strength = {node: dynamic_blanket.compute_mutual_information(target_idx, node)
                            for node in roles['parents'] + roles['children']}
            else:
                k = int(time_key.split('_')[1])
                strength = {node: gaussian_mi(corr[target_idx, k * n_vars + node])
                            for node in roles['parents']}
                strength.update({node: gaussian_mi(corr[node, k * n_vars + target_idx])
                                 for node in roles['children']})
            temporal_structures[time_key] = self._structures_from_roles(
                roles, strength, threshold)

        return temporal_structures
    
    def _compute_component_interaction(self, comp1: List[int], comp2: List[int]) -> float:
        """
        Compute interaction between two components.
        
        Args:
            comp1: First component (list of node indices)
            comp2: Second component (list of node indices)
            
        Returns:
            interaction: Interaction value
        """
        # Check if either component is empty
        if not comp1 or not comp2:
            return 0.0
        
        # Compute average influence
        return self._compute_average_influence(comp1, comp2)
