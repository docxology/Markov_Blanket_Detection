"""
Dynamic Markov Blanket Detection (DMBD) Framework
================================================

Constraint-based detection of Markov blankets in static and time-indexed
numerical data (Gaussian partial-correlation tests, PC-stable skeleton,
collider and Meek-rule orientation, Granger-style lagged tests), plus
partitioning, descriptive labelling, and visualization utilities.
"""

__version__ = '2026.12.29'
__all__ = [
    'MarkovBlanket', 'DynamicMarkovBlanket', 'DataPartitioning',
    'CognitiveIdentification', 'MarkovBlanketVisualizer', 'COLLIDER_RULES', 'ROLE_KEYS',
]

from .markov_blanket import MarkovBlanket, DynamicMarkovBlanket, COLLIDER_RULES, ROLE_KEYS
from .data_partitioning import DataPartitioning
from .cognitive_identification import CognitiveIdentification
from .visualization import MarkovBlanketVisualizer
