"""
Tests for the gridworld quick-mode configuration across entry points.
"""

import re
import unittest
from pathlib import Path
from types import SimpleNamespace

import run_gridworld_analysis


class TestGridworldQuickMode(unittest.TestCase):
    def test_quick_mode_radius_stays_inside_grid(self):
        """Quick mode shrinks the grid and keeps the circular path in bounds."""
        args = SimpleNamespace(
            grid_size=[30, 30],
            time_points=100,
            radius=10.0,
            sigma=2.0,
            output_dir='output',
            quick_mode=True,
        )
        run_gridworld_analysis.apply_quick_mode(args)

        self.assertEqual(args.grid_size, [15, 15])
        self.assertEqual(args.time_points, 30)
        center_row = args.grid_size[0] // 2
        center_col = args.grid_size[1] // 2
        self.assertGreaterEqual(center_col - args.radius, 0)
        self.assertLessEqual(center_col + args.radius, args.grid_size[1] - 1)
        self.assertGreaterEqual(center_row - args.radius, 0)
        self.assertLessEqual(center_row + args.radius, args.grid_size[0] - 1)

    def test_shell_wrapper_quick_mode_matches_python(self):
        """The shell wrapper applies the same quick-mode geometry."""
        script = (Path(__file__).resolve().parent.parent / 'run_gridworld_dmbd.sh').read_text()
        match = re.search(r'if \[ "\$QUICK_MODE" = true \]; then(.*?)\nfi', script, re.S)
        self.assertIsNotNone(match)
        block = match.group(1)
        self.assertIn('GRID_SIZE="15 15"', block)
        self.assertIn('TIME_POINTS=30', block)
        self.assertIn('RADIUS=5.0', block)


if __name__ == '__main__':
    unittest.main()
