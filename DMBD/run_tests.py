#!/usr/bin/env python3
"""
Dynamic Markov Blanket Detection (DMBD) Framework Test Runner
=============================================================

Discovers and runs every ``tests/test_*.py`` module (detector, partitioning,
cognitive labelling, analyzer, visualization, and gridworld tests) and writes:

* ``test_results.txt``: verbose unittest output;
* ``dmbd_tests.log``: timestamped log of the run;
* ``test_summary.txt``: counts consumed by ``generate_report.py``.

Outputs go to ``--output-dir`` (default ``DMBD/output/test_run``, which is
git-ignored so runs never overwrite the archived results in ``DMBD/output``).
The script can be launched from any working directory.
"""

import argparse
import datetime
import logging
import os
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE / 'output' / 'test_run'

# Make `framework` and `src` importable regardless of the working directory.
sys.path.insert(0, str(HERE))
os.environ.setdefault('MPLBACKEND', 'Agg')


def setup_logging(log_file: Path) -> logging.Logger:
    """Log to ``log_file`` and to the console."""
    logger = logging.getLogger('DMBD-Tests')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    for handler in (logging.FileHandler(log_file, mode='w'), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _iter_tests(suite):
    """Yield individual test cases from a (possibly nested) TestSuite."""
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from _iter_tests(test)
        else:
            yield test


def run_tests(output_dir: Path, logger: logging.Logger, pattern: str = 'test_*.py'):
    """Discover and run the test suite; return the unittest result."""
    start_time = time.time()
    logger.info("Running DMBD framework tests...")
    suite = unittest.defaultTestLoader.discover(str(HERE / 'tests'), pattern=pattern,
                                                top_level_dir=str(HERE / 'tests'))

    collected_modules = {test.__class__.__module__.rsplit('.', 1)[-1]
                         for test in _iter_tests(suite)}
    empty_modules = [path.stem for path in sorted((HERE / 'tests').glob(pattern))
                     if path.stem not in collected_modules]
    for module in empty_modules:
        logger.error("Test module %s contributed zero tests (classes must "
                     "inherit from unittest.TestCase)", module)

    with open(output_dir / 'test_results.txt', 'w') as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)

    elapsed = time.time() - start_time
    logger.info(f"Tests completed in {elapsed:.2f} seconds")
    logger.info(f"Ran {result.testsRun} tests")
    logger.info(f"Results: {bool(result.testsRun) and result.wasSuccessful()}")
    logger.info(f"  - Failures: {len(result.failures)}")
    logger.info(f"  - Errors: {len(result.errors)}")
    logger.info(f"  - Skipped: {len(result.skipped)}")
    for label, items in (('FAILURE', result.failures), ('ERROR', result.errors)):
        for test, trace in items:
            logger.error(f"{label}: {test}\n{trace}")

    if result.testsRun == 0:
        logger.error("No tests matched %r", pattern)

    summary = [
        '=' * 80,
        'DMBD TEST SUITE SUMMARY REPORT',
        '=' * 80,
        f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"Execution time: {elapsed:.2f} seconds",
        '',
        'STANDARD TESTS:',
        '-' * 40,
        f"Total tests: {result.testsRun}",
        f"Errors: {len(result.errors)}",
        f"Failures: {len(result.failures)}",
        f"Skipped: {len(result.skipped)}",
        f"Empty test modules: {', '.join(empty_modules) if empty_modules else 'none'}",
        f"Success: {bool(result.testsRun) and result.wasSuccessful() and not empty_modules}",
    ]
    (output_dir / 'test_summary.txt').write_text('\n'.join(summary) + '\n')
    return result, empty_modules


def main(argv=None) -> int:
    """Run the test suite and return a process exit code."""
    parser = argparse.ArgumentParser(description='Run DMBD framework tests')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f'Directory for test outputs (default: {DEFAULT_OUTPUT_DIR})')
    parser.add_argument('--pattern', default='test_*.py',
                        help='Test-module glob passed to unittest discovery (must match at least one test)')
    args = parser.parse_args(argv)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(output_dir / 'dmbd_tests.log')
    logger.info("DMBD Test Suite started")
    logger.info(f"Output directory: {output_dir}")

    result, empty_modules = run_tests(output_dir, logger, args.pattern)
    logger.info("DMBD Test Suite completed")
    return 0 if (result.testsRun and result.wasSuccessful() and not empty_modules) else 1


if __name__ == "__main__":
    sys.exit(main())
