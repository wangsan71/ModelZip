"""Benchmark runner and Markdown/HTML report generator for BetterZip."""

from .report import generate_reports
from .runner import run_benchmark_suite

__all__ = ["run_benchmark_suite", "generate_reports"]
