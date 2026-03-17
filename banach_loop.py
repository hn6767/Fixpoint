"""
Banach Fixed-Point Research Loop
================================
A universal framework for iterative problem-solving grounded in
contraction mapping theory.

The core guarantee (Banach's Fixed-Point Theorem):
    If f is a contraction on a complete metric space (X, d),
    then f has a unique fixed point x*, and for any starting
    point x₀, the sequence xₙ₊₁ = f(xₙ) converges to x*
    at rate: d(xₙ, x*) ≤ cⁿ · d(x₀, x*)

Usage:
    Provide three things:
        1. A metric d(a, b) → float measuring distance between candidates
        2. A refinement operator f(x, evaluation) → x' that proposes better candidates
        3. An evaluator e(x) → evaluation that scores candidates

    The framework handles the loop, contraction monitoring, convergence
    detection, and diagnostics.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TypeVar, Generic, Any, Optional, Callable
import time
import json
import os

# Generic type for candidates in the solution space X
X = TypeVar("X")
# Generic type for evaluation signals
E = TypeVar("E")


@dataclass
class IterationRecord:
    """Single iteration's data."""
    iteration: int
    candidate: Any
    evaluation: Any
    distance_to_previous: Optional[float]
    contraction_ratio: Optional[float]  # d(xₙ, xₙ₋₁) / d(xₙ₋₁, xₙ₋₂)
    timestamp: float
    metadata: dict = field(default_factory=dict)

    @property
    def is_contracting(self) -> Optional[bool]:
        """Is this step contracting? None if not enough data."""
        if self.contraction_ratio is None:
            return None
        return self.contraction_ratio < 1.0


@dataclass
class LoopDiagnostics:
    """Runtime health of the contraction mapping."""
    total_iterations: int = 0
    contracting_steps: int = 0
    expanding_steps: int = 0
    stalled_steps: int = 0  # distance unchanged
    estimated_contraction_constant: Optional[float] = None
    converged: bool = False
    convergence_iteration: Optional[int] = None

    @property
    def contraction_rate(self) -> Optional[float]:
        """Fraction of steps that were contracting."""
        if self.total_iterations < 2:
            return None
        measurable = self.contracting_steps + self.expanding_steps + self.stalled_steps
        if measurable == 0:
            return None
        return self.contracting_steps / measurable

    @property
    def health(self) -> str:
        rate = self.contraction_rate
        if rate is None:
            return "INSUFFICIENT_DATA"
        if rate > 0.8:
            return "HEALTHY"
        if rate > 0.5:
            return "DEGRADED"
        return "DIVERGING"


class Problem(ABC, Generic[X, E]):
    """
    Abstract base class defining a problem as the triple (X, d, f).

    To use the framework, subclass this and implement:
        - metric(a, b): distance between two candidates
        - evaluate(x): score a candidate
        - generate(x, evaluation): propose a new candidate
        - initial_candidate(): starting point x₀

    Optionally override:
        - refine(candidate, evaluation, history): custom refinement logic
        - should_terminate(record, diagnostics): custom stopping conditions
    """

    @abstractmethod
    def metric(self, a: X, b: X) -> float:
        """
        d(a, b) → distance between two candidates.
        Must satisfy metric axioms:
            - d(a, b) ≥ 0
            - d(a, b) = 0 iff a = b
            - d(a, b) = d(b, a)
            - d(a, c) ≤ d(a, b) + d(b, c)
        """
        ...

    @abstractmethod
    def evaluate(self, candidate: X) -> E:
        """
        e(x) → evaluation signal.
        This is the verifier. It measures how good the candidate is
        and provides signal for the generator to improve.
        """
        ...

    @abstractmethod
    def generate(self, candidate: X, evaluation: E) -> X:
        """
        g(x, e) → new candidate.
        Given the current candidate and its evaluation,
        propose a better candidate. This is where the LLM
        or search algorithm lives.
        """
        ...

    @abstractmethod
    def initial_candidate(self) -> X:
        """x₀ → the starting point in the solution space."""
        ...

    def refine(self, candidate: X, new_candidate: X, evaluation: E,
               history: list[IterationRecord]) -> X:
        """
        The refinement decision: keep, discard, or mutate.
        Default: always keep the new candidate (pure iteration).
        Override for ratchet behavior (only keep if better),
        simulated annealing, etc.
        """
        return new_candidate

    def should_terminate(self, record: IterationRecord,
                         diagnostics: LoopDiagnostics) -> bool:
        """
        Custom termination conditions beyond convergence threshold.
        Override for problem-specific stopping criteria.
        """
        return False


class BanachLoop(Generic[X, E]):
    """
    The universal research loop.

    Implements: xₙ₊₁ = f(xₙ) with contraction monitoring.

    Parameters:
        problem: The (X, d, f) triple as a Problem instance
        epsilon: Convergence threshold — stop when d(xₙ₊₁, xₙ) < ε
        max_iterations: Hard ceiling on iterations
        contraction_patience: How many expanding steps before warning
        log_path: Optional path to write iteration log as JSONL
    """

    def __init__(
        self,
        problem: Problem[X, E],
        epsilon: float = 1e-6,
        max_iterations: int = 1000,
        contraction_patience: int = 10,
        log_path: Optional[str] = None,
    ):
        self.problem = problem
        self.epsilon = epsilon
        self.max_iterations = max_iterations
        self.contraction_patience = contraction_patience
        self.log_path = log_path

        self.history: list[IterationRecord] = []
        self.diagnostics = LoopDiagnostics()
        self._prev_distance: Optional[float] = None
        self._contraction_constants: list[float] = []

    def _log_iteration(self, record: IterationRecord):
        """Append iteration to JSONL log if path is set."""
        if self.log_path:
            with open(self.log_path, "a") as f:
                entry = {
                    "iteration": record.iteration,
                    "distance": record.distance_to_previous,
                    "contraction_ratio": record.contraction_ratio,
                    "is_contracting": record.is_contracting,
                    "timestamp": record.timestamp,
                    "metadata": record.metadata,
                }
                f.write(json.dumps(entry) + "\n")

    def _update_diagnostics(self, record: IterationRecord):
        """Update running diagnostics from the latest iteration."""
        self.diagnostics.total_iterations = record.iteration

        if record.contraction_ratio is not None:
            if record.contraction_ratio < 1.0 - 1e-10:
                self.diagnostics.contracting_steps += 1
            elif record.contraction_ratio > 1.0 + 1e-10:
                self.diagnostics.expanding_steps += 1
            else:
                self.diagnostics.stalled_steps += 1

            self._contraction_constants.append(record.contraction_ratio)
            # Estimate c as the median of recent contraction ratios
            recent = self._contraction_constants[-20:]
            self.diagnostics.estimated_contraction_constant = sorted(recent)[len(recent) // 2]

    def _print_status(self, record: IterationRecord):
        """Print a single-line status update."""
        c_str = f"{record.contraction_ratio:.4f}" if record.contraction_ratio else "---"
        d_str = f"{record.distance_to_previous:.6f}" if record.distance_to_previous else "---"
        health = self.diagnostics.health
        contracting = record.is_contracting
        symbol = "↓" if contracting is True else ("↑" if contracting is False else "·")

        print(
            f"  [{record.iteration:4d}] "
            f"d={d_str:>12s}  "
            f"c={c_str:>8s}  "
            f"{symbol} {health}"
        )

    def run(self, verbose: bool = True) -> X:
        """
        Execute the loop.

        Returns the best candidate found (approximate fixed point).
        """
        if verbose:
            print("=" * 60)
            print("  BANACH FIXED-POINT RESEARCH LOOP")
            print("=" * 60)
            print(f"  ε = {self.epsilon}")
            print(f"  max iterations = {self.max_iterations}")
            print(f"  contraction patience = {self.contraction_patience}")
            print("=" * 60)
            print()

        # x₀ — initial candidate
        current = self.problem.initial_candidate()
        evaluation = self.problem.evaluate(current)
        consecutive_expanding = 0

        for n in range(1, self.max_iterations + 1):
            # ---- GENERATE ----
            new_candidate = self.problem.generate(current, evaluation)

            # ---- EVALUATE ----
            new_evaluation = self.problem.evaluate(new_candidate)

            # ---- REFINE ----
            refined = self.problem.refine(
                current, new_candidate, new_evaluation, self.history
            )

            # ---- MEASURE CONTRACTION ----
            distance = self.problem.metric(refined, current)

            contraction_ratio = None
            if self._prev_distance is not None and self._prev_distance > 0:
                contraction_ratio = distance / self._prev_distance

            # ---- RECORD ----
            record = IterationRecord(
                iteration=n,
                candidate=refined,
                evaluation=new_evaluation,
                distance_to_previous=distance,
                contraction_ratio=contraction_ratio,
                timestamp=time.time(),
            )

            self.history.append(record)
            self._update_diagnostics(record)
            self._log_iteration(record)

            if verbose:
                self._print_status(record)

            # ---- CONTRACTION HEALTH CHECK ----
            if record.is_contracting is False:
                consecutive_expanding += 1
                if consecutive_expanding >= self.contraction_patience:
                    if verbose:
                        print(
                            f"\n  ⚠ WARNING: {consecutive_expanding} consecutive "
                            f"expanding steps. Contraction may be broken."
                        )
                        print(
                            f"    Estimated c = "
                            f"{self.diagnostics.estimated_contraction_constant:.4f}"
                        )
                        print(f"    Check: metric, generator, or search space.\n")
            else:
                consecutive_expanding = 0

            # ---- CONVERGENCE CHECK ----
            if distance < self.epsilon:
                self.diagnostics.converged = True
                self.diagnostics.convergence_iteration = n
                if verbose:
                    print()
                    print(f"  ✓ CONVERGED at iteration {n}")
                    print(f"    d(xₙ₊₁, xₙ) = {distance:.2e} < ε = {self.epsilon:.2e}")
                    est_c = self.diagnostics.estimated_contraction_constant
                    if est_c:
                        print(f"    Estimated contraction constant c ≈ {est_c:.4f}")
                    print()
                current = refined
                break

            # ---- CUSTOM TERMINATION ----
            if self.problem.should_terminate(record, self.diagnostics):
                if verbose:
                    print(f"\n  ■ Problem-specific termination at iteration {n}\n")
                current = refined
                break

            # ---- ADVANCE ----
            self._prev_distance = distance
            current = refined
            evaluation = new_evaluation
        else:
            if verbose:
                print(f"\n  ✗ Max iterations ({self.max_iterations}) reached.")
                print(f"    Final d = {distance:.2e}")
                print(f"    Loop health: {self.diagnostics.health}")
                print()

        return current

    def summary(self) -> dict:
        """Return a summary of the loop execution."""
        return {
            "converged": self.diagnostics.converged,
            "iterations": self.diagnostics.total_iterations,
            "convergence_iteration": self.diagnostics.convergence_iteration,
            "health": self.diagnostics.health,
            "estimated_c": self.diagnostics.estimated_contraction_constant,
            "contraction_rate": self.diagnostics.contraction_rate,
            "contracting_steps": self.diagnostics.contracting_steps,
            "expanding_steps": self.diagnostics.expanding_steps,
            "stalled_steps": self.diagnostics.stalled_steps,
        }


# ============================================================
# EXAMPLE: Square root via Babylonian method
# The simplest contraction mapping: f(x) = (x + S/x) / 2
# converges to √S for any x₀ > 0.
# ============================================================

class SquareRootProblem(Problem[float, float]):
    """
    Find √S using the Babylonian method.
    This is the canonical example of a contraction mapping.
    f(x) = (x + S/x) / 2 has contraction constant c < 1
    for any x > 0 when S > 0.
    """

    def __init__(self, S: float):
        self.S = S

    def metric(self, a: float, b: float) -> float:
        return abs(a - b)

    def evaluate(self, candidate: float) -> float:
        # How far is candidate² from S?
        return candidate * candidate - self.S

    def generate(self, candidate: float, evaluation: float) -> float:
        # Babylonian method: f(x) = (x + S/x) / 2
        return (candidate + self.S / candidate) / 2.0

    def initial_candidate(self) -> float:
        return self.S  # start with S itself as the guess


# ============================================================
# EXAMPLE: Solving f(x) = cos(x) via fixed-point iteration
# cos is a contraction on [0, 1] with c ≈ 0.7
# Fixed point: x* ≈ 0.7390851332
# ============================================================

import math

class CosineFixedPoint(Problem[float, float]):
    """Find x where x = cos(x)."""

    def metric(self, a: float, b: float) -> float:
        return abs(a - b)

    def evaluate(self, candidate: float) -> float:
        return abs(candidate - math.cos(candidate))

    def generate(self, candidate: float, evaluation: float) -> float:
        return math.cos(candidate)

    def initial_candidate(self) -> float:
        return 0.0


# ============================================================
# EXAMPLE: Ratchet variant — only keep improvements
# This is the Karpathy AutoResearch pattern:
# keep the candidate only if evaluation improves.
# ============================================================

class RatchetProblem(Problem[X, E]):
    """
    Mixin that wraps any problem with ratchet behavior:
    only keep candidates that improve the evaluation.
    This ensures monotonic progress (empirical contraction).
    """

    def _is_better(self, new_eval: E, old_eval: E) -> bool:
        """Override to define 'better'. Default: lower is better."""
        return new_eval < old_eval

    def refine(self, candidate: X, new_candidate: X, evaluation: E,
               history: list[IterationRecord]) -> X:
        if not history:
            return new_candidate

        prev_eval = history[-1].evaluation
        if self._is_better(evaluation, prev_eval):
            return new_candidate
        return candidate  # discard, keep previous


# ============================================================
# DEMO
# ============================================================

if __name__ == "__main__":
    print("\n" + "─" * 60)
    print("  DEMO 1: √2 via Babylonian method")
    print("─" * 60 + "\n")

    sqrt_problem = SquareRootProblem(S=2.0)
    loop1 = BanachLoop(sqrt_problem, epsilon=1e-12, max_iterations=50)
    result1 = loop1.run()
    print(f"  Result: {result1}")
    print(f"  Actual: {math.sqrt(2)}")
    print(f"  Error:  {abs(result1 - math.sqrt(2)):.2e}")
    print(f"  Summary: {json.dumps(loop1.summary(), indent=2)}")

    print("\n" + "─" * 60)
    print("  DEMO 2: Fixed point of cos(x)")
    print("─" * 60 + "\n")

    cos_problem = CosineFixedPoint()
    loop2 = BanachLoop(cos_problem, epsilon=1e-10, max_iterations=100)
    result2 = loop2.run()
    print(f"  Result: {result2}")
    print(f"  cos(x*) = {math.cos(result2)}")
    print(f"  |x* - cos(x*)| = {abs(result2 - math.cos(result2)):.2e}")
    print(f"  Summary: {json.dumps(loop2.summary(), indent=2)}")
