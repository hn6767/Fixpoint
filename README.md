# fixpoint

**A contraction mapping engine for iterative research loops.**

You're already running iterative loops — LLM agents, research pipelines, optimization searches. **fixpoint** tells you *in real time* whether they're converging, how fast, and when they break, using one number: the empirical contraction ratio.

---

## The Core Idea

Every iterative process computes $x_{n+1} = f(x_n)$. The question is: *does it converge?*

At each iteration, **fixpoint** monitors:

$$\hat{c}_n = \frac{d(x_{n+1},\, x_n)}{d(x_n,\, x_{n-1})}$$

| Observed $\hat{c}_n$ | Meaning |
|---|---|
| $\hat{c}_n < 1$ consistently | Converging — keep running |
| $\hat{c}_n \approx 1$ | Stalling — refinement signal is too weak |
| $\hat{c}_n > 1$ | Diverging — fix your metric, generator, or search space |

This is the only runtime diagnostic you need. If successive distances shrink, you're contracting. If they don't, stop and fix the weakest component.

### Why It Works: Banach's Fixed-Point Theorem

**Theorem** *(Banach, 1922).* Let $(X, d)$ be a complete metric space and $f: X \to X$ satisfy $d(f(a), f(b)) \leq c \cdot d(a, b)$ for some $0 \leq c < 1$. Then $f$ has a unique fixed point $x^*$, any starting point converges to it, and convergence is exponential: $d(x_n, x^*) \leq c^n \cdot d(x_0, x^*)$.

Banach gives a *sufficient* condition for convergence — not every convergent iteration is a strict contraction, but many practical iterative systems are, and monitoring $\hat{c}_n$ catches the ones that aren't.

---

## The Three Objects

Any problem solvable by this framework requires:

| Object | Role |
|---|---|
| **Metric space** $(X, d)$ | Candidate solutions + distance function. The problem definition. |
| **Refinement operator** $f: X \to X$ | Takes a candidate, produces a better one. The solver. |
| **Fixed point** $x^* = f(x^*)$ | The candidate that can't be improved. The answer. |

In practice, $f$ decomposes into a pipeline: **generate** → **evaluate** → **refine**.

| Step | Role |
|---|---|
| **generate** $g(x, e)$ | Propose a new candidate (the LLM / search algorithm). |
| **evaluate** $e(x)$ | Score it — this is the verifier. Richer signal → tighter contraction. |
| **refine** $r(x, x', e)$ | Keep, discard, or mutate. Default: accept the new candidate (pure iteration). Override for ratcheting or annealing. |

Informally, $c \approx c_{\text{generate}} \cdot c_{\text{evaluate}} \cdot c_{\text{refine}}$ — a sloppy generator with a perfect evaluator can still contract. This is a useful intuition, not an exact decomposition (the product form assumes independent contractions on the same metric).

### Convergence Criterion

The loop terminates when $d(x_{n+1}, x_n) < \varepsilon$. This check is meaningful *because* $\hat{c}_n < 1$ is being monitored simultaneously — shrinking successive differences alone don't guarantee convergence, but shrinking differences *plus* contraction do.

---

## Usage

Subclass `Problem` and implement four methods:

```python
from banach_loop import Problem, BanachLoop

class MyProblem(Problem):

    def metric(self, a, b) -> float:
        """d(a, b) — distance between two candidates."""
        ...

    def evaluate(self, candidate):
        """e(x) — score the candidate. This is your verifier."""
        ...

    def generate(self, candidate, evaluation):
        """g(x, e) — propose a better candidate."""
        ...

    def initial_candidate(self):
        """x₀ — starting point."""
        ...

loop = BanachLoop(
    problem=MyProblem(),
    epsilon=1e-6,          # convergence threshold ε
    max_iterations=1000,   # hard ceiling
)

solution = loop.run()
```

The framework handles iteration, contraction monitoring, convergence detection, divergence warnings, and logging.

---

## Problem Classes

The evaluator's strength determines how tight the contraction guarantee is:

| Class | Evaluator | Contraction | Examples |
|---|---|---|---|
| 1 | Perfect verifier | Strong (provable) | Theorem proving, SAT, code synthesis |
| 2 | Scalar objective | Moderate | Chip layout, compiler optimization |
| 3 | Simulator | Moderate (fidelity-dependent) | Protein design, control systems |
| 4 | Statistical validation | Weak | Conjecture generation, biomarker discovery |
| 5 | Learned preference | Weakest (Goodhart risk) | Creative generation, design |

---

## References

- S. Banach, "Sur les opérations dans les ensembles abstraits et leur application aux équations intégrales," *Fundamenta Mathematicae*, vol. 3, pp. 133–181, 1922.
- A. Karpathy, [autoresearch](https://github.com/karpathy/autoresearch), 2026.
