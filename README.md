# fixpoint

**Solve anything with a verifier. A contraction mapping engine for iterative research loops.**

A universal problem-solving framework grounded in Banach's fixed-point theorem. Define a metric, an evaluator, and a generator — the loop handles convergence.

---

## Theoretical Foundation

### The Fixed-Point Equation

Every iterative problem-solving process — gradient descent, scientific experimentation, chain-of-thought reasoning, autonomous research agents — is an instance of a single mathematical structure:

$$x_{n+1} = f(x_n)$$

where $f$ is a **refinement operator** that takes a candidate solution and produces a better one. The question is: *when does this process converge?*

### Banach's Fixed-Point Theorem

**Theorem** *(Banach, 1922).* Let $(X, d)$ be a complete metric space and let $f: X \to X$ be a contraction mapping, i.e., there exists a constant $0 \leq c < 1$ such that for all $a, b \in X$:

$$d\bigl(f(a),\, f(b)\bigr) \;\leq\; c \cdot d(a,\, b)$$

Then:

1. $f$ has a **unique fixed point** $x^* \in X$ satisfying $f(x^*) = x^*$
2. For **any** starting point $x_0 \in X$, the sequence $x_0, x_1, x_2, \ldots$ defined by $x_{n+1} = f(x_n)$ **converges** to $x^*$
3. The rate of convergence is **exponential**:

$$d(x_n,\, x^*) \;\leq\; c^n \cdot d(x_0,\, x^*)$$

This is the entire theoretical foundation. Three objects, one inequality, three guarantees.

### The Three Objects

Any problem that can be solved iteratively requires exactly three things:

| Object | Symbol | Role |
|---|---|---|
| **Metric space** | $(X, d)$ | The set of all candidate solutions $X$ equipped with a distance function $d$ that measures how far apart two candidates are. This is the **problem definition**. |
| **Refinement operator** | $f: X \to X$ | A function that takes a candidate and produces a better one. This is the **solver**. |
| **Fixed point** | $x^* = f(x^*)$ | The solution — the candidate that cannot be improved further. This is the **answer**. |

### Decomposition of the Refinement Operator

In practice, the refinement operator $f$ is not monolithic. It decomposes as a composition of three functions:

$$f = \text{refine} \;\circ\; \text{evaluate} \;\circ\; \text{generate}$$

| Component | Signature | Role |
|---|---|---|
| **generate** | $g: X \times E \to X$ | Given a candidate and evaluation signal, propose a new candidate. This is where the LLM, search algorithm, or heuristic lives. |
| **evaluate** | $e: X \to E$ | Score a candidate. This is the **verifier** — the source of truth. The richer the signal (not just pass/fail, but *why* and *how far*), the tighter the contraction. |
| **refine** | $r: X \times X \times E \to X$ | The keep/discard/mutate decision. Determines which candidate advances to the next iteration. |

### The Contraction Constant $c$

The constant $c \in [0, 1)$ governs everything:

- **$c$ close to $0$**: Superfast convergence. Each step gets dramatically closer. (Example: Newton's method near a root has $c \approx 0$, converging quadratically.)
- **$c$ close to $1$**: Slow convergence. Steps barely improve. The loop works but takes many iterations.
- **$c \geq 1$**: **No convergence guarantee.** The loop may diverge, oscillate, or random-walk.

The effective contraction constant is the product of how well each component performs:

$$c \;\approx\; c_{\text{generate}} \cdot c_{\text{evaluate}} \cdot c_{\text{refine}}$$

A sloppy generator with a perfect evaluator can still contract. A perfect generator with a noisy evaluator may not. **The weakest component sets the bound on $c$.**

### Runtime Contraction Diagnostic

At each iteration, the framework monitors the **empirical contraction ratio**:

$$\hat{c}_n = \frac{d(x_{n+1},\, x_n)}{d(x_n,\, x_{n-1})}$$

| Observed $\hat{c}_n$ | Interpretation |
|---|---|
| $\hat{c}_n < 1$ consistently | Loop is contracting — Banach guarantees convergence |
| $\hat{c}_n \approx 1$ | Loop is stalling — refinement signal is too weak |
| $\hat{c}_n > 1$ | Loop is diverging — metric, generator, or search space is broken |

This is the **only runtime diagnostic you need.** If successive distances are shrinking, keep running. If they plateau or grow, stop and fix the weakest component.

### The Convergence Criterion

The loop terminates when:

$$d(x_{n+1},\, x_n) < \varepsilon$$

for a chosen tolerance $\varepsilon > 0$. At this point, $x_n \approx x^*$ with error bounded by:

$$d(x_n,\, x^*) \;\leq\; \frac{c}{1 - c} \cdot d(x_n,\, x_{n-1})$$

---

## The Universal Loop

```
INPUTS:
    X       — solution space (what are candidates?)
    d       — metric on X (how do you measure distance?)
    f       — refinement operator (generate ∘ evaluate ∘ refine)
    x₀      — initial candidate
    ε       — convergence threshold

LOOP:
    n ← 0
    while d(xₙ₊₁, xₙ) > ε:
        xₙ₊₁ ← f(xₙ)
        ĉₙ   ← d(xₙ₊₁, xₙ) / d(xₙ, xₙ₋₁)      # monitor contraction
        assert ĉₙ < 1                                # verify contraction

OUTPUT:
    x* ≈ xₙ when convergence threshold met
```

---

## Problem Classes

The framework applies to any problem where you can define $(X, d, f)$. The **verifiability** of the evaluator determines the strength of the contraction guarantee:

| Class | Evaluator type | Contraction strength | Examples |
|---|---|---|---|
| **Class 1** | Perfect verifier (binary or exact) | Strong — contraction is provable | Theorem proving, SAT, code synthesis, counterexample search |
| **Class 2** | Computable scalar objective | Moderate — gradient-like signal exists | Chip layout, drug binding, compiler optimization |
| **Class 3** | Simulator | Moderate — depends on simulator fidelity | Protein design, climate modeling, control systems |
| **Class 4** | Statistical validation | Weak — significance thresholds | Conjecture generation, biomarker discovery |
| **Class 5** | Learned preference model | Weakest — Goodhart's law risk | Creative generation, design, writing |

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

The framework handles: iteration, contraction monitoring, convergence detection, divergence warnings, and logging.

---

## Why This Matters

Every iterative system that works — gradient descent, evolution, the scientific method, Karpathy's AutoResearch, chain-of-thought reasoning — is a contraction mapping. They converge because each step brings the candidate closer to the solution by a constant factor.

Every iterative system that fails — random walks, overfitting loops, Goodhart-corrupted optimization — fails because the contraction property is broken. The distance to the solution doesn't shrink, or the metric doesn't measure what matters, or the solution isn't in the search space.

**fixpoint** makes this structure explicit. Define your problem as $(X, d, f)$, and the framework tells you — in real time — whether your loop is converging, how fast, and when it breaks.

---

## References

- S. Banach, "Sur les opérations dans les ensembles abstraits et leur application aux équations intégrales," *Fundamenta Mathematicae*, vol. 3, pp. 133–181, 1922.
- A. Karpathy, [autoresearch](https://github.com/karpathy/autoresearch), 2026.
