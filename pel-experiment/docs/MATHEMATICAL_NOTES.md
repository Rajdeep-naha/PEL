# Mathematical Notes: The Bias–Variance Crossover

These notes unpack the mathematical argument used in **Crossover Diagnostics for Frozen and Fine-Tuned Transfer Recognition**. The derivation below follows the assumptions and notation of the paper. It is not a claim that the local approximation holds globally for every neural network.

## 1. Setup

Let \(f_{\phi_0}:\mathcal{X}\rightarrow\mathcal{Z}\) be a pretrained encoder and let \(g_\theta\) be a downstream classifier. An encoder update is written as

\[
\phi=\phi_0+\delta,
\]

where \(\delta=0\) denotes the frozen encoder. For a fixed downstream task, profile out the classifier:

\[
F(\delta)=\min_\theta R(\phi_0+\delta,\theta).
\]

Let \(\delta^\star\) be a local minimizer of the profiled population risk. Fine-tuning estimates an update \(\hat\delta_n\) from \(n\) labelled examples.

The local assumptions in the paper are:

1. \(F\) is twice differentiable in a neighbourhood of \(\delta^\star\).
2. The Hessian \(H=\nabla^2F(\delta^\star)\) is positive definite.
3. The estimator satisfies
   \[
   \mathbb{E}(\hat\delta_n-\delta^\star)=o(n^{-1/2}),
   \qquad
   \operatorname{Cov}(\hat\delta_n-\delta^\star)
   =\frac{\Sigma}{n}+o(n^{-1}).
   \]
4. The second-order Taylor remainder is sufficiently controlled in expectation to be \(o(n^{-1})\).

These conditions describe a local asymptotic comparison. They do not assert that a neural-network training trajectory is globally quadratic.

## 2. Deriving the profiled-risk expansion

Write \(e_n=\hat\delta_n-\delta^\star\). A second-order Taylor expansion around \(\delta^\star\) gives

\[
F(\hat\delta_n)
=
F(\delta^\star)
+
\nabla F(\delta^\star)^\top e_n
+
\frac12 e_n^\top H e_n
+
r_n.
\]

Because \(\delta^\star\) is a local optimum of the profiled risk,

\[
\nabla F(\delta^\star)=0.
\]

Taking expectations and using \(\mathbb{E}[r_n]=o(n^{-1})\),

\[
\mathbb{E}[F(\hat\delta_n)]
=
F(\delta^\star)
+
\frac12\mathbb{E}[e_n^\top H e_n]
+
o(n^{-1}).
\]

For a random vector \(e\) and fixed matrix \(H\),

\[
\mathbb{E}[e^\top H e]
=
\operatorname{tr}\!\left(H\operatorname{Cov}(e)\right)
+
\mathbb{E}[e]^\top H\mathbb{E}[e].
\]

The stated mean and covariance assumptions make the mean contribution negligible at order \(n^{-1}\), so

\[
\mathbb{E}[F(\hat\delta_n)]
=
F(\delta^\star)
+
\frac{1}{2n}\operatorname{tr}(H\Sigma)
+
o(n^{-1}).
\]

Subtracting the frozen risk \(F(0)\) yields

\[
\boxed{
\mathbb{E}\!\left[F(\hat\delta_n)-F(0)\right]
=
\frac{1}{2n}\operatorname{tr}(H\Sigma)
-
\left\{F(0)-F(\delta^\star)\right\}
+
o(n^{-1})
}
\]

This is the paper's local crossover expansion.

### Interpreting the two terms

Define

\[
V=\frac12\operatorname{tr}(H\Sigma),
\qquad
B=F(0)-F(\delta^\star).
\]

Then the leading risk difference is

\[
\frac{V}{n}-B.
\]

- \(V/n\) is the finite-sample cost of estimating encoder changes. It decreases with the number of labelled examples.
- \(B\) is the population cost of keeping the pretrained encoder fixed. It represents the available reduction in representation bias.

At leading order, fine-tuning has lower expected risk when

\[
B>\frac{V}{n}.
\]

When \(B>0\), the leading-order crossover occurs around

\[
n_{\mathrm{cross}}\approx\frac{V}{B}.
\]

This is a local approximation, not a benchmark-fitted or universal sample-size threshold.

## 3. Controlled Gaussian illustration

The paper uses a two-dimensional Gaussian regression model:

\[
X\sim\mathcal{N}(0,I_2),
\qquad
y=u_\star^\top X+\epsilon,
\qquad
\epsilon\sim\mathcal{N}(0,\sigma^2),
\]

with \(u_\star=(1,0)^\top\). A one-dimensional encoder is parameterised by

\[
u(\alpha)=(\cos\alpha,\sin\alpha)^\top,
\qquad
z_\alpha=u(\alpha)^\top X.
\]

The pretrained encoder has angular mismatch \(\Delta\), so its frozen direction is \(u(\Delta)\).

For a scalar linear head with coefficient \(a\), the population squared-error risk is

\[
R(a,\alpha)
=
\mathbb{E}\left[(y-a z_\alpha)^2\right].
\]

Since \(\operatorname{Var}(z_\alpha)=1\) and
\(\operatorname{Cov}(y,z_\alpha)=\cos\alpha\), the optimal head coefficient is

\[
a^\star(\alpha)=\cos\alpha.
\]

Substituting this coefficient gives the profiled risk

\[
F(\alpha)=\sigma^2+\sin^2\alpha.
\]

Therefore the bias cost of freezing at \(\Delta\) is

\[
B=F(\Delta)-F(0)=\sin^2\Delta.
\]

The simulation estimates the task-optimal encoder direction using the sample cross-covariance \(X^\top y/n\). Across 5,000 Monte Carlo repetitions per setting, it compares the population risk of that estimated direction with the frozen risk. The experiment uses \(\sigma=1\), six mismatch angles, and eight sample sizes. Larger \(\Delta\) raises the cost of freezing and moves the crossover toward smaller \(n\).

The code is in the script scripts/figure1_theoretical_crossover.py. Its generated CSV and plots are written to toy_crossover_outputs/.

## 4. Empirical quantities

For dataset \(D\), label fraction \(f\), and seed \(s\), the paired test-accuracy difference is

\[
\Delta_{D,f,s}
=
\operatorname{Acc}^{\mathrm{FT}}_{D,f,s}
-
\operatorname{Acc}^{\mathrm{Frozen}}_{D,f,s}.
\]

Positive values favour fine-tuning; negative values favour frozen transfer. The paired 95% confidence-interval half-width \(h_{D,f}\) is computed from the five seed-level paired differences using a Student-t interval with four degrees of freedom.

The representation diagnostics are:

### Early encoder-gradient variance

The paper measures the dispersion of flattened gradients on a fixed encoder parameter subset over the first \(K\) fine-tuning steps:

\[
GV_{D,f,s}
=
\frac{1}{d(K-1)}
\sum_{t=1}^{K}
\left\|g_{D,f,s,t}-\bar g_{D,f,s}\right\|_2^2.
\]

Here \(d\) is the number of selected gradient coordinates.

### Feature drift

Let \(z_i^{(0)}\) and \(z_i^{(\mathrm{ft})}\) be the pretrained and fine-tuned representations of the same input. The cosine feature drift is

\[
FD_{D,f,s}
=
1-\frac{1}{N}\sum_{i=1}^{N}
\frac{\langle z_i^{(0)},z_i^{(\mathrm{ft})}\rangle}
{\|z_i^{(0)}\|_2\|z_i^{(\mathrm{ft})}\|_2}.
\]

### Offline-probe alignment gain

Fit the same linear-probe family on pretrained and fine-tuned representations:

\[
A_{D,f}=P^{(\mathrm{ft})}_{D,f}-P^{(0)}_{D,f}.
\]

This measures whether the representation movement improves task alignment under the offline-probe evaluation.

## 5. Alignment-to-uncertainty rule

The diagnostic score is

\[
\hat\Gamma_{D,f}
=
\frac{A_{D,f}}{h_{D,f}+\epsilon},
\qquad
\epsilon=10^{-8}.
\]

The threshold is fixed by the ratio's units. A score of one means that the alignment gain equals the paired uncertainty scale.

\[
\begin{aligned}
\hat\Gamma_{D,f}<0
&\quad\Rightarrow\quad \text{frozen side},\\
0\leq\hat\Gamma_{D,f}<1
&\quad\Rightarrow\quad \text{near crossover},\\
\hat\Gamma_{D,f}\geq1
&\quad\Rightarrow\quad \text{fine-tuning side}.
\end{aligned}
\]

A small positive alignment gain is not automatically a resolved fine-tuning advantage. It must exceed the paired uncertainty scale.

## 6. What the paper does and does not establish

**Established within the paper's setup**
- The local profiled-risk expansion under the stated assumptions.
- The Gaussian comparative static: larger initial mismatch moves the toy crossover toward smaller sample sizes.
- The fixed diagnostic's endpoint assignments across the twelve 1% and 10% dataset-budget comparisons in the benchmark.
- The observed pattern that ImageNet-100 at 1% labels is the only statistically resolved frozen-feature advantage, while five of six 10% comparisons resolve in favour of fine-tuning.

**Not established by the paper**
- A universal label-count threshold for all datasets or model families.
- A theorem that applies globally to arbitrary non-convex neural-network training.
- A ranking of LoRA, adapters, or partial-layer fine-tuning.
- A universally optimal adapter rank or update subspace.

## 7. Open hypotheses and how to test them

The paper argues that intermediate adaptation methods may occupy points between frozen and full fine-tuning. A natural hypothesis is that a restricted update can reduce variance while retaining enough flexibility to improve task alignment. This is motivation for future experiments, not a result established by the current benchmark.

A direct test would keep datasets, label subsets, heads, and seed pairing fixed while varying:
- adapter placement and number of trainable layers;
- low-rank update rank;
- trainable parameter count;
- early gradient variance, feature drift, offline-probe gain, and paired test-accuracy uncertainty.

The same \(A/h\) diagnostic could then be evaluated for each restricted-update configuration. Such experiments would test whether the endpoint rule extends to intermediate methods; the current paper does not claim that it already does.
