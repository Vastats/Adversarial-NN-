# Robust growth-optimal investing with adversarial neural networks

How should you invest when you know how the market behaves in the long run, but not its drift? This project answers the
question twice for a mean-reverting market: once with a mathematical derivation, and once by training two neural networks
against each other in PyTorch. The derivation gives an exact answer to check the networks against.

**In one minute**

- **Problem.** Find the trading strategy with the best long-run growth rate when an adversary ("Nature") picks the worst
  drift that is still consistent with the market's known long-run distribution.
- **What I did.** I derived the optimal strategy and growth rate in closed form, then trained an agent network (the
  strategy) against an adversary network (the drift) on simulated paths.
- **What I found.** The trained strategy reaches a growth rate of 0.244, against 0.25 in theory. The adversary turns out
  to have no real power here, and the theory explains why.

![Growth rate during training, and the learned strategy next to the exact one](figures/results.png)

## Results

Two assets, $\Sigma = c = I_2$, evaluated on 20,000 fresh simulated paths:

| | Growth rate | Standard error |
|---|---|---|
| Theory | 0.2500 | |
| Exact strategy, simulated | 0.2491 | 0.0018 |
| Learned strategy, simulated | 0.2440 | 0.0016 |

The learned strategy has the right shape, but it is still about 14% away from the exact one (relative $L^2$ error). The
growth rate is flat near its optimum, so an error of that size costs only about 2% of growth.

**The adversary makes no real difference.** Across five quite different drifts, the growth rate of the trained strategy
stays between 0.244 and 0.247, which is within sampling noise. This is what the theory predicts: the growth rate depends
only on the long-run distribution, and Nature is not allowed to change that.

## How it works

**1. Market.** Prices follow an Ornstein-Uhlenbeck process, $dX_t = -BX_t\,dt + \sigma\,dW_t$ with
$\sigma\sigma^\top = c$, whose long-run distribution is $\mathcal N(0, \Sigma)$.

**2. What Nature can do.** Keeping that distribution fixed forces $B\Sigma + \Sigma B^\top = c$. The solutions are
$B = B_0 + S\Sigma^{-1}$ with $S$ skew-symmetric, which leaves $d(d-1)/2$ free parameters.

**3. Exact solution.** For strategies of the form $\theta_t = \nabla\varphi(X_t)$, Itô's formula and the ergodic theorem
give a growth rate that does not depend on $B$. The remaining problem is linear-quadratic, with solution

$$\theta^*(x) = -\tfrac12\Sigma^{-1}x, \qquad g^* = \tfrac18\mathrm{Tr}(\Sigma^{-1}c).$$

**4. Networks.** The agent is a small network for the potential $\varphi$, and automatic differentiation turns it into the
strategy $\nabla\varphi$. The adversary outputs the entries of $S$, so every drift it proposes is valid by construction.

**5. Training.** The agent takes five gradient steps for each step of the adversary, so that it can keep up. The
adversary's gradient is computed through the whole simulation of the process.

The full derivation is in the three-page [report](docs/report.pdf).

### Limitations

- The market is a small test case: two assets with identity covariance matrices.
- The training loss uses a formula that already relies on the long-run distribution being fixed. The networks therefore
  confirm the theory but do not test it independently.
- Each training step uses only 100 paths, so the growth rate during training is noisy.

## Run it

```sh
pip install -r requirements.txt
jupyter notebook adversarial_growth.ipynb
```

The notebook takes about two minutes on a laptop-class CPU. No GPU is needed.

| Path | Contents |
|---|---|
| `adversarial_growth.ipynb` | Simulation, networks, training and results |
| `docs/report.pdf` | Derivations |
| `figures/` | The figure above, written by the notebook |

## Background

This was a mini-project for the course *Mathematics for New Technologies in Finance* at ETH Zurich (2026). The setting
comes from:

- D. Itkin, B. Koch, M. Larsson, J. Teichmann (2022), *Ergodic robust maximization of asymptotic growth with stochastic
  factor processes*, [arXiv:2211.15628](https://arxiv.org/abs/2211.15628)
