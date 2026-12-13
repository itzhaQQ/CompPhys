# Computational Physics Sheet 6 — Discussion of numerical results and plots

## (1) HMC for the $\phi^4$ theory
---
### (1.1) The $\phi^4$ theory

In the Ising model, each lattice site contains a discrete spin 

$$
s_x \in \{ -1, +1 \} 
$$

In the $\phi^4$ theory, each site instead contains a continuous field value 

$$
\phi_x \in \mathbb{R}
$$ 

For our $4\times 4$ lattice, a config looks like

$$
\phi = \begin{pmatrix}
\phi_{00} & \phi_{01} & \phi_{02} & \phi_{03} \\
\phi_{10} & \phi_{11} & \phi_{12} & \phi_{13} \\
\phi_{20} & \phi_{21} & \phi_{22} & \phi_{23} \\
\phi_{30} & \phi_{31} & \phi_{32} & \phi_{33}
\end{pmatrix}
$$

there are 

$$
V = L^2 = 16
$$

independent field variables

```mermaid
---
config:
  layout: grid
  grid:
    columns: 4
    rowGap: 45
    columnGap: 65
    curve: rounded
  flowchart:
    curve: linear
    nodeSpacing: 20
    rankSpacing: 25
    wrappingWidth: 500
    minNodeWidth: 0
    theme: redux-dark
---
flowchart TD

    %% Lattice sites
    A((00))
    B((01))
    C((02))
    D((03))

    E((10))
    F((11))
    G((12))
    H((13))

    I((20))
    J((21))
    K((22))
    L((23))

    M((30))
    N((31))
    O((32))
    P((33))

    %% Horizontal connections
    A --- B --- C --- D
    E --- F --- G --- H
    I --- J --- K --- L
    M --- N --- O --- P

    %% Vertical connections
    A --- E --- I --- M
    B --- F --- J --- N
    C --- G --- K --- O
    D --- H --- L --- P

    %% Periodic boundary connections
    A -.- M
    D -.- P

    %% Node styling
    classDef site fill:#11202D,stroke:#398BE5,stroke-width:3px,color:#FFFFFF
    class A,B,C,D,E,F,G,H,I,J,K,L,M,N,O,P site

    %% Connection styling
    linkStyle default stroke:#777777,stroke-width:2px
    linkStyle 24,25 stroke:#DF9548,stroke-width:3px,stroke-dasharray:6 4
```

The goal is to sample field config according to 

$$
p(\phi) = \frac{e^{-S(\phi)}}{Z}
$$

Here $S(\phi)$ is the euclidean lattice action (role analogous energy in a statistical) 

$$
S(\phi) = \sum_x \left[ \sum_{\mu=1}^2(\phi_{x+\hat{\mu}} - \phi_x)^2 + m^2\phi_x^2 + \lambda\phi_x^4 \right]
$$

with three contributions:
|Term|Physical meaning|
|----|----|
|$(\phi_{x+\hat{\mu}})^2$|Penalizes differences between neighbouring field values|
|$m^2\phi_x^2$|Quadratic contrib to the local potential|
|$\lambda\phi_x^4$|Quartic self-interaction that stabilizes the potential for $\lambda > 0$|

---
### (1.2) Deriving the force

Task 1a asks to derive

$$
\boxed{F_x = \frac{\partial S}{\partial\phi_x}}
$$

We differentiate the three contributions separately.

**<u>A. Quadratic Term</u>**

$$
\frac{\partial}{\partial\phi_x} (m^2\phi_x^2) = 2m^2\phi_x
$$

**<u>B. Quartic Term</u>**

$$
\frac{\partial}{\partial\phi_x} (\lambda\phi_x^4) = 4\lambda\phi_x^3
$$

**<u>C. Nearest neighbour Term</u>**
For each lattice direction $\mu$, the variable $\phi_x$ appears in two contributions:
$$
(\phi_{x+\hat{\mu}}-\phi_x)^2
$$

and

$$
(\phi_x - \phi_{x-\hat{\mu}})^2
$$

differentiating both gives

$$
\begin{align*}
    \frac{\partial}{\partial\phi_x} &\left[ (\phi_{x+\hat{\mu}}-\phi_x)^2 + (\phi_x - \phi_{x-\hat{\mu}})^2 \right]\\
    &= 2(\phi_x - \phi_{x+\hat{\mu}}) + 2(\phi_x - \phi_{x-\hat{\mu}})\\
    &= 2(2\phi_x - \phi_{x+\hat{\mu}} - \phi_{x-\hat{\mu}})
\end{align*}
$$

summing over both lattice directions:

$$
F_x^{\text{kin}} = 2\sum_{\mu=1}^2(2\phi_x - \phi_{x+\hat{\mu}} - \phi_{x-\hat{\mu}})
$$

combining the contributions we obtain

$$
\boxed{F_x = 2\sum_{\mu=1}^2(2\phi_x - \phi_{x+\hat{\mu}} - \phi_{x-\hat{\mu}}) + 2m^2\phi_x + 4\lambda\phi_x^3}
$$

---
### (1.3) Implementation of Hybrid Monte Carlo

Simulate field config with the artificial Hamiltonian

$$
\boxed{H(\pi, \phi) = \frac{1}{2}\sum_x \pi_x^2 + S(\phi)}
$$

where each lattice site has its own conjugate momentum

$$
\pi_x \sim \mathcal{N}(0,1)
$$

#### (1.3.1) Leapfrog integrator

Hamilton's equations are

$$
\dot{\phi}_x = \pi_x,\quad \dot{\pi}_x = -\frac{\partial S}{\partial\phi_x} = -F_x
$$

For each trajectory of length $\tau=1$ divided into $N_{md}$ steps, the step size is 

$$
\epsilon = \frac{1}{N_{md}}
$$

A single leapfrog step consists of 

$$
\begin{align*}
  \pi &\leftarrow \pi - \frac{\epsilon}{2}\\
  \phi &\leftarrow \phi + \epsilon\pi\\
  \pi&\leftarrow \pi-\frac{\epsilon}{2}F(\phi)
\end{align*}
$$

and we apply thi $N_{md}$ times to obtain a proposal $(\phi', \pi')$.
Because leapfrog is not perfectly energy-conserving, we calc

$$
\Delta H = H(\pi',\phi') - H(\pi,\phi)
$$

and accept the proposed config with probability

$$
P_{acc} = \min(1, e^{-\Delta H})
$$

---
## (2) Normalizing flows
---
### (2.1) What's a normalizing flow

In HMC we generate a new field config through a Markov chain

$$
\phi^{(0)} \rightarrow \phi^{(1)} \rightarrow \phi^{(2)} \rightarrow \dots
$$

Successive configs are generally correlated.

A normalizing flow instead starts with independent Gaussian random vars,

$$
z_x \sim \mathcal{N}(0,1)
$$

and transforms them into field configs using a neural network

$$\boxed{\phi = f_\theta(z)}$$

Transformations designed to be invertible and differentiable, which allows to calculate the generated field config and its probability density

$$
\boxed{\log q_\theta(\phi) = \log q_0(z) - \log\left| \det\frac{\partial\phi}{\partial z} \right|}
$$

### (2.2) Affine coupling layers

The determinant of a general $V\times V$ matrix costs $\mathcal{O}(V^3)$ operations, so the layers must be chosen such that it is cheap. We use affine coupling layers. The sites are split into the two sublattices of a checkerboard, described by a mask $M_x\in\{0,1\}$. A layer keeps the sites with $M_x = 1$ fixed and transforms the others with an affine map whose parameters depend on the fixed sites,
$$
x_x = M_x z_x + (1 - M_x)\big[z_x\,e^{s_x(M\odot z)} + t_x(M\odot z)\big] ,
$$
where $M\odot z$ is the configuration with the transformed sites set to zero. The functions $s, t:\mathbb{R}^{V}\to\mathbb{R}^{V}$ are given by a fully connected neural network (multilayer perceptron, lecture 7), whose input is the configuration $M\odot z$, flattened to a vector of length $V$, and whose output is a vector of length $2V$, which contains $s$ and $t$. Consecutive layers alternate between the two sublattices.



























































