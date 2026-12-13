# Computational Physics Sheet 6 — Discussion of numerical results and plots

## (1) The $\phi^4$ theory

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