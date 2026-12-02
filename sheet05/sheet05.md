# Computational Physics Sheet 5 — Discussion of numerical results and plots

## (1) Task 1: Pytorch Basics

### (1.1) What is a PyTorch tensor?

- multidimensional collection of numerical vals (similar to array)
- additionally supports automatic differentiation and computation accelerators (GPUs)

Example of a 2-dim tensor: 

$$
A = \begin{pmatrix}
 1&2  \\
 3&4 
\end{pmatrix}
$$

creatable using 
```python
import torch
A = torch.tensor([
    [1, 2],
    [3, 4]
])
# shape (2, 2)
```
#### (1.1.1) Basic Operations
The following operations are available
|Operation              |PyTorch syntax |Description|
|-----------------------|---------------|---|
|Addition               |$A+B$          |Element-wise addition|
|Subtraction            |$A-B$          |Element-wise subtraction|
|Multiplication         |$A*B$          |Element-wise multiplication|
|Division               |$A\div B$      |Element-wise division|
|Matrix multiplication  |$A @ B$        |Linear algebra matrix product|

To create a random $5\times 5$ tensor
```python
torch.manual_seed(42) # optional seed for reproducibility
torch.rand(5, 5)
```

#### (1.1.2) Reshaping and slicing

Starting with 

$$
A = \begin{pmatrix}
1 & 2 & 3 & 4 \\
5 & 6 & 7 & 8 \\
9 & 10 & 11 & 12 \\
13 & 14 & 15 & 16
\end{pmatrix}
$$

which has a shape of `(4, 4)`
Reshaping to `(2, 8)` would produce

$$
A' = \begin{pmatrix}
1 & 2 & 3 & 4 & 5 & 6 & 7 & 8 \\
9 & 10& 11& 12& 13& 14& 15& 16 \\
\end{pmatrix}
$$

**NOTICE** change of dimensions __not__ order.
PyTorch uses the same indexing conventions as NumPy:

```python
tensor[row, column]
```

E.G. given $A'$:
```python
reshaped[0, 0]  # First row, first column (1)
reshaped[1, 0]  # Second row, first column (9)
reshaped[:, 0]  # All rows, first column (1,9)
reshaped[:, -1] # Last column (negative for reverse)
```

#### (1.1.3) Concatenating and stacking tensors

Consider 

$$
A = \begin{pmatrix}
\textcolor{#398BE5}{1}&\textcolor{#398BE5}{2} \\
\textcolor{#398BE5}{3}&\textcolor{#398BE5}{4}
\end{pmatrix}, 
\quad
B = \begin{pmatrix}
\textcolor{#DF9548}{5}&\textcolor{#DF9548}{6} \\
\textcolor{#DF9548}{7}&\textcolor{#DF9548}{8}
\end{pmatrix}
$$

**Concatenating** along `dim=0` adds rows:

$$
\operatorname{cat}(\textcolor{#398BE5}{A}, \textcolor{#DF9548}{B}) =
\begin{pmatrix}
\textcolor{#398BE5}{1} & \textcolor{#398BE5}{2} \\
\textcolor{#398BE5}{3} & \textcolor{#398BE5}{4} \\
\textcolor{#DF9548}{5} & \textcolor{#DF9548}{6} \\
\textcolor{#DF9548}{7} & \textcolor{#DF9548}{8}
\end{pmatrix}
$$

**Stacking** along `dim=2`works different because it creates a new dimension.

$$
\text{stack}(\textcolor{#398BE5}{A}, \textcolor{#DF9548}{B}) =
\underbrace{
\begin{pmatrix}
(\textcolor{#398BE5}{1},\textcolor{#DF9548}{5}) &
(\textcolor{#398BE5}{2},\textcolor{#DF9548}{6})\\
(\textcolor{#398BE5}{3},\textcolor{#DF9548}{7}) &
(\textcolor{#398BE5}{4},\textcolor{#DF9548}{8})
\end{pmatrix}}_{S\;\in\;\mathbb{R}^{2\times2\times2}}
$$

<img src="tensor_stacking.svg" >

So for each position $(i,j)$, the resulting tensor contains a pair:

$$
S_{ij0} = A_{ij},\quad S_{ij1} = B_{ij}
$$

### (1.2) Implementing neural network

- consists of layers of interconnected neurons that transform input data into output data
- typically contains:
    - Input layer - receives input data
    - Hidden layer - perform transformations using learnable params and nonlinear activation functions
    - Output layer - Produces final prediction

<img src="neural_network.svg" >

Each fully connected layer performs a linear transformation:

$$
\boxed{\mathbf{y}=W\mathbf{x}+\mathbf{b}}
$$

where:
- $W$ - weight matrix (learnable)
- $b$ - bias vector (learnable)
- $x$ - input
- $y$ - output (transformed)

A nonlinear activation function is applied after each hidden layer:

$$
\boxed{\mathbf{h}=\sigma(W\mathbf{x}+\mathbf{b})}
$$

The activation function $\sigma$ is necessary because stacking linear layers without nonlinear activation functions would be similar to single affine transformation.

Common activation functions:

|Function|PyTorch|math. Definition|
|--------|-------|----------------|
|Tanh|nn.Tanh()|$\tanh$|
|ReLU|nn.ReLU()|$\max(0,x)$|
|Sigmoid|nn.Sigmoid()|$\frac{1}{1+e^{-x}}$|

#### (1.2.1) What is a neural network doing?

Suppose we want to approximate a function 

$$
f(x) = \sin^2(x)+cos(x)
$$

In ordinary programming we simply implement the equation.
Now if we don't have the equation but only the measurements:
|Input $x$|Measured output $y$|
|---:|---:|
|0|1.000|
|1|1.249|
|2|0.411|
|3|-0.970|

we want to construct a function that learns the relationship between $x$ and $y$.
We do that with the help of a neural network:
```mermaid
---
config:
  theme: dark
---
flowchart LR
    A(["Input<br>x=1"])
    B[["Neural Network<br>Adjustable math. function"]]
    C(["Prediction<br>y≈1.25"])
    A --> B --> C
```
Interestingly we never tell the neural network the original function or that it should calculate it. Instead it learns a mathematical approximation from examples.

#### (1.2.2) What is a neuron?

A neuron takes one or more numbers, multiplies them by *weights*, adds a *bias* and possibly applies an *activation function*.
E.g. a neuron that receives only one number $x$. It calculates 

$$
\boxed{z = wx+b}
$$

where:
- $x$ - input
- $w$ - weight
- $b$ - bias
- $z$ - result

Given for example 

$$
x=2,\quad w=3,\quad b=1
$$

The neuron calculates $z=7$.
Weights and biases are both parameters that the network can adjust while learning:
- weight $w$ determines how strongly an input influences the output
- bias $b$ shifts the result

#### (1.2.3) Why do we need an activation function?

- simple neuron can only represent a straight line.
- even if we put several linear transformations after another, result is still an affine (linear) function
E.g.: 

$$
z_1 = w_1 x+b
$$

followed by

$$
z_2 = w_2 z_1+b
$$

gives

$$
\begin{aligned}
z_2 &= w_2(w_1 x+b_1)+b_2\\
&=(w_2 w_1)x + (w_2b_1+b_2)
\end{aligned}
$$

which still is of the form $z = wx+b$.
To approximate curved and complicated functions, we introduce nonlinearity.
E.g. `Tanh` calculates 

$$
\boxed{a=\tanh(z)}
$$

A neuron with an activation function therefore calculates

$$
a = \sigma (wx+b)
$$

where $\sigma$ is the chosen activation function.

#### (1.2.4) Layers and multiple neurons
Instead of only one neuron, we can have several neurons calculate different transformations of the same input -> group of neurons form a **layer**
E.g. our network has the architecture

$$
\boxed{1\rightarrow 8\rightarrow 4\rightarrow 1}
$$

What happens:
1. **Input** - provide one number, e.g. $x=0.5$ 
2. **Hidden Layer 1** - eight neurons each calculate a different transformation of x. Each have their own weight and bias, so they can react differently to input
3. **Hidden Layer 2** - four neurons combine the eight outputs from previous layer
4. **Output** - last neuron combines four values to produce one prediction

or mathematically:

$$
\begin{aligned}
    h_1 &= \tanh(W_1 x+b_1) \\
    h_2 &= \tanh(W_2 h_1+b_2) \\
    y &= W_3 h_2 + b_3
\end{aligned}
$$

$W$ is here now a matrix because each layer contains several neurons.

#### (1.2.5) How does a neural network learn?

When first initializing a network, 
```python
model = NeuralNetwork(
    input_size=1,
    hidden_sizes=[8, 4],
    output_size=1
)
```
PyTorch initializes its weights and biases with random values -> network produces arbitrary predictions
E.g. we give it $x=0$. For our target function

$$
f(0) = \sin^2(0) + cos(0) = 1.
$$

But suppose our network predicts

$$
y_\text{pred} = 0.3
$$

We want to teach the network that its prediction should be closer to 1.

**<u>Step A - Calculate the error</u>**
We define a *loss function* measuring how incorrect the prediction is.
For regression, a common choice is the squared error:

$$
L = (y_\text{pred} - y_\text{true})^2
$$

For our example: $L = (0.3 - 1)^2 = 0.49$
The goal of the training is to minimize this loss over the training data.

**<u>Step B - Calculate gradients</u>**
The loss depends on the network's weights and biases:

$$
L = L(w_1, w_2, \dots, b_1, b_2, \dots)
$$

PyTorch calculates the derivatives

$$
\frac{\partial L}{\partial w_i},\quad \frac{\partial L}{\partial b_i}
$$

These gradients tell us how changing each parameter would affect the loss.

**<u>Step C - Update parameters</u>**
A simple optimization method is gradient descent.
It updates a weight according to 

$$
\boxed{w_\text{new} = w_\text{old} - \eta \frac{\partial L}{\partial w}}
$$

where $\eta$ is the learning rate, minus because we move in the direction that locally decreases the loss.
(Similar to minimizing a potential -> gradients tell which direction leads downhill)

**<u>Step D - Repeat</u>**
```mermaid
---
config:
  theme: dark
---
flowchart LR
    A(Input training data x)
    B[["Forward pass<br>Network produces prediction"]]
    C[["Calculate loss<br>Compare prediction with correct result"]]
    D[["Backpropagation<br>Calculate gradients of the loss"]]
    E(Optimizer updates weights and biases)
    A --> B --> C --> D --> E -->|repeat| A
```
After enough successful training iterations, the network ideally learns parameters that approximate the underlying function well.

#### (1.2.6) Implementing neural network with PyTorch

PyTorch provides `torch.nn` for building neural networks.
Important components:
|Component|Purpose|
|---------|-------|
|`nn.Module`|Base class for nn|
|`nn.Linear(a, b)`|Fully connected layer with $a$ inputs and $b$ outputs|
|`nn.Sequential()`|Combines multiple layers in sequence|
|`__init__()`|Initializes and defines layers|
|`forward()`|Defines forward pass of the network|
|`super().__init__()`|Initializes the parent `nn.Module` class|

A customizable neural network can be implemented with inheritance:
```python
import torch
import torch.nn as nn

class NeuralNetwork(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_sizes,
        output_size,
        activation=nn.Tanh,
        bias=True
    ):
        super().__init__()

        layers = []
        previous_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(
                nn.Linear(previous_size, hidden_size, bias=bias)
            )
            layers.append(activation())
            previous_size = hidden_size

        layers.append(
            nn.Linear(previous_size, output_size, bias=bias)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
```

The list `hidden_sizes` makes the architecture customizable. Each element defines the number of neurons in one hidden layer.
E.g.:
```python
model = NeuralNetwork(
    input_size=1,
    hidden_sizes=[8, 4],
    output_size=1,
    activation=nn.Tanh,
    bias=True
)
```
creates the architecture:

$$
\boxed{1\rightarrow8\rightarrow4\rightarrow1}
$$

with two hidden layers, containing 8 and 4 neurons.
The corresponding transformations are:

$$
\begin{aligned}
\mathbf{h}_1 &= \tanh(W_1x+\mathbf{b}_1),\\
\mathbf{h}_2 &= \tanh(W_2\mathbf{h}_1+\mathbf{b}_2),\\
y &= W_3\mathbf{h}_2+b_3.
\end{aligned}
$$

Notice: output layer has no activation function -> suitable for regression where continuous numerical values are predicted

#### (1.2.7) Counting trainable params

For full connected layer with $n_{\mathrm{in}}$ inputs and $n_\mathrm{out}$ outputs:

$$
N_{\mathrm{weights}}=n_{\mathrm{in}}n_{\mathrm{out}}
$$

$$
N_{\mathrm{biases}}=n_{\mathrm{out}}
$$

Therefore, with biases enabled,

$$
\boxed{N_{\mathrm{params}}=n_{\mathrm{in}}n_{\mathrm{out}}+n_{\mathrm{out}}}
$$

For our network $1\rightarrow 8 \rightarrow 4\rightarrow 1$:

|Layer|Weights|Biases|Total|
|---|---|---|---|
|$1\rightarrow 8$|8|8|16|
|$8\rightarrow 4$|32|4|36|
|$4\rightarrow 1$|4|1|5|
|*Total***|44|13|57|

which can be calculated using 
```python
total_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

bias_params = sum(
    p.numel()
    for name, p in model.named_parameters()
    if name.endswith(".bias") and p.requires_grad
)
```
Here
- `.parameters()` returns the networks parameters
- `.numel()` counts the elements in a parameter tensor
- `.requires_grad()` indicates wether a parameter is tracked for gradient computation
- `.named_parameters()` additionally returns the parameter names

#### (1.2.8) Forward pass and automatic differentiation

The forward pass is the process of sending input data through all layers to calculate a prediction.
```python
x = torch.tensor([[0.5]])
y = model(x)

print(y)
```
Calling `model(x)` invokes the networks `forward()` method.
The result may look like
```python
tensor([[-0.4510]], grad_fn=<AddmmBackward0>)
```
- `grad_fn` indicates that PyTorch is tracking operations for automatic differentiation (autograd) 
- during training, these derivatives are used to calculate how the weights and biases should change to reduce a loss function
- at this stage the network has only randomly initialized parameters -> output is not yet a trained prediction
- training requires 
    - repeatedly performing a forward pass 
    - calculating loss
    - computing gradients through backpropagation
    - updating parameters with optimizer




