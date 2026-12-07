# micrograd

A tiny scalar-valued autograd engine and a small neural network library built on top of it, written while following Andrej Karpathy's micrograd lecture.

Every number is wrapped in a `Value` object that remembers how it was produced. Calling `.backward()` on the final output walks that expression graph in reverse topological order and applies the chain rule. Every node then holds the gradient of the output with respect to itself. That is backpropagation, the same algorithm deep learning libraries use, just on single scalars instead of tensors.

## Project layout

```
micrograd/
├── micrograd/
│   ├── engine.py   # Value class (autograd) + graphviz helpers (trace, draw_dot)
│   └── nn.py       # Neuron, Layer, MLP + a small training loop
├── images/         # Rendered computation graphs used below
├── docs/notes.md   # Lecture notes
├── pyproject.toml
└── requirements.txt
```

## Getting started

Rendering graphs needs the Graphviz system binary as well as the Python package:

```bash
brew install graphviz            # or: apt install graphviz
pip install -r requirements.txt
```

Train the example MLP:

```bash
cd micrograd
python nn.py
```

This trains a 3-4-4-1 MLP on four toy examples for 20 steps of gradient descent, prints the loss at each step, and writes the loss's computation graph to `graph.svg`.

## 1. A simple expression

```python
from engine import Value, draw_dot

a = Value(-2.0, label="a")
b = Value(3.0, label="b")
d = a * b;  d.label = "d"
e = a + b;  e.label = "e"
f = d * e;  f.label = "f"

f.backward()
draw_dot(f)
```

![Computation graph of a simple expression](images/simple_test.svg)

Each box shows a node's `data` (forward pass) and `grad` (df/dnode, from the backward pass). The small circles are the operations that produced each node.

`a` and `b` are each used twice, so their gradients collect contributions from both paths: `a.grad = -3` and `b.grad = -8`. This is why `_backward` uses `+=` instead of `=`.

## 2. A single neuron

A neuron computes `tanh(x1*w1 + x2*w2 + b)`. Built out of `Value`s, the whole neuron is just another expression graph, so the gradient of every weight and the bias comes for free. Here `x1 = 2`, `x2 = 0`, `w1 = -3`, `w2 = 1` and `b = 6.8814`, giving an output of `o = 0.7071`:

![Computation graph of a single neuron](images/neuron_graph.svg)

## 3. A multi-layer perceptron

`nn.py` stacks neurons into a `Layer` and layers into an `MLP`. The graph below is the full forward pass and mean-squared-error loss of `MLP(3, [4, 4, 1])` over the four training examples: hundreds of scalar operations, each holding its own gradient after `loss.backward()`.

![Computation graph of the MLP loss](images/MLP_graph.svg)

Training is plain gradient descent:

```python
for k in range(20):
    ypred = [n(x) for x in xs]                                  # forward
    loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))

    for p in n.parameters():                                    # zero grads
        p.grad = 0.0
    loss.backward()                                             # backward

    for p in n.parameters():                                    # update
        p.data += -0.1 * p.grad
```

## Supported operations

`Value` supports `+`, `-`, `*`, `/`, `**` (int/float exponents), unary `-`, `tanh()` and `exp()`, with the reflected versions (`2 * v`, `1 + v`, `1 - v`, `1 / v`) too.

## Credits

Based on Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) and his lecture *The spelled-out intro to neural networks and backpropagation*.
