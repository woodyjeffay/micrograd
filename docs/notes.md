# Micrograd

Micrograd is an autograd (automatic gradient) engine
Backprop alogrithm allows you to efficiently evaluate the gradient of a loss function w.r.t. the weights of a neural network
We can then tune the weights to minimise the loss of the NN
Backprop is at the core of any deep learning library

Micrograd allows you to build out mathematical expressions

# Note 

scalar-valued autograd engine, works on level of individaul scalars

Taking nns and breaking them down to individual atoms of scalars

This is more of a learning exercise than a real process used in training

Used to understand backprop, chain rule, nn training

To train bigger networks, we use tensors (matrices) -> the maths remains the same

## Example

a = Value(-4), b = Value(2)

c = a + b
d = a * b + b**3
c += c +1
c += 1 + c + (-a)
d += d * 2 + (b + a).relu()
d += 3 * d + (b - a).relue()
e = c - d
f = e**2
g = f / 2.0
g += 10.0 / f
print(f"{g.data:.4f}") # prints 24.7041, i.e., outcome of forward pass
g.backward()
print(f"{a.grad:.4f}") # prints 138.8338 i.e., the numberal value of dg/da
print(f"{b.grad:.4f}") # prints 645.5773 i.e., the numberal value of dg/db

Building out expression graph with inputs a, b to create output g
Micrograd builds out expression, e.g., it knows that c is a value, result of addition between child nodes (a, b)
Maintains points to a, b value objects

Forward pass finds value of g.data
Backward pass (backpropagation) at g, starts at g, runs bakckwards through expression graph, recursively calls chain rule.
Evaluating the derivative of g, w.r.t. all internal nodes (f, e, d, etc.)
Then we can query derivative of g w.r.t. a and w.r.t. b -> tells us how a, b affect g
If we increase the size of a, the slope of growth of g wiill be ~138
And if we increase the size of b, the slope of growth of g wiill be ~645

## Neural networks

NNs are mathematical expressions, take input data and the weights of an NN, outputs predictions or loss function

Backprop used to train them
