
import numpy as np

from games_rl.models.activations import softmax


class DenseLayer:

    def __init__(
        self,
        input_size: int,
        no_of_neurons: int,
        activation_function: str,
        *, rng: np.random.Generator | None = None,
    ):

        self.input_size = input_size
        self.no_of_neurons = no_of_neurons

        # Activation function selection
        if activation_function == "relu":
            self.activation_function = self.ReLU

        elif activation_function == "softmax":
            self.activation_function = self.softmax

        elif activation_function == "linear":
            self.activation_function = self.no_activation

        else:
            raise ValueError("Unsupported activation function")

        # Weight and bias initialisation
        if rng is None:
            rng = np.random.default_rng()

        scale = np.sqrt(
            2 / self.input_size
            if activation_function == "relu"
            else 1 / self.input_size
        )

        self.weights = rng.standard_normal(
            (self.no_of_neurons, self.input_size)
        ) * scale

        self.bias = np.zeros((self.no_of_neurons, 1))

        # Gradient accumulation buffers
        self.dW = np.zeros_like(self.weights)
        self.db = np.zeros_like(self.bias)

        # Forward propagation cache
        self.input = None
        self.z = None
        self.output = None

    # ----------------------------------------
    # Activation functions
    # ----------------------------------------

    def relu(self, input: np.ndarray) -> np.ndarray:

        return np.maximum(0, input)

    ReLU = relu

    def derivative_relu(self, input: np.ndarray) -> np.ndarray:

        return (input > 0).astype(input.dtype)

    def softmax(self, input: np.ndarray) -> np.ndarray:
        return softmax(input)

    def derivative_softmax(
        self, probabilities: np.ndarray
    ) -> np.ndarray:

        p = probabilities.reshape(-1, 1)

        # Softmax Jacobian
        return np.diagflat(p) - (p @ p.T)

    def no_activation(self, input: np.ndarray) -> np.ndarray:

        return input

    # ----------------------------------------
    # Forward propagation
    # ----------------------------------------

    def forward(self, input: np.ndarray) -> np.ndarray:

        self.input = np.asarray(
            input, dtype=float
        ).reshape(self.input_size, 1).copy()

        # Linear transformation
        self.z = self.weights @ self.input + self.bias

        # Apply activation
        self.output = self.activation_function(self.z)

        return self.output

    # ----------------------------------------
    # Backward propagation
    # ----------------------------------------

    def backward(self, gradient: np.ndarray) -> np.ndarray:

        if self.z is None:
            raise RuntimeError(
                "Forward must be called before backward"
            )

        gradient = np.asarray(
            gradient, dtype=float
        ).reshape(self.no_of_neurons, 1)

        # Calculate local delta
        if self.activation_function == self.ReLU:

            delta = gradient * self.derivative_relu(self.z)

        elif self.activation_function == self.softmax:

            jacobian = self.derivative_softmax(self.output)

            delta = jacobian.T @ gradient

        elif self.activation_function == self.no_activation:

            delta = gradient

        else:
            raise ValueError("Unsupported activation function")

        # Accumulate weight and bias gradients
        self.dW += delta @ self.input.T
        self.db += delta

        # Propagate gradient to previous layer
        g_prev = self.weights.T @ delta

        return g_prev

    # ----------------------------------------
    # Gradient management
    # ----------------------------------------

    def zero_grad(self) -> None:

        self.dW.fill(0)
        self.db.fill(0)

    def update_weights(self, learning_rate: float) -> None:

        self.weights -= learning_rate * self.dW
        self.bias -= learning_rate * self.db


class MLP:

    def __init__(self, layers : list[DenseLayer]):

        if not layers:
            raise ValueError("MLP requires at least one layer")

        for current, following in zip(layers, layers[1:]):
            if current.no_of_neurons != following.input_size:
                raise ValueError("Incompatible layer dimensions")

        self.layers = layers
        

    def forward(self, inputs: np.ndarray):
        inputs_ = inputs
        for dense in self.layers:
            inputs_ = dense.forward(inputs_)
        return inputs_

    def backward(self, gradients: np.ndarray):
        gradients_ = gradients
        for dense in reversed(self.layers):
            gradients_ = dense.backward(gradients_)
        return gradients_

    def zero_grad(self):
        for dense in self.layers:
            dense.zero_grad()

    def update_weights(self, learning_rate : float):
        for dense in self.layers:
            dense.update_weights(learning_rate)

    def state_dict(self) -> dict[str, np.ndarray]:
        parameters = {}
        for i, dense in enumerate(self.layers):
            parameters[f"W{i}"] = dense.weights.copy()
            parameters[f"b{i}"] = dense.bias.copy()
        return parameters

    def load_state_dict(self, parameters):
        validated = []
        for i, dense in enumerate(self.layers):
            weights = parameters[f"W{i}"]
            bias = parameters[f"b{i}"]
            if weights.shape != dense.weights.shape:
                raise ValueError("Weight shape mismatch")
            if bias.shape != dense.bias.shape:
                raise ValueError("Bias shape mismatch")
            validated.append((weights.copy(), bias.copy()))

        for dense, (weights, bias) in zip(self.layers, validated):
            dense.weights = weights
            dense.bias = bias
        self.zero_grad()

    def save(self, path: str):
        np.savez_compressed(path, **self.state_dict())

    def load(self, path: str):
        with np.load(path, allow_pickle=False) as parameters:
            self.load_state_dict(parameters)


layer = DenseLayer
mlp = MLP
