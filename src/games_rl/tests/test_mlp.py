import unittest
import numpy as np

from games_rl.models.mlp import layer, mlp


class Checks(unittest.TestCase):
    def test_mlp(self):
        rng = np.random.default_rng(42)
        model = mlp([
            layer(9, 32, "relu", rng=rng),
            layer(32, 16, "relu", rng=rng),
            layer(16, 9, "softmax", rng=rng)
        ])

        x = rng.standard_normal((9, 1))

        target = np.zeros((9, 1))
        target[4, 0] = 1

        epsilon = 1e-5


        def calculate_loss():
            prediction = model.forward(x)
            return 0.5 * np.sum((prediction - target) ** 2)


        # Analytical gradients
        prediction = model.forward(x)

        model.zero_grad()
        model.backward(prediction - target)

        total = 0
        passed = 0
        max_error = 0.0

        # Numerical gradient verification
        for layer_index, l in enumerate(model.layers):

            for name, param, grad in [
                ("weights", l.weights, l.dW),
                ("bias", l.bias, l.db)
            ]:

                for idx in np.ndindex(param.shape):

                    original = param[idx]

                    param[idx] = original + epsilon
                    loss_plus = calculate_loss()

                    param[idx] = original - epsilon
                    loss_minus = calculate_loss()

                    param[idx] = original

                    numerical = (
                        loss_plus - loss_minus
                    ) / (2 * epsilon)

                    analytical = grad[idx]

                    error = abs(analytical - numerical)

                    max_error = max(max_error, error)
                    total += 1

                    if np.isclose(
                        analytical,
                        numerical,
                        atol=1e-6,
                        rtol=1e-4
                    ):
                        passed += 1

                    else:
                        print(
                            f"FAILED: Layer {layer_index + 1}, "
                            f"{name}{idx}, error={error}"
                        )

        print(f"Parameters tested: {total}")
        print(f"Passed: {passed}")
        print(f"Failed: {total - passed}")
        print(f"Maximum absolute error: {max_error}")

        assert passed == total
