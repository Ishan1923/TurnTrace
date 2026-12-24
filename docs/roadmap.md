# Turntrace · Roadmap

## 1. Test action masking

Add optional legal-action masking for human play. Evaluate the same saved checkpoints with and without it before recording. Label masked gameplay explicitly so viewers can distinguish it from the original evaluation.

Run a separate matched experiment with masking during training and evaluation. Apply the mask to sampling and to the policy used for computing gradients. Hold the architecture, rewards, seeds and learning rate fixed. Compare win and draw rates, reference reward and probability mass on illegal actions before masking.

## 2. Test generalization

Compare A and C on fresh seeds with the same validation scenarios. Add a simple tactical opponent that can win or block in one move. Keep a separate held-out suite for the selected configuration and record human games as demonstrations.

Once the masking comparison is complete, test the conventional win +1, loss −1 and draw 0 rewards as a separate change.

## 3. Prototype a Clash Royale experiment

Start with a small offline scenario, a fixed deck and a scripted opponent. Define observations, decision timing, legal deployments and an explicit wait action. Record attempted and executed actions, invalid-action causes and match outcomes.

Use a random legal policy as the first comparison. Expand to varying decks and opponents after the environment can replay a seeded match and the metrics distinguish valid play from tactical success. Current evidence comes from Tic-Tac-Toe.
