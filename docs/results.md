# Turntrace · Results

All measured results below are for Tic-Tac-Toe against random opponents. The trained policies were unmasked.

| Study | Main result |
|---|---|
| Seed-42 Docker baseline | At 10,000 episodes, 521 wins and 448 illegal endings in 1,000 greedy games. The verified replay matched parameters and random states. |
| Five fresh baseline seeds | Three policies ended all validation games illegally. The other two won 51.6% and 52.1%. |
| First reward change, seed 42 | Win +2, loss −1, draw +1 and illegal −0.5 produced 49.0% wins versus 52.1% for the original checkpoint. |
| Matched +2 versus +10 trial | Raising only the win reward improved aggregate wins from 11.67% to 48.33% at 1,000 episodes across seeds 42–44. |
| Extending +10 to 10,000 episodes | At illegal −0.5 and draw +1, wins stayed at 290 of 600. At learning rate 0.0005, illegal penalties of −4 and −10 each collapsed two of three seeds. Draw bonuses of +5 and +10 produced no greedy validation draws. |

## Final matched comparison

All four runs used win +10, loss −1, draw +1 and discount 1.0. Results combine 200 validation games per seed across seeds 42–44 after 10,000 training episodes per seed. Reference rewards were +1, −1, +0.1 and −4 for win, loss, draw and illegal outcomes.

| Run | Illegal penalty | Learning rate | Wins | Illegal | Mean reference reward | Collapsed seeds |
|---|---:|---:|---:|---:|---:|---:|
| A | −0.5 | 0.0005 | 48.33% | 47.50% | −1.458 | 0/3 |
| B | −4 | 0.0005 | 16.67% | 82.17% | −3.132 | 2/3 |
| C | −4 | 0.0001 | 48.33% | 46.83% | −1.438 | 0/3 |
| D | −10 | 0.00005 | 45.83% | 49.17% | −1.558 | 0/3 |

C had the best final reference score. A reached the same aggregate win rate by 1,000 episodes. Lowering the learning rate at penalty −4 improved results in the matched runs. Larger early gradient swings by themselves did not produce more exploration. Three seeds give limited evidence about performance on new seeds, and human play has no measured win rate.

## Experiment graphs

The reward sweep shows how changing illegal penalties and draw rewards affected performance, gradient size and collapse.

![Reward sweep results](figures/win10-comparison.svg)

The A–D comparison shows validation wins alongside gradient direction, policy entropy, KL divergence and board diversity.

![Exploration and learning curves for experiments A through D](figures/oscillation-ABCD.svg)
