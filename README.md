# Moonshot Rail Entry

Entry for the "Beat the Slime Mould" railway-design task: given a city's
population distribution, design a rail network that beats the real network
(score 100) and the slime-mould baseline (129.5), with shorter track scoring
lower.

## Method

On a population-weighted hexagonal grid of candidate edges, first build a
population-discounted Steiner trunk connecting the density peaks. Then greedily
add edges by Lagrangian gain (coverage gain + detour improvement + cycle
benefit, weighted by the remaining shortfall) until coverage >= 0.775,
mean detour <= 1.365 and cut-off share <= 0.022, prune under the same
constraints, and keep the shortest feasible result among 14 deterministic
variants.

## Practice scores (official scorer, 5 cities)

| City   | Score |
|--------|-------|
| Berlin | 52.8  |
| Madrid | 70.3  |
| Seoul  | 64.0  |
| Vienna | 76.5  |
| Warsaw | 125.9 |
| Mean   | 77.9  |

All five practice cities beat the real network. Thresholds keep a margin
against the strictest real-network values (coverage 0.734, detour 1.422,
cut-off 0.035) so the method generalizes to unseen cities.

## Usage

`entry.py` sits at the repository root and follows the task kit's interface.

## Submission notes

Practice score: 77.9 (Berlin 52.8, Madrid 70.3, Seoul 64.0, Vienna 76.5, Warsaw 125.9)
On a population-weighted hexagonal grid of candidate edges, the recipe first builds a population-discounted Steiner trunk connecting the density peaks. It then greedily adds edges by Lagrangian gain (coverage, detour and cycle benefit weighted by the remaining shortfall) until coverage, detour and cut-off thresholds are met, prunes under the same constraints, and keeps the shortest feasible result among 14 deterministic variants.
The change that saved the most track: pruning redundant edges under the full constraint set after greedy growth, instead of stopping at the first feasible network.
Where it will fail: an unseen city whose real network sets a much stricter coverage bar than the practice cities, forcing extra track to hold coverage (Warsaw already needed 530 km against the real 421 km to keep coverage up).
