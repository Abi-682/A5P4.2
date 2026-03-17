# Problem 4.2 Bayesian Sensor Reasoning

## Setup
- Prior: $P(D=1)=0.15$, so $P(D=0)=0.85$
- Old sensor: $P(C=1|D=1)=0.85$, $P(C=1|D=0)=0.08$

## Part 1: No Creaking Observed
We want $P(D=1|C=0)$.

- Likelihoods:
  - $P(C=0|D=1)=1-0.85=0.15$
  - $P(C=0|D=0)=1-0.08=0.92$
- Evidence:
  - $P(C=0)=0.15\cdot0.15+0.92\cdot0.85=0.0225+0.782=0.8045$
- Posterior:
  - $P(D=1|C=0)=\dfrac{0.15\cdot0.15}{0.8045}=\dfrac{0.0225}{0.8045}\approx0.0280$

## Part 2: Creaking Observed
We want $P(D=1|C=1)$.

- Likelihoods:
  - $P(C=1|D=1)=0.85$
  - $P(C=1|D=0)=0.08$
- Evidence:
  - $P(C=1)=0.85\cdot0.15+0.08\cdot0.85=0.1275+0.068=0.1955$
- Posterior:
  - $P(D=1|C=1)=\dfrac{0.85\cdot0.15}{0.1955}=\dfrac{0.1275}{0.1955}\approx0.6522$

## Part 3: Sensor Comparison
New sensor: $P(C=1|D=1)=0.95$, $P(C=1|D=0)=0.02$.

- No creaking ($C=0$):
  - $P(C=0|D=1)=0.05$, $P(C=0|D=0)=0.98$
  - $P(C=0)=0.05\cdot0.15+0.98\cdot0.85=0.0075+0.833=0.8405$
  - $P(D=1|C=0)=\dfrac{0.05\cdot0.15}{0.8405}=\dfrac{0.0075}{0.8405}\approx0.0089$
- Creaking ($C=1$):
  - $P(C=1)=0.95\cdot0.15+0.02\cdot0.85=0.1425+0.017=0.1595$
  - $P(D=1|C=1)=\dfrac{0.95\cdot0.15}{0.1595}=\dfrac{0.1425}{0.1595}\approx0.8934$

Comparison summary:

| Quantity | Old sensor | New sensor |
| --- | ---: | ---: |
| $P(D=1|C=0)$ | 0.028 | 0.009 |
| $P(D=1|C=1)$ | 0.652 | 0.893 |

## Part 4: Multiple Adjacent Squares
Define:
- $D_1$: damage at (2,1), prior 0.15
- $D_2$: damage at (1,2), prior 0.15
- $D_1,D_2$ independent
- $A$: at least one adjacent square damaged

Step 1:
- $P(A)=1-P(D_1=0)P(D_2=0)=1-0.85\cdot0.85=1-0.7225=0.2775$
- $P(\bar A)=0.7225$

Step 2:
- $P(C=0)=P(C=0|A)P(A)+P(C=0|\bar A)P(\bar A)$
- $=(1-0.85)\cdot0.2775+(1-0.08)\cdot0.7225$
- $=0.15\cdot0.2775+0.92\cdot0.7225=0.041625+0.6647=0.7063$

Step 3:
- $P(D_1=1,C=0)=P(D_1=1)P(C=0|D_1=1)=0.15\cdot0.15=0.0225$
- Therefore:
  - $P(D_1=1|C=0)=\dfrac{0.0225}{0.7063}\approx0.0319$

The code implementation is in [src/problem_4_2_bayesian_sensor_reasoning.py](src/problem_4_2_bayesian_sensor_reasoning.py), and tests are in [tests/test_problem_4_2_bayesian_sensor_reasoning.py](tests/test_problem_4_2_bayesian_sensor_reasoning.py).
