# Problem 4.1 Bayesian Sensor Reasoning

Using Bayes' rule with prior $P(D=1)=0.15$:

## Part 1: No creaking observed (base sensor)
- Sensor: $P(C=1|D=1)=0.85$, $P(C=1|D=0)=0.08$
- Need: $P(D=1|C=0)$
- Result: **0.027968**

## Part 2: Creaking observed (base sensor)
- Need: $P(D=1|C=1)$
- Result: **0.652174**

## Part 3: New sensor comparison
- New sensor: $P(C=1|D=1)=0.95$, $P(C=1|D=0)=0.02$
- $P(D=1|C=0)$ = **0.008923**
- $P(D=1|C=1)$ = **0.893417**
- Better sensor pushes posteriors farther apart (more certainty).

## Part 4: Two adjacent squares, no creaking
- $D_1$: damage at (2,1), $D_2$: damage at (1,2), independent with prior 0.15 each
- Base sensor noisy OR model:
  - $P(C=1 | D_1 \lor D_2)=0.85$
  - $P(C=1 | \neg D_1 \land \neg D_2)=0.08$
- Need: $P(D_1=1|C=0)$
- Result: **0.031855**

These values are also computed in `src/problem_4_1_bayesian_sensor_reasoning.py` and validated by pytest.
