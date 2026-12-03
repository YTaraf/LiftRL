# Methodology

## Purpose

LiftRL explores whether historical workout records can support cautious, interpretable progression recommendations. It is an educational experiment, not a medical product. Recommendations in any real-world pilot must be reviewed and accepted by the user.

## Planned stages

1. Preserve source data and build explicit data validation and quality reporting.
2. Explore workout history descriptively, without treating trends as causal evidence.
3. Establish a transparent rule-based progression baseline.
4. Evaluate chronological predictive baselines where the data supports them.
5. Build a small, interpretable simulator and document its assumptions and uncertainty.
6. Consider a bandit or RL method only after the baseline and simulator are working.
7. If piloted, record user acceptance and subsequent outcomes; treat a one-person, one-month pilot as a feasibility study.

Historical records describe actions that were taken. They do not reveal how a person would have performed under an untried recommendation. Simulation results therefore cannot establish real-world effectiveness.

## Safety principles

- Keep recommendations conservative, bounded, and subject to human approval.
- Provide maintain and reduce choices; never train through pain.
- Enforce safety rules independently of any learned policy.
- Do not recommend maximal lifts or automatically increase load after every successful workout.
- Treat discomfort or injury-related feedback as a reason to stop or reduce a recommendation.

The reward function and simulator assumptions are not finalized in this scaffold and must be justified before use.
