# Rule-Based Baseline Validation

## Frozen configuration

The baseline is scoped to the 34 exercises in the current routine. Each exercise has an explicit repetition range, expected working-set count, minimum history requirement, and reviewed load increment. Repetition targets do not exceed 10. Dumbbell Forearm Curls is configured for two working sets. Weight changes are limited to one configured increment per session.

Pull-Ups and Hanging Leg Raises use total resistance: 170 lb bodyweight plus the recorded external load. A recorded zero therefore means 170 lb total resistance. The baseline reports total resistance and external load separately. Cable Lateral Raises, Machine Pec Deck, and Machine Belt Squat are expected to use one weight across working sets in future sessions; historical sessions with variable set weights remain review cases.

## Verification

- Pytest: 30 passed. Three dependency deprecation warnings were emitted.
- Held-out evaluation: 310 recommendations across the configured routine.
- Actions: 284 maintain, 1 increase, 0 decrease, and 25 review.
- Review outcomes: 20 sessions had variable working weights; 5 lacked eight prior valid sessions.
- The evaluation split unique dates chronologically into 70% train, 15% validation, and 15% test. Sessions on a date remain together; recommendations use only earlier dates.

Evaluation outputs contain personal workout history and remain local under the ignored `experiments/results/` directory. The raw workbook and processed set records are also excluded from Git.

## Interpretation and limits

This baseline is frozen as a behavioral reference for a future model comparison. The held-out evaluation checks chronological consistency and recommendation behavior; it does not establish that recommendations improve hypertrophy. Historical data contains actions actually taken, not outcomes for untried actions. The test partition produced one increase and no decreases, so held-out evidence for those actions is limited. Review outcomes are intentional safeguards for variable-weight sessions and insufficient history. The workbook does not provide reliable RPE, pain, discomfort, recommendation acceptance, or adherence measures.

The baseline can serve as a reference for a prototype, provided the comparison preserves the review action and does not claim real-world effectiveness. A future ML approach still needs a separately justified state, action, reward, and transition model.
