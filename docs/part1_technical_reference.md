# LiftRL Part 1 Technical Reference

This document consolidates the baseline, data methodology, supervised model audit, and RL simulator architecture/results. For the cross-method summary, see [Part 1 Models and Findings](../notebooks/05_model_findings.ipynb).

## Part 1 status and data scope

**Dataset scope:** Historical metrics below describe the refreshed full private workbook evaluation after the latest two workout days were added. The six notebooks’ saved aggregate tables and plots were also generated from this full workbook, with dates shifted in memory. The full workbook is not included in this repository. Each research notebook requires the original workbook at `data/raw/Exercise_History.xlsx` and stops if it is missing; none substitutes the public sample. Evaluation command-line tools can select that sample explicitly for a smaller-scope demonstration, whose results do not reproduce the full-history findings.

Part 1 is complete as a research prototype. It includes the data pipeline, the rule-based progression baseline, supervised prediction and persistence comparison, and a simulation-only Q-learning experiment. The notebooks and evaluation scripts use the complete local workbook when run with the required file; no real-world training benefit or hypertrophy effect has been validated.

## Baseline validation

### Frozen configuration

The baseline is scoped to the 34 exercises in the current routine. Each exercise has an explicit repetition range, expected working-set count, minimum history requirement, and reviewed load increment. Repetition targets do not exceed 10. Dumbbell Forearm Curls is configured for two working sets. Weight changes are limited to one configured increment per session.

Pull-Ups use total resistance: 170 lb bodyweight plus the recorded external load. A recorded zero therefore represents 170 lb under the model's total-resistance convention. Hanging Leg Raises use the recorded external load only; zero is valid and no bodyweight offset is added. The baseline reports total resistance and external load separately for Pull-Ups, and reports the recorded external load for Hanging Leg Raises. Cable Lateral Raises, Machine Pec Deck, and Machine Belt Squat are expected to use one weight across working sets in future sessions; historical sessions with variable set weights remain review cases.

### Verification

- Full-suite verification: 49 passing tests, with three upstream deprecation warnings.
- Held-out evaluation: 310 recommendations across the configured routine.
- Actions: 285 maintain, 0 increase, 0 decrease, and 25 review.
- Review outcomes: 20 sessions had variable working weights; 5 lacked eight prior valid sessions.
- The evaluation split unique dates chronologically into 70% train, 15% validation, and 15% test. Sessions on a date remain together; recommendations use only earlier dates.

Evaluation outputs contain personal workout history and remain local under the ignored `experiments/results/` directory. The raw workbook and processed set records are also excluded from Git.

### Interpretation and limits

This baseline is retained as the interpretable behavioral reference established in Part 1. The held-out evaluation checks chronological consistency and recommendation behavior; it does not establish that recommendations improve hypertrophy. Historical data contains actions actually taken, not outcomes for untried actions. The test partition produced no increases or decreases, so held-out evidence about those directions is limited. Review outcomes are intentional safeguards for variable-weight sessions and insufficient history. The workbook does not provide reliable RPE, pain, discomfort, recommendation acceptance, or adherence measures.

The baseline is the project's interpretable progression reference. Part 1 also completed supervised prediction and a separately documented simulation-only RL experiment; neither establishes real-world effectiveness.

## Methods and implementation

### Completed Part 1 scope

LiftRL is an educational research prototype, not a medical product. The rule-based baseline is scoped to the user's 34-exercise routine; full-history exploration and the supervised and RL evaluations use the complete workbook. Historical exercises outside the routine are excluded from routine-specific baseline recommendations. Any recommendation requires human review.

Historical records describe actions that were taken. They do not reveal how a person would have performed under an untried recommendation. Simulation results therefore cannot establish real-world effectiveness.

### Safety principles

These are design principles for any future user-facing system, not inputs currently collected by LiftRL. The research pipeline does not collect pain or injury feedback; its outputs are not validated for live training use.

- Keep recommendations conservative, bounded, and subject to human approval.
- Provide maintain and reduce choices; never train through pain.
- Enforce safety rules independently of any learned policy.
- Do not recommend maximal lifts or automatically increase load after every successful workout.
- Treat discomfort or injury-related feedback as a reason to stop or reduce a recommendation.

The RL reward function and simulator assumptions are documented research choices. The current simulated results do not validate a real-world policy.

### Rule-based baseline logic

The baseline consumes one exercise's chronological working-set sessions. Warm-up sets are excluded. Each session's sets are sorted by `Set_Number` and assessed in order: the rule looks at target-range hits, the number of low sets, and first-to-last repetition decline. With a 9–10 target, 10/10/9 is a progression candidate; a one-rep final decline is allowed. Multiple low sets with a substantial decline are a reduction candidate. Mixed or inconclusive performance maintains the current load.

Changes require repeat evidence across sessions: increases require two recent progression-candidate sessions; decreases require repeated poor sessions. Set sequences with low repetitions but no decline are maintained; reduction requires multiple below-target sets with a decline. A change uses one full configured weight increment and is limited to one increment per session. Exercise-specific targets, expected set counts, and increments live in `experiments/configs/progression_baseline.json`; the default settings are only a fallback. A mismatch in expected working set count, incomplete or inconsistent set data, or within-session variable weight results in a review action. The user confirmed that sessions with variable working weights should remain review cases.

### Offline evaluation

The evaluator filters to the 34 configured current-routine exercises, then splits unique dates chronologically into 70% train, 15% validation, and 15% test partitions, keeping every session and set from a date together. Recommendations for a test date use only earlier dates; all sessions on that date are added to available history after that date's recommendations. This measures rule consistency and history sufficiency, not what the person would have done if they followed a recommendation. The following workout is observational and is not a counterfactual outcome.

### Current data considerations

The source workbook is set-level and may contain extra columns; the loader preserves them. The raw workbook remains unchanged. `current_routine_sets.csv` is a private filtered copy containing only exercises in the current routine. In the refreshed full source, 345 rows record zero load and none are negative: 199 zero-load Pull-Up rows represent no added external load before the configured 170 lb bodyweight offset, while 146 zero-load Hanging Leg Raise rows are external-load-only. The analysis-quality report separates zero, negative, and positive weights rather than conflating zero with invalid values.

### Workout data fields

Each row represents one exercise set. Required fields are `Workout_ID`, `Date`, `Exercise`, `Set_Number`, `Is_Warmup`, `Weight`, and `Reps`. Optional descriptive fields include `Muscle_Group`, `Primary_Muscle`, `Secondary_Muscle`, and other source columns. Dates are parsed as dates; set number, weight, and repetitions are numeric. Warm-up flags are normalized. Validation reports missing, duplicate, inconsistent, or invalid records rather than modifying the source.

The workbook's weights are in pounds. User-confirmed conventions—including cable-stack display values, per-side plate loads, per-dumbbell loads, and added plates—are maintained in the private review settings. Starting resistance values supplied for selected plate-loaded machines and Smith bars are listed in the private review settings and audit output; recorded per-side plate loads are not silently treated as total resistance. Pull-Ups store added external load in the workbook and use 170 lb plus that load for total-resistance features; recommendation outputs report both values. Hanging Leg Raises retain their recorded external load, including valid zeros, with no bodyweight offset. The confirmed external-load increment for both movements is 2.5 lb, with at most one increment per session. The user also wants one working weight across all sets in future sessions for Cable Lateral Raises, Machine Pec Deck, and Machine Belt Squat; historical variable-weight sessions for these remain review cases.

Observed repetitions are completed performance, not intended targets. Exercise targets are user-reviewed configuration values and are capped at 10 reps. Exercise names that appear similar remain separate unless the user explicitly confirms a mapping. The audit and proposed settings are stored under ignored `data/processed/exercise_config_audit/`.

The audit derives weight-step candidates only from adjacent constant-load sessions. These can reflect skipped progression steps rather than equipment increments. They are evidence for review, not proof; the user has reviewed and set an increment for every current-routine exercise. The confirmed global rule allows at most one configured increment per session. New exercises remain unconfigured until their settings are reviewed.

### Current routine and safety limitations

The routine is stored by workout day in the private review settings. The proposal also tracks session counts, working-set patterns, set-by-set repetition distributions, loading conventions, and increment evidence for these exercises only. An eight-session minimum was selected from the exercise-history Q1 as a screening cutoff, not as a guarantee of reliability.

The workbook does not contain reliable RPE, pain, or discomfort feedback. The baseline therefore cannot infer proximity to failure or determine whether a movement is safe for a person. Human approval and independent safety rules remain necessary before any real-world recommendations.

## Supervised ML

Run from the repository root after installing project dependencies:

```bash
python -m pip install -e .
python -m liftrl.evaluation.run_supervised_ml
```

The command defaults to `data/raw/Exercise_History.xlsx`; a missing workbook causes an error rather than a sample fallback. To run a separate smaller-scope demonstration, select `--data data/public/workout_sample.csv` explicitly. The command reads the active exercise configuration and writes local artifacts under `experiments/results/`, including set examples, evaluation report, recommendation audit, and fitted selected pipeline (`selected_supervised_model.joblib`). These artifacts are ignored by Git because they derive from private workout data. The command does not modify the workbook or rule-based baseline.

### Target and examples

Each example predicts the recorded repetitions for one working set in a subsequent exercise session at its known recorded resistance. Examples are emitted only after at least three earlier valid sessions for that exercise. Warm-ups and sessions rejected by the existing session builder are excluded. A set's target-session load, set number, exercise, and muscle group are known at the prediction point; all performance summaries come strictly from earlier sessions. The chronological split is date-based, so all examples on a date stay together.

Features include exercise and muscle group, candidate and previous load, load change and relative change, corresponding-set reps from the previous session, previous-session total and average reps, recent session-average trend, prior session count, previous working-set count, days since prior session, set number, and configured rep range / expected sets. Missing corresponding-set reps remain missing and are imputed inside a pipeline fitted on training data only. Unsupported recovery, fatigue, RPE, pain, and hypertrophy variables are not invented.

### Models and selection

Ridge Regression uses median imputation, missingness indicators, scaling, and one-hot exercise/muscle encoding. Random Forest uses the same inputs and train-fitted preprocessing with a fixed seed and conservative leaf size. Validation MAE selects the model; test data is held out for final reporting. Metrics include MAE, RMSE, example count, per-exercise MAE where at least five test sets exist, and a previous-corresponding-set-reps baseline. The final selected pipeline is refit on train plus validation, never test.

### Recommendation layer

The separate load layer tests the recent median load and one configured increment above/below, subject to configured minimum load and maximum change. It predicts each expected working set separately and accepts only candidates whose predictions all fall within the exercise's configured rep range (capped at 10). It chooses the lowest valid candidate as a conservative tie-break; otherwise it returns review. Insufficient history also returns review. Pull-Ups retain the configured 170 lb bodyweight offset plus recorded external load. Hanging Leg Raises retain their recorded external-load convention and do not add full bodyweight.

Candidate scoring is a decision aid, not a causal estimate of what would happen after changing load. Candidate loads are checked against the exercise-specific development-set load range. The recommendation layer also requires a minimum number of exercise training examples and screens Random Forest tree-to-tree disagreement. This disagreement is a rough uncertainty diagnostic, not a calibrated prediction interval or safety guarantee; unsupported or high-disagreement candidates are sent to review. The one-step candidate rule and conservative tie-break are methodological assumptions, not validated training prescriptions.

### Interpretation and limits

Workout records are observational and predict recorded performance, not muscle growth. We do not know whether historical recommendations were followed; baseline action labels are not used as targets. The data lacks acceptance, RPE/RIR, recovery, pain, and direct hypertrophy outcomes. A recommendation comparison with the rule-based baseline is therefore descriptive, not evidence of superiority. This supervised predictor is not an RL policy.

### Focused value audit and decision

A focused feature ablation uses a small, predeclared set of feature groups on the same chronological split: full features, history-only, history plus load, and full features without candidate-load information. Ridge and Random Forest are each evaluated for every group; persistence is evaluated on the same test examples. These are diagnostic comparisons, not broad hyperparameter tuning. In the corrected full-history run, Random Forest test MAE was 0.383 reps versus 0.165 for persistence; the history-only Random Forest achieved 0.359. Candidate-load information did not improve on the history-only variant in this run.

The supervised target is observed reps at a known, historically selected load. That is useful for predicting performance under familiar conditions, but it does not directly answer the recommendation question of what would happen at an untried load. Candidate recommendations score counterfactual loads with the predictor; the workout log contains no outcomes for those alternatives. Therefore recommendation plausibility can be checked against configured targets, loading conventions, empirical training-load support, change limits, and model disagreement, but recommendation quality cannot be validated as a causal outcome from these data.

**Decision:** retain persistence as the primary predictive reference. Set the supervised model aside as a weak research comparator; do not use it as an independently validated recommendation policy or claim that it adds predictive value over persistence. It may remain in the repository for reproducibility and later comparison. Neither this model nor the rule-based baseline predicts hypertrophy outcomes.

### Final ML phase record

In the corrected full-history evaluation, the chronological split contained 2,823 train examples, 802 validation examples, and 819 test examples. On the test examples, persistence MAE/RMSE was 0.165/0.438 reps, Ridge was 0.459/0.593, and Random Forest was 0.383/0.534. Random Forest history-only reached 0.359 test MAE; adding candidate-load information did not improve that result. Source calendar dates are omitted from this public reference; notebook split tables use shifted dates. No tuning beyond this compact predeclared ablation was performed.

The refreshed rule-based held-out evaluation produced 285 maintains and 25 reviews across 310 sessions, with no increases or decreases. ML candidate actions remain exploratory and unsupported as validated recommendations. Action counts from different evaluation scopes are descriptive only and must not be compared as evidence that either approach is better.

The fitted selected estimator and generated evaluation files remain available locally under `experiments/results/`; rerunning the command defaults to the original local workbook. Explicitly selecting the public sample creates smaller-scope artifacts; full-history artifacts remain private. Treat candidate-load scores as exploratory diagnostics, not validated recommendations. This closes the supervised ML phase as an evaluation and documentation deliverable, with persistence retained as the useful predictive reference and the supervised model kept only as a weak comparator.

## RL architecture and final diagnostic

### Research question and boundary

Can tabular Q-learning learn a reasonable progression strategy **inside an explicitly assumed simulator**, and how does its behavior compare with the rule-based baseline, maintain-only, and random-valid-action policies under the same simulated conditions?

This is not a causal model of training and does not estimate hypertrophy. Historical workout data only records loads actually used; it cannot identify responses to alternate loads. The supervised predictor is not used to generate transitions or rewards because it did not beat persistence and is not validated for counterfactual loads. Baseline recommendations are comparison policies only, never training labels or ground-truth rewards.

### Implemented architecture

Use a small custom Gymnasium-style environment to avoid adding a framework dependency. Keep the following reusable modules separate:

- `src/liftrl/rl/environment.py`: episode initialization from historical valid session snapshots, simulated transitions, rewards, constraints, and termination.
- `src/liftrl/rl/q_learning.py`: tabular state-action values, epsilon-greedy selection, and Q updates.
- `src/liftrl/rl/experiment.py`: matched scenario evaluation for learned Q, existing rule baseline, maintain, and random-valid policies; multiple seeds and simulator sensitivity.
- `src/liftrl/rl/run_experiment.py`: reproducible training/evaluation command and local artifact writer.
- `notebooks/04_rl_training_and_evaluation.ipynb`: research narrative and charts importing the modules above.

### State

Use exercise-specific policies, so exercise identity and fixed exercise configuration are implicit in the table key rather than multiplying state dimensions. The compact discrete state is:

1. Ordered reps from the most recent simulated session, clipped into bins (`below target`, `at lower target`, `middle target`, `at/above upper target`) for each expected set.
2. Recent direction (`down`, `flat`, `up`) comparing recent session-average reps.
3. Consistency (`consistent` or `variable`) from the recent set-rep spread.
4. Repeated-action bucket (`none`, `one`, `two-or-more`) and last-change direction.
5. Position in the historical supported-load interval (`low`, `middle`, `high`) and episode horizon (`early`, `middle`, `late`).

At episode start, initialize from an observed historical exercise session that passes the existing session validation. The state includes no future workout information.

### Actions and constraints

Discrete actions are decrease, maintain, and increase by exactly one configured increment. The environment projects actions through exercise constraints: permitted fractional load change, configured min/max load if present, and an empirical support interval from training history. An action outside these constraints becomes a no-op/review event with a penalty and increments an invalid-action counter. Rep targets are never above 10. Pull-Ups use 170 lb plus recorded external load; Hanging Leg Raises retain recorded external load without a bodyweight offset. For Hanging Leg Raises, the configured fractional-change check permits one configured step when the external load is zero.

### Simulated transitions (assumptions, not observations)

Start from a real historical set-rep vector and load. The next simulated set reps are derived from the previous vector, the action's load delta, configurable load sensitivity (reps changed per one configured increment), optional small zero-mean drift, and independently seeded noise. Round and bound reps to a plausible range. Noise is a configurable assumption, not a calibrated physiological parameter. Load sensitivity and drift are never inferred as causal facts. The diagnostic varied them, including zero sensitivity, before interpreting policy behavior.

This transition is deliberately simple and exposes its assumptions as parameters. The initial implementation uses a documented fixed default noise scale of 0.8 reps, not a calibrated physiological estimate. It does not call the supervised model, claim to simulate physiology, or create purported observed counterfactual data.

### Reward (simulated training-performance proxy)

Per transition, sum set-level target adherence: +1 for a set within its configured target range; −0.5 for each rep below minimum; no extra reward for exceeding maximum. Add +0.25 if all expected working sets are in range and rep spread is at most one. Subtract 0.2 for each load-step change and 0.5 for reversing direction from the previous change. Subtract an escalating capped repeated-maintain cost (0.05, 0.10, 0.15...) to avoid making indefinite maintenance an attractive reward source. Invalid/unsupported action incurs −1 and is not applied. The scales are design assumptions examined in sensitivity analysis. This reward is not hypertrophy, strength gain, adherence, or satisfaction.

### Learning and evaluation

Use tabular Q-learning, epsilon-greedy exploration, configurable learning rate/discount/exploration decay, fixed seeds, finite episodes, and state-action tables saved with all configuration. Evaluate all four policies on the same initial historical snapshots and transition seeds, then repeat over multiple seeds. Report cumulative reward, rep-range adherence, action counts, load changes/oscillation, invalid action frequency, and reward curves. Run a compact sensitivity grid for load sensitivity, noise, and reward weights.

Any learned behavior is conditional on this simulator. Policy comparisons show which policy optimizes this proxy under the selected assumptions; they are not evidence of real-world benefit. The notebook and reports label outputs simulated.

### Focused diagnostic audit (2026-12-09)

The first policy comparison shared one random-number stream between random action selection and environment noise. This meant random action draws changed the random transition sequence, so policies did not receive matched disturbances. The audit separated initial-state, transition-noise, and policy-action random streams. It also fixed Q-learning bootstrapping so the next-state value is maximized only across valid actions. The state now includes load-support position and remaining-horizon bins.

The corrected matched run trained 34 exercise-specific agents (500 episodes each) and evaluated five seeds per exercise (170 episodes per policy). Mean simulated cumulative reward: maintain-only 22.54, rule baseline 22.39, Q-learning 19.86, random valid actions 16.36. Mean target-range set rate: 0.654, 0.661, 0.590, and 0.579 respectively. Mean load changes per episode: 0, 0.22, 6.86, and 8.09. Q differs from random and changes load less often, but trails maintain and rule baseline in reward and target-range rate.

Q-values were updated, but this is not evidence of convergence. Across exercises, training averaged about 2,190 visited states (range 630–3,089), 3,048 visited state-action pairs (range 621–4,086), and 8,000 updates over 500 episodes. There were about 3,015 exploratory versus 4,985 exploitative choices per agent; epsilon ended at 0.082. The large number of bins relative to visits makes table coverage sparse. This records exploration decay and an increase in greedy action selection, not convergence. See the diagnostic plots for per-episode values and coverage.

Reward decomposition shows per-set target performance is the dominant positive term (about 20–25 points per episode); change and reversal costs are smaller. Repeated maintenance has only a small capped cost, so the objective is strongly short-horizon and does not strongly discourage maintaining indefinitely. Frequent changes are penalized directly, not rewarded; random changes loads more frequently than Q. The central reward concern is the scale and short-horizon emphasis on rep-range outcomes.

The notebook varies assumed load response (0, 0.5, 1 rep per configured step), drift (-0.1, 0, +0.1 reps/session), noise (0, 0.8, 1.5 reps), and reward costs. In the compact sensitivity runs, maintain/rule usually remained competitive; outcomes changed materially under zero or high noise and altered drift/reward costs. Q did not consistently rank first across assumptions. The default noise is an assumption, not an empirically calibrated effect. These simulated results are conditional on the transition and reward definitions, and can shift as those assumptions change.

**Assessment:** Q-learning produced nonzero values and behavior distinct from random, but current evidence shows no advantage over maintain or the rule policy. It is not converged or validated. Retain it as a simulation research prototype only. No result supports real-world workout recommendations or hypertrophy claims.
