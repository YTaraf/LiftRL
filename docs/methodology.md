# Methodology

## Scope

LiftRL is an educational experiment, not a medical product. The current milestone focuses on a conservative, explainable rule-based baseline for the user's current workout routine. Historical exercises outside that routine remain in the original workbook but are excluded from the routine-only audit and proposal. Recommendations require human review.

Historical records describe actions that were taken. They do not reveal how a person would have performed under an untried recommendation. Simulation results therefore cannot establish real-world effectiveness.

## Safety principles

- Keep recommendations conservative, bounded, and subject to human approval.
- Provide maintain and reduce choices; never train through pain.
- Enforce safety rules independently of any learned policy.
- Do not recommend maximal lifts or automatically increase load after every successful workout.
- Treat discomfort or injury-related feedback as a reason to stop or reduce a recommendation.

The RL reward function and simulator assumptions are outside the current scope and must be justified before any future use.

## Rule-based baseline

The baseline consumes one exercise's chronological working-set sessions. Warm-up sets are excluded. Each session's sets are sorted by `Set_Number` and assessed in order: the rule looks at target-range hits, the number of low sets, and first-to-last repetition decline. With a 9–10 target, 10/10/9 is a progression candidate; a one-rep final decline is allowed. Multiple low sets with a substantial decline are a reduction candidate. Mixed or inconclusive performance maintains the current load.

Changes require repeat evidence across sessions: increases require two recent progression-candidate sessions; decreases require repeated poor sessions. Set sequences with low repetitions but no decline are maintained; reduction requires multiple below-target sets with a decline. A change uses one full configured weight increment and is limited to one increment per session. Exercise-specific targets, expected set counts, and increments live in `experiments/configs/progression_baseline.json`; the default settings are only a fallback. A mismatch in expected working set count, incomplete or inconsistent set data, or within-session variable weight results in a review action. The user confirmed that sessions with variable working weights should remain review cases.

## Offline evaluation

The evaluator filters to the 34 configured current-routine exercises, then splits unique dates chronologically into 70% train, 15% validation, and 15% test partitions, keeping every session and set from a date together. Recommendations for a test date use only earlier dates; all sessions on that date are added to available history after that date's recommendations. This measures rule consistency and history sufficiency, not what the person would have done if they followed a recommendation. The following workout is observational and is not a counterfactual outcome.

## Current data considerations

The source workbook is set-level and may contain extra columns; the loader preserves them. The raw workbook remains unchanged. `current_routine_sets.csv` is a private filtered copy containing only exercises in the current routine.

## Workout data fields

Each row represents one exercise set. Required fields are `Workout_ID`, `Date`, `Exercise`, `Set_Number`, `Is_Warmup`, `Weight`, and `Reps`. Optional descriptive fields include `Muscle_Group`, `Primary_Muscle`, `Secondary_Muscle`, and other source columns. Dates are parsed as dates; set number, weight, and repetitions are numeric. Warm-up flags are normalized. Validation reports missing, duplicate, inconsistent, or invalid records rather than modifying the source.

The workbook's weights are in pounds. User-confirmed conventions—including cable-stack display values, per-side plate loads, per-dumbbell loads, and added plates—are maintained in the private review settings. Some machine starting resistances remain unknown. For Pull-Ups and Hanging Leg Raises, the confirmed bodyweight is 170 lb and the workbook's `Weight` field is external load. The algorithm converts that to total resistance (170 lb + external load), so a recorded zero means 170 lb total resistance. Recommendations report both total resistance and the external-load equivalent. The confirmed external-load increment for both movements is 2.5 lb, with at most one increment per session. The user also wants one working weight across all sets in future sessions for Cable Lateral Raises, Machine Pec Deck, and Machine Belt Squat; historical variable-weight sessions for these remain review cases.

Observed repetitions are completed performance, not intended targets. Exercise targets are user-reviewed configuration values and are capped at 10 reps. Exercise names that appear similar remain separate unless the user explicitly confirms a mapping. The audit and proposed settings are stored under ignored `data/processed/exercise_config_audit/`.

The audit derives weight-step candidates only from adjacent constant-load sessions. These can reflect skipped progression steps rather than equipment increments. They are evidence for review, not proof; the user has reviewed and set an increment for every current-routine exercise. The confirmed global rule allows at most one configured increment per session. New exercises remain unconfigured until their settings are reviewed.

## Current routine and safety limitations

The routine is stored by workout day in the private review settings. The proposal also tracks session counts, working-set patterns, set-by-set repetition distributions, loading conventions, and increment evidence for these exercises only. An eight-session minimum was selected from the exercise-history Q1 as a screening cutoff, not as a guarantee of reliability.

The workbook does not contain reliable RPE, pain, or discomfort feedback. The baseline therefore cannot infer proximity to failure or determine whether a movement is safe for a person. Human approval and independent safety rules remain necessary before any real-world recommendations.
