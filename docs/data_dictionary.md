# Data dictionary

Each row is expected to represent one exercise set. The original input should be retained unchanged; validation and preprocessing outputs belong in separate files.

| Column | Expected meaning | Notes |
| --- | --- | --- |
| `Workout_ID` | Identifier shared by rows in one workout session | A workout ID should map consistently to a date. |
| `Date` | Workout date | ISO format: `YYYY-MM-DD`. |
| `Muscle_Group` | Workout category or routine day | Examples include Upper, Lower, or Arms. |
| `Primary_Muscle` | Main muscle targeted | Standardize labels only through documented transformations. |
| `Secondary_Muscle` | Additional muscles targeted | Separate multiple values consistently with semicolons. |
| `Exercise` | Exercise name | Use standardized names where appropriate. |
| `Set_Number` | Set index within an exercise | Validate numbering and duplicates. |
| `Is_Warmup` | Whether the set is a warm-up | Preserve this distinction in analysis. |
| `Weight` | Load used | Use one consistent unit and document it. |
| `Reps` | Completed repetitions | Validate as a numeric count. |

The validator should identify missing values, duplicates, inconsistent workout ID/date mappings, unusual set numbering, and invalid weight or repetition values. It must report issues rather than silently discard records. No personal records should appear in public documentation, logs, or examples; use synthetic data instead.
