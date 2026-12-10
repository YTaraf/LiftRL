# Public workout sample

`workout_sample.csv` is a limited subset of real workout-set records selected for LiftRL's public research workflows. It contains the latest available sessions for the 34 configured routine exercises (12 each where available; Machine Belt Squat has 10), expanded to whole workouts so all sets and co-occurring exercise rows from selected workouts stay together. The resulting file contains 1,221 rows from 61 of the source's 305 workouts, about 20% of the source rows, with 36 exercise names represented.

The source workbook is not included. Public workout IDs are remapped to an integer range disjoint from the source IDs, and all dates receive one fixed shift so exact calendar dates are not disclosed while ordering and intervals are retained. The 11-column schema and set values are retained. The sample may still contain personal workout behavior; it is shared intentionally as a limited sample, not anonymized clinical data.

Full-data experiment results in prior technical notes refer to the owner's private workbook. Results reproduced from this sample can differ, and notebooks should label which dataset they use. The public sample supports analysis and demonstration; reduced history may make some exercise-level evaluations small or produce review cases.
