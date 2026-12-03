# LiftRL

LiftRL is an educational project exploring personalized strength-training progression with historical workout data, transparent baselines, and (if justified) a simple reinforcement-learning approach. It is not a medical application or a replacement for professional training guidance.

## Project status

The repository scaffold is in place. Work will proceed from data handling and exploratory analysis toward baselines and simulation; an RL agent is not part of this initial scaffold.

## Repository layout

```text
data/                 Private raw and processed data; synthetic examples belong in data/sample/
docs/                 Methodology and data documentation
notebooks/            Exploration and preprocessing notebooks
src/liftrl/           Reusable project code
  data/               Loading, validation, and preprocessing
  features/           Reusable feature generation
  environment/        Training simulation
  models/             Baseline and learning policies
  evaluation/         Evaluation utilities
  utils/              Small shared utilities
experiments/          Configuration and local experiment outputs
tests/                Automated tests using synthetic data
reports/              Final write-up and generated figures
```

## Data privacy

Never commit personal workout data, screenshots, or identifiable records. Keep original data under `data/raw/`, processed personal data under `data/processed/`, and use synthetic data for examples and tests. The raw source is preserved; validation and preprocessing should report issues and write separate outputs.

## Development

Python 3.10 or newer is the intended runtime. Install the package in editable mode when implementation and dependencies are added:

```bash
python -m pip install -e .
```

See [the methodology](docs/methodology.md) for the staged plan and [the data dictionary](docs/data_dictionary.md) for the expected workout schema.
