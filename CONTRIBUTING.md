# Contributing to NeuroSymphony

Thank you for your interest in contributing to **NeuroSymphony**!

## Tech Stack

- Python 3.11 / 3.12 computational neuroscience and closed-loop DBS simulation library

## Getting Started

1. Fork the repository and create a topic branch from the default branch:
   ```bash
   git checkout -b feat/your-feature
   ```
2. Set up your local development environment:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```
3. Run verification before opening a pull request:
   ```bash
   pytest
   ```

## Guidelines

- Include reproducible seeds and parameter references when modifying biophysical models or closed-loop controllers.
- Keep pull requests focused on a single logical change.
- Follow existing formatting and lint conventions in the repository.
- Add or update tests whenever you fix a bug or introduce new behavior.
