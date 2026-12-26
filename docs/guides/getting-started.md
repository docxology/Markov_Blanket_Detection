# Getting started

DMBD is a Python and PyTorch package that estimates Markov blankets from numerical data. A blanket is a target variable's parents, children, and the other parents of its children. DMBD also estimates how blankets extend across time lags. The repository includes synthetic test fix

## Run the local checks

```bash
python -m pytest -q
```

Inspect [../verification.md](../verification.md) for what each check proves and
[../repository-standard.md](../repository-standard.md) for the repository
contract.
