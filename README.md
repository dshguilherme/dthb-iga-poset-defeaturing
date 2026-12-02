# Certified Poset-Space Defeaturing (D-THB)

Companion public repository for:

> **Certified Poset-Space Defeaturing and Non-Bleeding Adaptive Restoration for Diversified Hierarchical Splines**  
> Guilherme Henrique da Silva, Arcanjo Lenzi  
> Department of Mechanical Engineering, Universidade Federal de Santa Catarina (UFSC)

## Requirements

- Python >= 3.10
- `numpy`, `scipy`, `matplotlib`, `pytest`

## Quick Verification & Reproduction

```bash
# 1. Run unit tests
pytest -q

# 2. Reproduce 2D and 3D poset-defeaturing studies (writes results/poc_defeaturing*.json)
python3 sim/poc_defeaturing.py
python3 sim/poc_defeaturing_3d.py

# 3. Regenerate manuscript figures (writes paper5_defeaturing/figs/*.pdf)
python3 sim/make_paper5_figs.py
python3 sim/make_paper5_3d_figs.py
```

## Key Archived Outputs

- `results/poc_defeaturing.json`: 2D multilevel commutativity (`L=1` PoU error `4.44e-16`), pure-defeaturing effectivity (`I_eff in [1.71, 4.57]`), joint Doerfler adaptive restoration (`59.3%` vector-DOF savings, `0` bleeding vertices onto Plate B), and `h`-uniform positive-pruning continuation (`I_eff in [3.32, 4.25]`).
- `results/poc_defeaturing_3d.json`: 3D slit guard (`R_0 = 3.50`, `R_1 = 3.25`), commuting operators (`PoU = 2.22e-16`), and 3D stacked-slab joint restoration (`70.0%` vector-DOF savings, `0` bleeding vertices onto Slab B).
