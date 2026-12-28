# microgravity-U02 figure code

Code accompanying **“What can ECS measurements constrain about NVC under microgravity? Mapping identifiability, testability, and time scales”** (Mathematical Biosciences submission).

This repository contains **only the computation and plotting code for the figures**. The frozen figure data and the manuscript files are kept in the manuscript project and are not duplicated here. The plotting code expects the manuscript data tree (`data/fig1`, `data/fig2`, `data/fig3`, `data/fig4`, `data/figS1`) to be present at the repository root if the figures are to be regenerated from the frozen tables.

## Layout

```
plot/
  make_figures.py        # shared Times New Roman/STIX style and all five figure functions
  fig1.py ... figS1.py   # one direct entry point per figure
compute/
  02_mapping/            # response curves, Luo input constraints, mapping fits,
                         # identifiability/profile/Sobol outputs used by Fig. 1 and Fig. S1
  05_timescales/         # exposure/recovery trajectories and NVC outputs used by Fig. 2–4
model/
  ecs_data.py, ecs_model.py, ecs_model_ec.py, nvc_core.py, nvc_core_ec.py
requirements.txt
```

## Plotting

From the repository root:

```bash
python3 plot/fig1.py
python3 plot/fig2.py
python3 plot/fig3.py
python3 plot/fig4.py
python3 plot/figS1.py
# or all five:
python3 plot/make_figures.py
```

The English text in the figures is set in Times New Roman; mathematical symbols use STIX. Outputs are written under `figures/`.

## Recomputing the figure source tables

The calculation code is the frozen analysis path behind the figure source tables. The order is:

```bash
cd compute/02_mapping
python3 01_precompute_response_curves.py --jobs 12
python3 02_input_constraints.py
python3 03_fit_identifiability.py
python3 05_sobol_mapping.py

cd ../05_timescales
python3 01_build_trajectories.py
python3 02_run_nvc.py
```

The mapping scripts write `CSV/`; the time-scale scripts write `results/`. These tables can then be copied into `data/fig1` … `data/figS1` using the mapping documented in the manuscript project.

## Notes

- The model code in `model/` is the 26-state SMC-Kir implementation and the 27-state EC-SMC sensitivity used in the paper. The 26-state model is primary.
- The scripts use the original analysis assumptions documented in the manuscript (5-percentage-point working noise, analysis priors, single primary endpoint at 7 days, and group-level inputs).
- No data are included in this code-only archive. The frozen data used for the submitted figures are in the manuscript project's `data/fig1` … `data/figS1` directories.
