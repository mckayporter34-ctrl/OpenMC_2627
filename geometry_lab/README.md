# Tb-161 geometry lab

Open [GeometryLab.ipynb](GeometryLab.ipynb) to compare Gd₂O₃ powder arrangements in the H5/3 quartz capsule. Clone the repository or extract the full GitHub ZIP before opening the notebook. Keep the sibling `HeliumBenchmark` folder in place. It supplies the transport code, calibration and saved results.

## First run

1. Open the notebook in JupyterLab or VS Code. Select a Python kernel with the packages below.
2. Leave `RUN_NEW = False` and choose **Run All**. The notebook displays the saved helium check, the 100 mg packed bed and three inserts. This mode reads files locally and launches no transport.
3. To run your own case, configure OpenMC, set `RUN_NEW = True` in section 1 and edit `my_design` and `new_tests` in section 2. Run sections 1–6 in order.
4. Review the cross-section drawing before running section 3. It creates a fresh run directory and scores a helium blank. Section 4 runs the bed after all four flux checks pass. Section 5 runs the selected inserts. Section 6 saves the comparison and plots.
5. To start a separate test with a new blank and bed, change the design and rerun sections 2–6. If you changed the common settings, start at section 1. To share one blank and bed among several tests, put all their objects in `new_tests`.

The two run modes stay separate. In saved mode the notebook always selects the three original inserts. Editing `my_design` affects new runs only.

## Set up a computer

For saved results only, use Python 3.11 with JupyterLab, NumPy, pandas, Jinja2 and Matplotlib 3.8 or later. To run OpenMC, use the group's configured OpenMC 0.15.3 environment or create one from the supplied [environment.yml](environment.yml). Run these commands from the folder containing the notebook.

```sh
conda env create -f environment.yml
conda activate tb161-lab
python -m ipykernel install --user --name tb161-lab --display-name "Python (Tb-161 lab)"
```

For an existing environment, activate it and run only the kernel registration command. This gives the current Python interpreter its own menu entry. Install any missing notebook packages in that environment.

**Nuclear data are separate.** Use the group's continuous-energy ENDF/B-VII.1 HDF5 library, including bound hydrogen in water, and its `chain_endfb71_sfr.xml`. Keep the HDF5 files in the paths referenced by the cross-section index. If the environment does not set the variables already, substitute the actual absolute paths below before starting Jupyter.

```sh
export OPENMC_CROSS_SECTIONS="/path/to/endfb-vii.1-hdf5/cross_sections.xml"
export OPENMC_CHAIN_FILE="/path/to/chain_endfb71_sfr.xml"
python -c "import openmc, sys; print(sys.executable, openmc.__version__, openmc.config)"
python -m jupyterlab GeometryLab.ipynb
```

Choose **Python (Tb-161 lab)**. In VS Code, select that interpreter and ensure the kernel inherits both variables. You can also set them with `os.environ` in an extra notebook cell before section 3. Every transport job runs in a separate process using the kernel's Python.

## Define a test

All four original designs and every new insert use the same [Geometry class](experiment.py). Paste a block like this into section 2. Leave the bed out of `new_tests` because section 4 supplies it.

```python
three_rings = Geometry("three_rings", layers=3, inner_mm=1.0, gap_mm=1.5)
two_shelves = Geometry("two_shelves", layers=2, gap_mm=3.0)
new_tests = [three_rings, two_shelves, washers]
```

| Input | Meaning | Default |
| --- | --- | --- |
| `name` | Unique folder name. Start with a lowercase letter and use lowercase letters, numbers, underscores or hyphens. | Required |
| `layers` | Equal-mass powder layers | 1 |
| `outer_mm`, `inner_mm` | Powder radii. A positive inner radius produces a helium bore. | 2.5, 0 |
| `gap_mm` | Clear helium between each powder top and the next support. With spacers it also sets top headspace. | 2.0 |
| `support_mm` | Quartz thickness under each layer. Zero omits supports. | 0.10 |
| `spacers` | Extend disks to the cavity wall and add quartz around each layer and its headspace. | False |
| `offset_mm` | Shift the center of the active stack vertically. Positive points upward. | 0 |

The interface handles coaxial stacks of equal cylindrical or annular layers. Each layer has volume equal to the oxide mass divided by the bulk density and layer count. Dividing by the annular area gives its thickness. The notebook checks every powder and quartz region against the 3 mm cavity radius and ±10 mm end planes. For non-axisymmetric shapes or unequal powder volumes, the section generator and initial inventory allocation would need changes.

| Built-in object | Powder and quartz arrangement |
| --- | --- |
| `bed` | One solid layer with a support disk. Four axial scoring slices share the continuous bed. |
| `shelves` | Four solid layers on 2.5 mm radius disks. |
| `washers` | Four solid powder layers, each surrounded by a 0.5 mm quartz spacer with 2 mm helium headspace. |
| `rings` | Four annular layers on matching annular supports with a 1.25 mm bore radius. |

**Example.** In the [100 mg three-ring test](example/comparison.csv), the packed bed gave 13.013 ± 0.541 GBq after cooling and the three rings gave 14.681 ± 0.693 GBq. The paired gain was 12.82% with a 95% interval of 3.38% to 22.26%. The interval extends below the 10% target. This run alone cannot establish a gain above that threshold. See the [geometry](example/geometry.png), [plot](example/comparison.png), [settings](example/settings.json), [design](example/design.json) and [blank](example/helium.csv).

## Common controls and saved cases

- `mass_mg` is oxide mass. Saved `reference` and `reduced` cases cover 25, 50, 100 and 200 mg. Saved `enrichment97` cases cover 100 mg. Each combination has all four geometries, giving 36 cases. New transport accepts other positive masses that fit.
- `reference` uses 98.2 wt% Gd-160 in Gd. `reduced` removes 90% of Gd-155 and Gd-157 and transfers that fraction to Gd-158. `enrichment97` moves one percentage point from Gd-160 to Gd-158. Oxygen follows Gd₂O₃ stoichiometry.
- `density=2.0` g/cm³ and `radial=2` equal-area radial zones reproduce the main study. All original designs have eight powder zones. New stacks use one axial slice per physical layer, except single layers, which have four slices.
- `threads` sets the OpenMC CPU count. With 20 batches per interval, `initial=10000` and `particles=250` give 755,000 histories per loaded design. Intervals 2–16 use 250 particles per batch and 17–48 use 750. Increasing both counts improves sampling at a cost in runtime.
- `seed=None` selects the archived first seeds of 240001, 241001, 242001 and 243001 in order of increasing mass. Other masses default to 244001. A repeat needs a fresh block of 48 consecutive seeds. Set `seed=300001`, for example, and keep it common to the bed and inserts. `helium_seed` controls the independent blank.
- Section 7 also loads 48 previous controls and repeats and the two earlier irradiation benchmarks. The latter have different exposure times. Each geometry gain uses the bed from the same experiment.

## What the calculations mean

**Helium.** The original calibration used four basis spectra and a nonnegative fit to the H5/3 fluxes from [Skálová et al., Table 8](https://doi.org/10.3390/ph19040619). The notebook repeats the mixed-source validation with the [saved weights](../HeliumBenchmark/inputs/helium_fit.json), 50 batches of 20,000 particles and no powder. The standard support stays in the blank. The reference tally is in water outside the capsule. Flux equals track length per source neutron times source strength divided by scoring volume.

| Band | Energy range | Target (n/cm²/s) |
| --- | --- | ---: |
| Thermal | 0–0.5 eV | 7.03 × 10¹³ |
| Epithermal | 0.5 eV–100 keV | 3.83 × 10¹³ |
| Fast | 100 keV–20 MeV | 3.02 × 10¹³ |
| High-energy part of fast | 1–20 MeV | 1.44 × 10¹³ |

The fourth band overlaps the third. Each absolute relative error must be within 2% by default. This tests reproduction of the fitted field. It cannot independently validate the original spectral assumptions. If a row fails, check the library, source and version and increase `helium_particles` to assess sampling error. Start again at section 1.

**Loaded targets.** The calculation uses a 293 K capsule with 0.5 mm quartz walls and end caps, a 10 cm water boundary, a 1.5 cm inward source and 6.24178 × 10¹⁴ n/s. It holds this source fixed across inserts, with no power adjustment or recovery correction. The transport engine scores reaction rates per zone. It solves the existing reaction and decay network by matrix exponential and updates each zone for 16 intervals in each of 0–24, 24–96 and 96–168 h. Cooling retains Gd-161 precursor ingrowth. Gd-161 and Tb-161 have decay only in this chain. The frozen calculation holds the first interval's coefficients throughout irradiation.

**Results.** Conversion counts surviving Tb-161 atoms per initial Gd-160 atom. Cumulative captures count all Gd-160 captures. Activity equals decay constant times surviving atoms. Gain is 100 times the activity ratio to the matched bed minus 100. Conditional standard errors retain matched-batch covariance. The approximate 95% intervals exclude field, nuclear-data, packing and model uncertainty. Check capture RSEs against the study goals of 1% overall and 5% per region. The original screening runs often exceed these goals.

## Files to share and how to resume

Section 3 prints a unique folder under `runs/`. Budget roughly 22 MB for the blank and 26 MB per loaded case at the default mesh. Share the following small outputs for a group review.

| File | Contents |
| --- | --- |
| `settings.json`, `helium/flux.csv`, `helium/check.json` | Settings, flux errors, pass flags and input hashes |
| `comparison.csv`, `comparison.png`, `geometry.png` | All selected cases, paired gains, time curves and axial drawings |
| Each case's `design.json`, `sections.csv`, `cases.csv` | Reproducible geometry, dimensions, mass, seeds and histories |
| `metrics.csv`, `intervals.csv`, `inventory.csv`, `spatial.csv` | Activity, conversion, energy-group scores, isotope inventories and regional errors |
| Insert `gains.csv` | Paired frozen and updated gains and intervals at both times |

Keep the full folder for auditing or adding another case. Each design has an initial `model.xml`, a summary and a `raw/` folder with 48 statepoints, `scores.npz` and `run.json`. The driver installs the requested assay and each updated composition in memory. Use the run record and statepoints for the actual sequence.

To add an insert after restarting the kernel, run the imports in section 1 and use the following in a new cell. Replace the folder with the path printed by your run. Completed matching designs in that folder are reused. A changed or interrupted design needs a fresh name or a new experiment.

```python
run = Experiment.open(lab / "runs" / "your_run_folder")
settings = run.settings
trial = Geometry("two_shelves", layers=2, gap_mm=3.0)
run.simulate(trial)
metrics, history = views.results(settings, [bed, trial], run)
views.activities(metrics)
views.gains(metrics)
```

The notebook uses [experiment.py](experiment.py) for inputs, [runner.py](runner.py) for isolated jobs and [views.py](views.py) for plots. The original [transport](../HeliumBenchmark/matrix_transport.py), [analysis](../HeliumBenchmark/matrix_analysis.py) and [helium](../HeliumBenchmark/he_h53_benchmark.py) routines supply the physics. Run `python -m unittest -v test_lab` in the notebook folder to check the saved geometry, comparisons and execution order without neutron transport.
