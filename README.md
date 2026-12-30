# OpenMC Gd-160 irradiation models

Open [GeometryLab.ipynb](geometry_lab/GeometryLab.ipynb) to compare Tb-161 production in a packed bed, shelves, quartz washers and annular powder rings. The [setup guide](geometry_lab/README.md) explains how to add designs and run OpenMC.

1. Clone the project or extract the full GitHub ZIP. Keep `geometry_lab` and `HeliumBenchmark` together.
2. Leave `RUN_NEW = False` and run the notebook to explore the 36 saved cases.
3. To run transport, configure OpenMC 0.15.3 and the ENDF/B-VII.1 data, then set `RUN_NEW = True`. The notebook checks the helium field and runs a matched packed bed before comparing inserts.

[HeliumBenchmark](HeliumBenchmark/) contains the calculation modules, the portable H5/3 calibration and the tables the notebook reads. Nuclear data, raw simulation outputs and report builds stay local.

[BabyTest.ipynb](BabyRun1/BabyTest.ipynb) is the earlier single-target model.
