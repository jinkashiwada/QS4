# QS4 v2.0.0: changes from v1.0

Version 2.0.0 keeps the v1.0 files listed below at their original paths, replaces the README and the two animations, and adds the files marked Add. The v1.0 state of the repository is available at the `v1.0` tag.

| Action | Path |
| --- | --- |
| Retain | `01_Step1_StabilizeVideo.py` |
| Retain | `02-1_Step2_GCPCollector.py` |
| Retain | `02-2_Step2_CalcHomography.py` |
| Retain | `02-3_Step2_ApplyHomography.py` |
| Retain | `02-4_Step2_FramesToVideo.py` |
| Retain | `03_Step3_OpticalFlow.py` |
| Retain | `GCPdata.csv`, `Sample.mp4` |
| Replace | `demo.gif`, `demo2.gif` (made again with v2.0 in the standard setup, AKAZE and model M1, in the same layout; the v1.0 files remain at the v1.0 tag) |
| Retain | `LICENSE` (MIT) |
| Replace | `README.md` (v2.0 quick start and citations plus the original workflow and article citation) |
| Add | `MANIFEST.md`, `CITATION.cff`, `pyproject.toml` |
| Add | `qs4/{__init__,__main__,matching,estimate,models,masks,quality,render,compare}.py` |
| Add | `docs/{method,to_icus,models_and_licenses}.md` |
| Add | `tests/{test_models,check_street}.py` |

Model weights, source videos, generated clips and the paper's image-derived correspondence pools are not part of this repository.
