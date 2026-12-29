# Test data

Fixtures used by the Python/C++ comparison tests. All reference values come
from the notebook's own functions unless noted.

| File | Content |
|---|---|
| `notebook_amd_fixture.json` | 4 synthetic normalized Bunge Euler maps (seed 2026), masks, and masked AMD values computed with the notebook's `calc_amd_masked` |
| `chordal_mean_fixture.json` | 9 synthetic cases for the chordal mean |
| `rotation_to_euler_fixture.json` | 112 synthetic cases (generic, gimbal-lock, endpoint and noisy inputs) at eps = 0.02 and 1e-6 |
| `tta_fusion_fixture.json` | 5 synthetic cases, K = 1 to 4, 194 hole pixels |
| `exemplar_fixture.json` | 6 synthetic cases for the paper's misorientation rule (Cell 13 CPU function), 145 refined pixels |
| `exemplar_euclid_fixture.json` | 6 synthetic cases for the GPU rule (Cell 23 source run on a NumPy stand-in for torch), 190 refined pixels |
| `rotation_space_ns_fixture.json` | 14 synthetic cases for NS inpainting in rotation space, computed on OpenCV 4.11.0 |
| `ours_network_fixture.json` | One 64x64 example: the five-channel network input and the PyTorch output of the trained model |
| `ours_pipeline_fixture.json` | Fixture A: a 128x128 crop of a real test map (hole of two squares and a line, 687 pixels), with the notebook's result after TTA fusion and after exemplar refinement (GPU rule) |
| `ours_pipeline_fixture_b.json` | Fixture B: another real test map, a hole of two circles, a thick line and a rectangle touching the top border (809 pixels) |

The two pipeline fixtures are made by `tools/pipeline_fixture_maker.ipynb` in
Colab (set `CASE` to 'A' or 'B'). They need the trained checkpoint and the
official test files; the other fixtures need no data files.
