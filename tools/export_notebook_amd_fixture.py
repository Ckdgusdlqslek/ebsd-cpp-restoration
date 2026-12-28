# 노트북 셀에 붙여넣어 실행합니다. 노트북 자체의 함수로 기준값을 만듭니다.
# 필요: calc_amd_masked, (선택) compute_amd_batch 가 이미 정의되어 있어야 합니다.
import json
import numpy as np

SPECS = [
    ("small_4x5", 4, 5, 0.5),
    ("block_16x16", 16, 16, 0.3),
    ("sparse_32x24", 32, 24, 0.05),
    ("dense_24x24", 24, 24, 0.9),
]

rng = np.random.default_rng(2026)
cases = []

for name, H, W, frac in SPECS:
    gt = rng.random((H, W, 3))
    pred = rng.random((H, W, 3))
    # 경계값(0, 1)과 완전히 같은 방위가 포함되도록 일부 픽셀을 고정
    pred[0, 0] = [0.0, 0.0, 0.0]
    gt[0, 0] = [0.0, 0.0, 0.0]
    pred[0, 1] = [1.0, 1.0, 1.0]
    gt[0, 1] = [0.0, 1.0, 0.5]
    mask = (rng.random((H, W)) < frac).astype(np.uint8)
    mask[0, 0] = 1
    mask[0, 1] = 1

    amd = float(calc_amd_masked(pred, gt, mask.astype(np.float32)))

    try:
        import torch
        p = torch.from_numpy(pred.transpose(2, 0, 1)[None].copy())
        g = torch.from_numpy(gt.transpose(2, 0, 1)[None].copy())
        m = torch.from_numpy(mask[None, None].astype(np.float32))
        batch = float(compute_amd_batch(p, g, m)[0])
        print(f"{name}: calc_amd_masked={amd:.12f}  compute_amd_batch={batch:.9f}")
    except NameError:
        print(f"{name}: calc_amd_masked={amd:.12f}")

    cases.append(
        {
            "name": name,
            "rows": H,
            "cols": W,
            "pred": pred.reshape(-1, 3).tolist(),
            "reference": gt.reshape(-1, 3).tolist(),
            "mask": mask.reshape(-1).tolist(),
            "amd_notebook_rad": amd,
            "evaluated_pixels": int(mask.sum()),
        }
    )

fixture = {
    "source": "submit_code.ipynb: calc_amd_masked",
    "note": "Normalized Bunge Euler (phi1/2pi, Phi/pi, phi2/2pi); "
            "mask 1 = evaluated; no symmetry reduction.",
    "cases": cases,
}

with open("notebook_amd_fixture.json", "w") as f:
    json.dump(fixture, f)
print("saved notebook_amd_fixture.json")
