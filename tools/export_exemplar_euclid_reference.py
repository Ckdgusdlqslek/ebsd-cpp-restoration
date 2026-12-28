# 노트북(GPU 정제 Cell 23/24 실행 후)에서 실행하는 셀입니다.
# exemplar_euclid_fixture.json 을 같은 폴더에 올린 뒤 실행하세요.
# 노트북의 exemplar_patch_matching_torch(sequential_rows=False)로 기준 출력을 만듭니다.
import json
import numpy as np

with open("exemplar_euclid_fixture.json") as f:
    fixture = json.load(f)

for case in fixture["cases"]:
    H, W = case["rows"], case["cols"]
    pred = np.array(case["prediction"], dtype=np.float32).reshape(H, W, 3)
    hole = np.array(case["mask"], dtype=np.float32).reshape(H, W)
    out = exemplar_patch_matching_torch(
        pred, 1.0 - hole, case["patch"], case["radius"], sequential_rows=False
    )
    case["reference_output"] = np.asarray(out, dtype=np.float64).reshape(-1, 3).tolist()

fixture["source"] = "notebook exemplar_patch_matching_torch(sequential_rows=False), float32"
fixture["note"] = "Reference output produced by the notebook function on the same inputs."
fixture["tolerance"] = 1e-6

with open("exemplar_euclid_fixture_notebook.json", "w") as f:
    json.dump(fixture, f)
print("saved exemplar_euclid_fixture_notebook.json")
