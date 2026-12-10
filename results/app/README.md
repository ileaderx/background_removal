# Results of the app models

Evaluation of the models in `weights/app` (README, "Models for the app"). The candidates were
exported to `runs/export/` and evaluated there; the files in `weights/app` are byte-identical
exports of the chosen checkpoints (same SHA-256):

| Name in the result files | Checkpoint | Shipped as |
|---|---|---|
| `runs/export/shadow_sched.onnx` | `runs/app_shadow_lite_L/final.pt` (schedule finished, 6,500 it) | – |
| `runs/export/shadow_phone.onnx` | `runs/app_shadow_lite_L_phone/final.pt` (+ 2,500 it phone fine-tune) | `weights/app/shadow_lite_L.onnx` |
| `runs/export/matte_sched.onnx` | `runs/app_matte_lite_L/final.pt` (schedule finished, 12,000 it) | `weights/app/matte_lite_L.onnx` |
| `weights/*.onnx` | the two-hour models of the paper | `weights/` (unchanged) |

| File | Content |
|---|---|
| `onnx_shadow_{sched,phone}.json` | ISTD, 256×256 protocol and 640×480 (`scripts/evaluate_onnx.py`) |
| `onnx_matte_sched.json` | DUTS-TE, 5,019 images, input 256 (`scripts/evaluate_onnx.py`) |
| `robust_shadow_{paper,sched,phone}.json` | ISTD at 640×480, unchanged and after five phone-like changes (`scripts/robustness.py`) |
| `robust_shadow_phone_flip.json` | the same with mirror averaging: **app setting** |
| `flip_shadow_sched.json` | mirror averaging on the model with the finished schedule (unchanged photos only) |
| `robust_matte_{paper,sched}.json` | every 5th DUTS-TE image, unchanged and changed, input 256 |
| `robust_matte_sched_320_flip.json` | the same at input 320 with mirror averaging: **app setting** |
| `full_matte_sched_{256_flip,320_noflip,320_flip}.json` | all 5,019 DUTS-TE images: input size and mirror averaging |
| `timing.json` | engine time per photo with the app settings (`scripts/app_timing.py`) |

The paper model's numbers without changes are `../onnx_shadow_fp32.json` and `../onnx_matte_fp32.json`.
