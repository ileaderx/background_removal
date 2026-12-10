# DeShade: lightweight GAN-based shadow and background removal

DeShade removes **shadows** and **backgrounds** from photographs at their full resolution, on an
ordinary CPU: a 640×480 photograph in about 70 ms and a 12-megapixel one in under a second on one
core. It extends the master's thesis
*GAN-Based Image Shadow and Background Removal Technique Research and Application* (Ward Al Borom,
Zhejiang Normal University, 2024). The thesis used pix2pix with a React Native app; this repository
redesigns the model for accuracy per unit of computation and serves it as a web application.

**How it works.** The generator does not paint pixels. It predicts compact maps for a ~256-pixel copy
of the photograph: per-pixel affine *relighting* parameters for shadow removal, or an *alpha matte*
for background removal. A fast guided filter transfers the maps to the original resolution, where they
are applied to the original pixels. The network cost is therefore the same for a thumbnail and for a
12-megapixel photograph, and all the detail of the photograph is preserved.

| | thesis pix2pix | DeShade (proposed) |
|---|---|---|
| Generator | U-Net-256 | MobileNetV3 encoder + depthwise-separable decoder with ECA |
| Output | 256×256 pixels, upsampled | maps applied at full resolution |
| Parameters | 54.4 M | 2.89 M |
| Multiply-accumulates (256×256) | 6.05 G | 0.59 G |
| Discriminator | PatchGAN, 6.97 M | spectral-norm PatchGAN, 0.32 M |

## Results

All numbers are measured with the code in this repository (`scripts/experiments.sh`) on standard
benchmarks: ISTD for shadow removal and DUTS-TE for background removal. Each model was trained for
two hours on two threads of a 4-core CPU, without a GPU. The paper (`paper/manuscript.pdf`) gives the
full protocol and the comparison with published methods.

<!-- results:start -->
**Shadow removal**, ISTD test set (540 images, 256×256 protocol). S, NS, All: Lab error in the shadow,
non-shadow and whole image (lower is better). Both models were trained on the same CPU (2 threads) with the same
budget: run side by side, the pix2pix iterations take as long as those of DeShade (see the paper, Section 4.1).

| Model | Training | S ↓ | NS ↓ | All ↓ | PSNR ↑ | SSIM ↑ |
|---|---|---|---|---|---|---|
| Input image (no processing) |  | 32.75 | 6.84 | 10.93 | 20.56 | 0.904 |
| pix2pix (thesis), same budget | 14,000 it, ≈117 min | 17.44 | 8.05 | 9.53 | 24.56 | 0.820 |
| **DeShade** | 5,250 it, 117 min | 9.98 | 5.70 | 6.37 | 27.22 | 0.923 |

Image by image, DeShade has the lower whole-image error on 521 of the 540 test images (two-sided Wilcoxon signed-rank test, p < 0.001; `scripts/paired_test.py`).

**Full resolution** (640×480): the thesis pipeline upsamples its 256×256 output; DeShade applies its maps
to the original pixels.

| Pipeline | Training | S ↓ | NS ↓ | All ↓ | PSNR ↑ | SSIM ↑ |
|---|---|---|---|---|---|---|
| Input image (no processing) |  | 32.93 | 7.28 | 11.33 | 20.33 | 0.884 |
| pix2pix (thesis) + bicubic upsampling | 14,000 it, ≈117 min | 17.97 | 9.02 | 10.44 | 22.88 | 0.630 |
| **DeShade**, deployed ONNX model | 5,250 it, 117 min | 10.41 | 6.10 | 6.78 | 26.67 | 0.908 |

**Background removal**, DUTS-TE (5,019 images), matte upsampled to the original size.

| Model | Size | max F ↑ | MAE ↓ | weighted F ↑ | S-measure ↑ |
|---|---|---|---|---|---|
| DeShade (PyTorch) | 2.89 M params | 0.828 | 0.054 | 0.756 | 0.856 |
| DeShade, deployed ONNX model | 11.5 MB | 0.828 | 0.054 | 0.756 | 0.856 |

**Speed**: time from photograph to full-resolution result, ONNX Runtime on Intel(R) Xeon(R) Processor @ 2.30GHz (median, ms).

| Pipeline | 640×480, 1 thread | 640×480, 4 threads | 12 MP, 1 thread | 12 MP, 4 threads |
|---|---|---|---|---|
| pix2pix (thesis) + bicubic | 127 | 47 | 271 | 199 |
| DeShade FP32 | 68 | 69 | 898 | 611 |
| DeShade INT8 | 78 | 70 | 1,042 | 634 |

At 12 MP, 93 % of the DeShade time is spent applying the maps to the full-resolution pixels. The thesis pipeline is faster on large images because it only resizes its 256×256 output, which blurs it (SSIM 0.630 against 0.908 at 640×480, table above). INT8 makes the model file 3.6 times smaller but is not faster on this CPU, so the web application uses the FP32 models.
<!-- results:end -->

## Models for the app

The models in `weights/` are those of the paper: trained for two hours each, so that the comparison with
pix2pix is fair. The DeShade AI app ([ileaderx/deshadeai](https://github.com/ileaderx/deshadeai)) uses the
models in `weights/app/`, trained further for photos taken with a phone. The architecture and the size
(2.89 M parameters, 12 MB per model) are the same.

1. **Schedules finished.** The two-hour runs stopped before the end of their learning-rate schedules, at
   5,250 of 6,500 iterations (shadow) and 7,250 of 12,000 (background). Both were resumed from their
   checkpoints and run to the end.
2. **Phone fine-tune of the shadow network.** The paper model changes the brightness of the whole photo when
   its exposure differs from that of the ISTD photos: it learned the brightness of the ISTD targets, and
   finishing the schedule makes this worse. The shadow network was therefore trained for 2,500 more
   iterations on training pictures changed the way phone photos are (`--phone-aug`): exposure ×0.7–1.3 and
   a colour cast of up to 10 % on both the photo and its shadow-free target, sensor noise and JPEG
   compression on the photo only. The background network does not need this: the same changes hardly
   move its error.
3. **Inference settings.** The app averages each prediction with the one for the mirrored photo
   (`DeShade(flip=True)`) and runs background removal at 320×320 instead of 256×256 (`matte_size=320`).

There is no separate validation set: the input size, the mirror averaging and the choice of the fine-tuned
shadow model were made on the test sets below.

**Shadow removal**, ISTD test set at 640×480 (deployed pipeline):

| Model | Iterations | S ↓ | NS ↓ | All ↓ | PSNR ↑ | SSIM ↑ |
|---|---|---|---|---|---|---|
| Paper model (`weights/`) | 5,250 | 10.61 | 6.10 | 6.78 | 26.67 | 0.908 |
| Schedule finished | 6,500 | 10.36 | 6.13 | 6.76 | 26.74 | 0.907 |
| + phone fine-tune (`weights/app/`) | 6,500 + 2,500 | 10.43 | 6.04 | 6.69 | 26.74 | 0.908 |
| + mirror averaging (**app**) | 6,500 + 2,500 | 10.37 | 5.97 | 6.63 | 26.84 | 0.909 |

On the 256×256 protocol, the whole-image error of the first three rows is 6.37, 6.37 and 6.27.

**Photos like those of a phone** (`scripts/robustness.py`): whole-image error on the same 540 images after
JPEG compression (quality 70), sensor noise (σ = 6 grey levels), exposure ×0.75 and ×1.25, and a warm
colour cast (red ×1.1, blue ×0.9). Exposure and colour cast also change the shadow-free target, which shows
the same scene. Noise and JPEG artefacts do not; they pass through the relighting maps into the result,
which accounts for most of the error in those two columns.

| Model | Unchanged | JPEG | Noise | Darker | Brighter | Warm | Mean of the five changes |
|---|---|---|---|---|---|---|---|
| Paper model | 6.78 | 7.51 | 11.41 | 11.93 | 11.29 | 7.20 | 9.87 |
| Schedule finished | 6.76 | 7.50 | 11.40 | 12.93 | 11.52 | 7.22 | 10.11 |
| + phone fine-tune | 6.69 | 7.43 | 11.50 | 5.72 | 8.06 | 7.22 | 7.99 |
| + mirror averaging (**app**) | 6.63 | 7.37 | 11.46 | 5.61 | 7.98 | 7.15 | 7.91 |

**Background removal**, DUTS-TE (5,019 images):

| Model | Input | MAE ↓ | max F ↑ | weighted F ↑ | S-measure ↑ |
|---|---|---|---|---|---|
| Paper model (`weights/`) | 256 | 0.0543 | 0.828 | 0.756 | 0.856 |
| Schedule finished (`weights/app/`) | 256 | 0.0514 | 0.832 | 0.768 | 0.859 |
| Schedule finished | 320 | 0.0497 | 0.838 | 0.775 | 0.862 |
| + mirror averaging (**app**) | 320 | 0.0497 | 0.845 | 0.774 | 0.866 |

With the five changes above (every fifth DUTS-TE image), the mean MAE moves from 0.0542 to 0.0549 for the
paper model and from 0.0482 to 0.0493 with the app setting.

**Cost** (`scripts/app_timing.py`, ONNX Runtime with 4 threads, median): mirror averaging adds 14 ms to shadow
removal for a 640×480 photo (101 → 115 ms) and 49 ms for 12 MP (759 → 808 ms). Background removal at
320×320 with mirror averaging takes 81 ms instead of 43 ms for 640×480, and 246 ms instead of 210 ms for 12 MP.

To reproduce (after the paper runs; checkpoints in `runs/`, results in `results/app/`, listed in
`results/app/README.md`):

```bash
# 1. finish the schedules, starting from copies of the two-hour checkpoints
mkdir -p runs/app_shadow_lite_L runs/app_matte_lite_L
cp runs/shadow_lite_L/ckpt.pt runs/app_shadow_lite_L/
cp runs/matte_lite_L/ckpt.pt runs/app_matte_lite_L/
python scripts/train.py --task shadow --iters 6500 --threads 2 --out runs/app_shadow_lite_L
python scripts/train.py --task matte --iters 12000 --threads 2 --out runs/app_matte_lite_L
# 2. phone fine-tune of the shadow network
python scripts/train.py --task shadow --init-from runs/app_shadow_lite_L/ckpt.pt --phone-aug --lr 1e-4 \
    --iters 2500 --seed 1 --threads 2 --out runs/app_shadow_lite_L_phone
# 3. export, evaluate and time
python scripts/export_onnx.py --ckpt runs/app_shadow_lite_L_phone/final.pt --out weights/app/shadow_lite_L.onnx
python scripts/export_onnx.py --ckpt runs/app_matte_lite_L/final.pt --out weights/app/matte_lite_L.onnx
python scripts/evaluate_onnx.py --task shadow --onnx weights/app/shadow_lite_L.onnx --out results/app/onnx_shadow_phone.json
python scripts/evaluate_onnx.py --task matte --onnx weights/app/matte_lite_L.onnx --out results/app/onnx_matte_sched.json
python scripts/robustness.py --task shadow --onnx weights/app/shadow_lite_L.onnx --flip \
    --out results/app/robust_shadow_phone_flip.json
python scripts/robustness.py --task matte --onnx weights/app/matte_lite_L.onnx --net-size 320 --flip \
    --out results/app/robust_matte_sched_320_flip.json
python scripts/robustness.py --task matte --onnx weights/app/matte_lite_L.onnx --net-size 320 --flip \
    --stride 1 --conditions clean --out results/app/full_matte_sched_320_flip.json
python scripts/app_timing.py --out results/app/timing.json
```

The web application of this repository runs them with `DESHADE_SHADOW_MODEL=weights/app/shadow_lite_L.onnx`,
`DESHADE_MATTE_MODEL=weights/app/matte_lite_L.onnx`, `DESHADE_FLIP=1` and `DESHADE_MATTE_SIZE=320`.

## Quick start: web application

```bash
pip install -r requirements-web.txt
uvicorn webapp.app:app --host 0.0.0.0 --port 8000
```

Open <http://localhost:8000>. The interface is available in English and Arabic. It offers shadow
removal, background removal (transparent, colour, blurred or custom background), a before/after
slider, brightness/contrast/saturation adjustments and download. Uploaded images are discarded
after processing.

| Shadow removal (ISTD test image) | Background removal, Arabic interface (DUTS-TE image) |
|---|---|
| ![Shadow removal in the web application](docs/webapp_shadow_en.jpg) | ![Background removal in the Arabic interface](docs/webapp_background_ar.jpg) |

With Docker:

```bash
docker build -t deshade .
docker run --rm -p 8000:8000 deshade
```

REST API (multipart form, field `image`):

```bash
curl -F image=@photo.jpg http://localhost:8000/api/shadow -o no_shadow.png
curl -F image=@photo.jpg -F mode=transparent http://localhost:8000/api/background -o cutout.png
```

`POST /api/shadow` accepts `format=png|jpeg|webp` and `output=image|mask`. `POST /api/background`
accepts `mode=transparent|alpha|color|blur|image|black`, `color=#rrggbb`, `blur=<px>` and an optional
`background` file. `GET /api/health` reports the loaded models. Processing times are returned in the
`X-DeShade-Timing` and `Server-Timing` headers. Settings (models, threads, upload limits) are
environment variables documented at the top of `webapp/app.py`.

## Command line

```bash
python scripts/infer.py shadow photo.jpg -o photo_noshadow.png
python scripts/infer.py background photo.jpg -o cutout.png
python scripts/infer.py background photo.jpg -o out.jpg --mode blur --blur 20
python scripts/infer.py shadow folder/ -o out_folder/
```

## Reproducing the paper

```bash
pip install -r requirements.txt

# 1. data: ISTD (authors' release) and DUTS (Hugging Face mirror nobg/DUTS), decoded once
python scripts/prepare_data.py --istd /path/to/ISTD_Dataset --duts /path/to/duts

# 2. training on a 4-core CPU: proposed models, thesis baseline and ablations (restartable;
#    the single steps are listed at the top of the script)
bash scripts/experiments.sh all

# 3. evaluation -> results/*.json
bash scripts/experiments.sh eval

# 4. ONNX export (FP32 + INT8), deployed-pipeline evaluation and CPU benchmark
python scripts/export_onnx.py --ckpt runs/shadow_lite_L/final.pt --out weights/shadow_lite_L.onnx --int8
python scripts/export_onnx.py --ckpt runs/matte_lite_L/final.pt --out weights/matte_lite_L.onnx --int8
python scripts/evaluate_onnx.py --task shadow --onnx weights/shadow_lite_L.onnx --out results/onnx_shadow_fp32.json
python scripts/evaluate_onnx.py --task matte --onnx weights/matte_lite_L.onnx --out results/onnx_matte_fp32.json
python scripts/benchmark.py --out results/benchmark.json

# 5. numbers, tables and figures of the paper, then the PDF and the Word version
python scripts/make_paper_assets.py
(cd paper && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript)
python scripts/make_docx.py
```

Data are read from `$DESHADE_DATA` (default `/home/user/data`). Training on a GPU is the same command
with `--device cuda`; `notebooks/train_colab.ipynb` runs everything on Google Colab.

Tests: `pytest -q`.

## Repository layout

| Path | Content |
|---|---|
| `deshade/models/` | proposed generator, discriminator, thesis pix2pix (PyTorch) |
| `deshade/guided_filter.py` | fast guided filter: differentiable (training) and NumPy (inference) |
| `deshade/inference.py` | ONNX Runtime engine used by the web app and the CLI (no PyTorch) |
| `deshade/data.py`, `losses.py`, `metrics.py` | datasets, losses, benchmark metrics |
| `scripts/` | training, evaluation (also on phone-like photos), export, benchmark, paper assets, CLI |
| `webapp/` | FastAPI service and the browser interface |
| `weights/` | trained ONNX models of the paper (FP32 and INT8); `weights/app/`: the models of the app |
| `results/` | every evaluation result, as JSON |
| `paper/` | manuscript (LaTeX, PDF and Word), figures, cover letter and an Arabic submission guide |
| `legacy/` | the original Keras notebook and scripts |

## Licences and data

ISTD and DUTS are research datasets distributed by their authors for non-commercial research.
The trained weights in `weights/` inherit those terms. Check them before any commercial use.

## Citation

If you use this code, please cite the thesis (and the article once it is published):

```bibtex
@mastersthesis{alborom2024thesis,
  author = {Al Borom, Ward},
  title  = {{GAN}-Based Image Shadow and Background Removal Technique Research and Application},
  school = {Zhejiang Normal University},
  address = {Jinhua, China},
  year   = {2024}
}
```
