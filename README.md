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
| `scripts/` | training, evaluation, export, benchmark, paper assets, CLI |
| `webapp/` | FastAPI service and the browser interface |
| `weights/` | trained ONNX models (FP32 and INT8) |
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
