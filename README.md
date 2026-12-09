# multiview-paired-worlds

Paired worlds test whether a multi-view model uses the other views or just trusts one image.
In each pair, camera 1 sees exactly the same image (bit-identical), but in world a the target is shrunk by 1/r and moved toward camera 1,
so the other cameras see a different scene. A model that uses the other views should change its answer between the two worlds.

This repo renders the paired worlds, builds and scores the VLM questions, and runs and scores eight 3D reconstruction models.
It is the code for the rendered-scene experiments of the paper *Same First Image, Different Geometry: A Forced-Perspective Test of Multi-View Vision-Language Models* (Bigyan Bhatta, 2026).

## Setup

```sh
pip install -r requirements.txt
pip install --no-deps uniception==0.1.7     # MapAnything only
```

Python 3.10. The reconstruction runs need Linux and an NVIDIA GPU.
Rendering needs [Blender 4.2.3](https://download.blender.org/release/Blender4.2/) on `PATH` (or pass `--blender`).

Assets go in `assets/`:

```sh
python render/fetch_assets.py               # ABO objects and Poly Haven rocks
```

Download the two scenes yourself from the [Blender demo files](https://www.blender.org/download/demo-files/):
put Classroom at `assets/classroom/classroom.blend` and Italian Flat at `assets/flat/flat-archiviz.blend`.

## Render

Classroom cells (layouts 300-319). All three orbit sets are rendered, because a layout is kept only if both objects are visible in every view:

```sh
python render/render_cell.py --scene classroom --background desk --target abo  --first 300 --count 20 --output renders/sweep-desk-abo
python render/render_cell.py --scene classroom --background desk --target rock --first 300 --count 20 --output renders/sweep-desk-rock
python render/render_cell.py --scene classroom --background wall --target abo  --first 300 --count 20 --output renders/sweep-wall-abo
```

Italian Flat cells (layouts 320-337):

```sh
python render/render_cell.py --scene flat --background support --target abo  --first 320 --count 18 --samples 512 --orbit-sets default --output renders/sweep-flat-abo
python render/render_cell.py --scene flat --background support --target rock --first 320 --count 18 --samples 512 --orbit-sets default --output renders/sweep-flat-rock
```

Each cell gets one dataset per conflict size, `r1.15-default` ... `r3-default`. The first 16 accepted layouts of each cell are used;
the Italian Flat everyday-object cell yields only 15, so the paper has 79 layouts.

## VLMs

```sh
python vlm/make_items.py --renders renders --out data/items
```

This writes the main items and the control items (DUP, GAP, retest, NEAR, resampling, grey filler).
Run them with Gemini on Vertex AI (`run_gemini.py`, or `run_gemini_batch.py` for batch jobs) or with a local Qwen model (`run_qwen.py`):

```sh
python vlm/run_gemini.py --items data/items/items-study.jsonl --model gemini-3.8-flash --out data/responses/gemini-3.8-flash.jsonl --project YOUR_GCP_PROJECT
python vlm/run_qwen.py   --items data/items/items-study.jsonl --model Qwen/Qwen3-VL-8B-Instruct --out data/responses/qwen3-vl-8b.jsonl
```

Models in the paper that these runners cover: Gemini 3.8 Flash, Gemini 3.1 Pro (preview), Gemini 4 Argon, Qwen2.5-VL-7B,
Qwen2.5-VL-32B (`--load-4bit`), Qwen3-VL-8B. The geometry-encoder VLMs (Spatial-MLLM, VG-LLM and their base Qwen2.5-VL-3B)
and the real-ball study are not included.

Score (see `python vlm/score.py -h` for all tests):

```sh
python vlm/score.py main --items data/items/items-study.jsonl --responses data/responses/gemini-3.8-flash.jsonl
python vlm/score.py dup  --items data/items/items-study.jsonl --dup-items data/items/items-dup-study.jsonl --dup DUP.jsonl --main MAIN.jsonl
python vlm/score.py gap  --items data/items/items-study.jsonl --gap-items data/items/items-gap-study.jsonl --gap GAP.jsonl --main MAIN.jsonl
python vlm/score.py near --model flash --near NEAR.jsonl --main MAIN.jsonl --dup DUP.jsonl
```

## Reconstruction models

VGGT, VGGT-Omega, π3, π3X, MapAnything, DA3, DA3-Nested and Fast3R, at the revisions pinned in `configs/models.lock.json`.

```sh
python recon/setup_models.py                # sources -> external/, weights -> checkpoints/ (hash-checked)
```

VGGT-Omega is gated: request access on Hugging Face and log in first.
Inference is RGB only and never downloads anything.

Run each model on every `r*-default` dataset (Fast3R with seeds 0-4, the others with seed 0), one output folder per scene:

```sh
python recon/run_model.py renders/sweep-desk-abo/r3-default --model vggt --out outputs/recon/classroom
python recon/run_model.py renders/sweep-flat-abo/r3-default --model fast3r --seed 2 --out outputs/recon/flat
```

Score:

```sh
python recon/score.py outputs/recon/classroom/*.json --output outputs/recon-classroom.json
python recon/score.py outputs/recon/flat/*.json --output outputs/recon-flat.json --classroom-score outputs/recon-classroom.json
```

## Licences

Code: MIT. The assets and models are not redistributed here and keep their own licences:
Classroom (CC0), Italian Flat (CC-BY), Amazon Berkeley Objects (CC BY 4.0), Poly Haven rocks (CC0).
The model licences are listed in `configs/models.lock.json`; several are non-commercial.
