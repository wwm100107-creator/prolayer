# Contributing to ProLayer

Thank you for your interest in contributing to **ProLayer**! Improvements to the AI decomposition pipeline, layer matting/inpainting quality, Fabric.js editor UX, and PSD/SVG exporters are warmly welcomed.

## Project Stack & Architecture

- **Backend (`backend/app/`):** Python `3.12`, FastAPI, Uvicorn, PyTorch (CUDA), `transformers`, `diffusers`, `opencv-python-headless`, `easyocr`, `vtracer` — orchestrating SAM 2, ViTMatte, LaMa, Mask2Former, Depth Anything, CLIP, Stable Diffusion inpainting, EasyOCR, and TrOCR.
- **Frontend (`frontend/src/`):** TypeScript, Vite, Fabric.js (`editor.ts`), `ag-psd` & `fflate` (`exporter.ts`).
- **Local Scripts:** `setup.ps1`, `run.ps1`, and `run-public.ps1` (Tailscale Funnel bridge).

## Getting Started

1. **Fork** the repository and clone your fork:
   ```bash
   git clone https://github.com/<your-username>/prolayer.git
   cd prolayer
   ```
2. **Create a branch:**
   ```bash
   git checkout -b feat/your-change
   ```
3. **Prerequisites:**
   - NVIDIA GPU with CUDA support (recommended for local pipeline testing)
   - Python `3.12` and `uv`
   - Node.js `20+` and `npm`

## Local Setup & Verification

Run the local setup and server scripts on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
powershell -ExecutionPolicy Bypass -File run.ps1
```

For frontend-only changes (`frontend/`):

```bash
cd frontend
npm install
npm run dev      # Local Vite dev server
npm run build    # Runs `tsc --noEmit && vite build`
```

For backend changes (`backend/`):
- Verify Python modules import cleanly and test decomposition across both flat graphic designs and natural photos.
- You can swap lighter checkpoints during development using environment variables such as `PROLAYER_SAM2=facebook/sam2.1-hiera-small`.

## Reporting Bugs & Requesting Features

- Open a **Bug Report** with your GPU model/VRAM, Python/Node versions, sample input characteristics (flat design vs. photograph), and backend traceback or browser console error.
- Open a **Feature Request** to suggest new segmentation models, export formats, or canvas editing tools.

## Submitting a Pull Request

1. Keep PRs focused and well-scoped (separate backend pipeline changes from large frontend refactors where possible).
2. Confirm `cd frontend && npm run build` passes with zero TypeScript errors for any frontend edits.
3. Do not commit model weights, large sample images, or local `.cache` / access key files.
4. Summarize your motivation, test cases, and any new environment variables in the PR description.
