# CoinRun — Pure Neural JEPA-Guided Hybrid Conv-DiT World Model

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jeamipas/coinrun-jepa-world-model/blob/main/CoinRun_JEPA_Diffusion_WorldModel.ipynb)

Simulador neuronal 100% puro de **CoinRun** (`64×64` RGB) sin atlas espacial RGB, sin caché de píxeles y sin *warping* geométrico. Toda la física, la memoria de largo alcance y el renderizado emergen exclusivamente de los pesos de la red neuronal.

## Arquitectura en 2 Fases (`Teacher → Fast Student`)

1. **Fase 1 — Teacher (`WorldModelTeacher`, `61.58M` parámetros):** Backbone híbrido **UNet Convolucional + Torres Transformer DiT con `RoPE2d` + Memoria Triple-ConvGRU (`32×32 / 16×16 / 8×8`) + Odometría de Acciones (`ActionOdometryGRU`) + Memoria Episódica (`EpisodicBank + RelativeEpisodicBias`)**. Entrena con difusión **EDM**, *Diffusion Forcing* y una rama auto-supervisada **JEPA + VICReg** (`Δ ∈ {1, 4, 8}`).
2. **Fase 2 — Destilación a 2 Pasos (`WorldModelStudent`, `19.50M` parámetros):** Transfiere los pesos compartidos del Teacher (`strict=False`, descartando `dit16` y `dit8`) y destila su trayectoria de 4 pasos Karras en **2 pasos Euler deterministas `[5.0, 0.35, 0.0]`**.

## Resultados Auditados sobre Split `test` Reservado

| Métrica | Split / Horizonte | Valor (`Student 2 pasos · 19.50M`) |
| :--- | :--- | :--- |
| **MAE / SSIM / EdgeRet** | Human `test` (`H=64`) | `0.1634` / `0.4435` / `0.2916` |
| **MAE / SSIM / EdgeRet** | Human `test` (`H=96`) | `0.1794` / `0.4307` / `0.2925` |
| **Precisión de Control** | `procgen_branches` (`test`) | `98.89%` |
| **Memoria de Retorno (MAE ↓)** | `procgen_revisit` (`32→128`) | `0.0259–0.0265` (`easy`) · `0.0200–0.0285` (`hard`) |
| **Velocidad Real** | RTX 5060 Laptop GPU (`BF16`) | `39.0 FPS` (`25.6 ms / paso`) |

## Ejecución Rápida en Google Colab

1. Abre [CoinRun_JEPA_Diffusion_WorldModel.ipynb](https://colab.research.google.com/github/Jeamipas/coinrun-jepa-world-model/blob/main/CoinRun_JEPA_Diffusion_WorldModel.ipynb) en Google Colab con runtime **GPU** (recomendado **NVIDIA L4**; compatible con T4 en FP16).
2. Ejecuta las celdas en orden (`1` a `9`) para descargar el corpus humano verificado por SHA-256, generar el corpus sintético en un sub-entorno aislado Python 3.10 (`procgen==0.10.7`), entrenar Fase 1 + Fase 2, auditar en split `test` y lanzar el demo jugable interactivo.
3. Activa `use_drive_sync = True` en `CFG` para respaldar checkpoints automáticamente en Google Drive.
