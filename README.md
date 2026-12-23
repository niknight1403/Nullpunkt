# Nullpunkt - kostenlose Cloud-GPU Render-Pipeline

GitHub → Kaggle (2x NVIDIA T4, 0 €) → Open in Colab Preview.

[![Validate scenes](https://github.com/niknight1403/Nullpunkt/actions/workflows/validate-scenes.yml/badge.svg)](https://github.com/niknight1403/Nullpunkt/actions/workflows/validate-scenes.yml)
[![Render on Kaggle GPU](https://github.com/niknight1403/Nullpunkt/actions/workflows/render-kaggle.yml/badge.svg)](https://github.com/niknight1403/Nullpunkt/actions/workflows/render-kaggle.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/niknight1403/Nullpunkt/blob/main/notebooks/nullpunkt_preview.ipynb)

Szenen liegen als JSON in `scenes/`. Ein Push startet die Validierung, ein
manueller Workflow-Dispatch (oder eine neue Szene auf `main`) rendert das Video auf
dem kostenlosen Kaggle-GPU-Runner. Fuer die Regie gibt es eine Colab-Konsole mit
Inline-Player.

## Architektur

```
scenes/                      Szenen als JSON + JSON-Schema
  schema/scene.schema.json   Vertrag fuer jede Szene
  example_nullpunkt_001.json Sci-Fi-Singularitaets-Szene (Draft-Pass)

render/
  requirements.txt           gepinnte Render-Abhaengigkeiten (diffusers, torch, ...)
  requirements-ci.txt        schlanke CI-Abhaengigkeiten (jsonschema, PyYAML, nbformat)
  validate_scene.py          CLI-Validator, Exit-Code != 0 bei Schemafehlern
  render_scene.py            Renderer fuer Kaggle/Colab inkl. 16-GB-VRAM-Management

kaggle/
  kernel-metadata.json       GPU-Kernel-Vorlage (enable_gpu, enable_internet)
  push_job.sh                Staging + `kaggle kernels push` inkl. Secret-Pruefung

notebooks/
  nullpunkt_preview.ipynb    Colab "Regie-Konsole" mit Inline-Video-Player

.github/workflows/
  validate-scenes.yml        Schema, Syntax, Dry-Run, Notebook/YAML-Checks
  render-kaggle.yml          manueller/automatischer Render auf 2x T4

scripts/
  ci_checks.py               alle Pruefungen, lokal und in CI identisch
  sync_embedded_schema.py    haelt die Schema-Kopie in render_scene.py aktuell

docs/SETUP_FREE_GPU.md       Einrichtung in ~5 Minuten (2 Secrets)
```

## Schnellstart

```bash
# 1. Szene validieren
python render/validate_scene.py scenes/example_nullpunkt_001.json

# 2. Alles lokal pruefen (ohne GPU, ohne Modelldownload)
python scripts/ci_checks.py

# 3. Trockenlauf eines Renders: Plan, GPU-Report, Platzhalter-Clip
python render/render_scene.py --scene scenes/example_nullpunkt_001.json --dry-run

# 4. Echter Render auf dem kostenlosen Kaggle-Runner
export KAGGLE_API_TOKEN="KGAT_..."     # oder KAGGLE_USERNAME + KAGGLE_KEY
export KAGGLE_USERNAME="dein-name"
./kaggle/push_job.sh --scene scenes/example_nullpunkt_001.json --mode draft --wait
```

Ohne lokale Installation geht es auch komplett ueber GitHub:
Actions → **Render on Kaggle GPU** → *Run workflow* → Szene + Modus waehlen.

## Eine neue Szene anlegen

1. `scenes/mein_schuss_002.json` nach dem Muster von
   `scenes/example_nullpunkt_001.json` erstellen (`id` = Dateiname ohne `.json`).
2. `python render/validate_scene.py scenes/mein_schuss_002.json` - muss `0` zurueckgeben.
3. Committen und pushen. Die Validierung laeuft automatisch, der Render-Job startet
   bei Aenderungen an `scenes/*.json` auf `main` ebenfalls automatisch.

Felder im Detail: `camera.movement` (Kamerafahrt), `camera.focal_length` (Brennweite
in mm), `render.mode` (`draft`/`final`), `render.seed` (Reproduzierbarkeit),
`output.filename` und `output.upload_target`.

## Modi

| Modus | Aufloesung | Steps | Zweck |
|-------|-----------|-------|-------|
| `draft` | 832x480 | 12 | schnelle Regie-Vorschau, wenige GPU-Minuten |
| `final` | 1280x704 | 30 | finaler Pass |

Beide Seiten muessen ein Vielfaches von 32 sein (Latent-Video-Modelle), das
Schema erzwingt das und der Renderer rundet notfalls auf das 32er-Raster.

`--mode` ueberschreibt den Modus aus der Szene: eine `final`-Szene laesst sich so
guenstig als Draft ansehen, ohne die JSON-Datei zu aendern.

## VRAM-Management (16 GB T4)

`render_scene.py` erkennt die GPU und schaltet automatisch:

- `float16` auf T4 (bfloat16 nur auf neueren Karten),
- `enable_model_cpu_offload()`,
- `enable_vae_slicing()` und `enable_vae_tiling()`,
- Attention-Slicing bei knappem VRAM.

Peak-VRAM, Render-Dauer und alle Parameter landen in `outputs/<id>_meta.json`.

## Modelle

Standard ist `Lightricks/LTX-Video`, Fallback `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`.
Das Modell steht pro Szene in `render.model` und laesst sich mit `--model` oder in
der Colab-Konsole ueberschreiben.

## Sicherheit

- Keine Secrets im Code: nur `KAGGLE_API_TOKEN` (oder `KAGGLE_USERNAME` +
  `KAGGLE_KEY`) und optional `HF_TOKEN` aus Umgebungsvariablen bzw. GitHub Secrets.
- Alle Skripte brechen mit klarer Meldung ab (`set -euo pipefail`, benannte
  Exceptions, Exit-Codes 0/1/2).
- `scripts/ci_checks.py --only secrets` prueft jeden Push auf versehentliche Tokens.

## Einrichtung

Siehe [docs/SETUP_FREE_GPU.md](docs/SETUP_FREE_GPU.md) - Kaggle-Token als Secret
eintragen, Telefonverifizierung aktivieren, fertig.
