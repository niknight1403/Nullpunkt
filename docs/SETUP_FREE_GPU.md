# Nullpunkt auf kostenlosen Cloud-GPUs einrichten

Ziel: 0 €/Monat. GitHub Actions validiert und triggert, Kaggle rendert auf 2x NVIDIA
T4, Colab dient als Regie-Konsole mit Inline-Player.

Der komplette Code liegt bereits im Repo und ist lokal getestet. Du musst nur noch
die folgenden drei Dinge erledigen.

---

## Schritt 1 - Kaggle-Konto + Telefonverifizierung (einmalig, ~3 Minuten)

1. Auf <https://www.kaggle.com> anmelden oder Konto anlegen.
2. Profil → **Settings** → **Phone verification** → Nummer bestaetigen.
   Ohne Telefonverifizierung verweigert Kaggle **GPU-Kernel** ("Phone verification
   required"). Das ist der haeufigste Grund, warum ein Push-Job nicht startet.
3. Auf derselben Seite: **API** → **Create New Token**. Die Datei `kaggle.json`
   wird heruntergeladen und enthaelt:

   ```json
   { "username": "dein-kaggle-name", "key": "32-stelliger-hex-schlüssel" }
   ```

   Behandle die Datei wie ein Passwort. Sie gehoert **nicht** ins Repo
   (`.gitignore` deckt `kaggle.json` bereits ab).

## Schritt 2 - Zwei GitHub Secrets eintragen (~2 Minuten)

Repo → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**

| Name | Wert |
|------|------|
| `KAGGLE_USERNAME` | `username` aus `kaggle.json` |
| `KAGGLE_KEY` | `key` aus `kaggle.json` |

Optional, aber empfohlen (schnellere Downloads, Zugriff auf gated Modelle):

| Name | Wert |
|------|------|
| `HF_TOKEN` | Token von <https://huggingface.co/settings/tokens> (Read) |

Alternativ per CLI, falls `gh` installiert ist:

```bash
gh secret set KAGGLE_USERNAME --body "dein-kaggle-name"
gh secret set KAGGLE_KEY --body "dein-api-key"
gh secret set HF_TOKEN --body "hf_..."        # optional
```

Ohne die beiden Kaggle-Secrets bricht nichts kaputt: `render-kaggle.yml` erkennt das,
gibt eine Warnung im Job-Summary aus und ueberspringt nur den Render-Schritt.

## Schritt 3 - Ersten Render starten (~1 Minute)

1. Repo → **Actions** → **Render on Kaggle GPU** → **Run workflow**.
2. `scene_file`: `scenes/example_nullpunkt_001.json`, `mode`: `draft`.
3. Nach dem Push erscheint der Job unter <https://www.kaggle.com/code> (Kernel
   `nullpunkt-nullpunkt-001`). Der Workflow wartet und laedt `outputs/*.mp4` als
   Artifact hoch (14 Tage Aufbewahrung).

Lokal geht derselbe Weg:

```bash
export KAGGLE_USERNAME="dein-kaggle-name"
export KAGGLE_KEY="dein-api-key"
./kaggle/push_job.sh --scene scenes/example_nullpunkt_001.json --mode draft --wait
```

---

## Was danach automatisch passiert

| Ereignis | Ergebnis |
|----------|----------|
| Push/PR mit Aenderungen an `scenes/`, `render/`, `kaggle/`, `notebooks/` | `validate-scenes.yml`: Schema, Syntax, Dry-Run, Notebook- und YAML-Checks |
| Push einer neuen/geaenderten `scenes/*.json` auf `main` | `render-kaggle.yml` startet einen Draft-Render |
| Manueller Dispatch | Render mit frei waehlbarer Szene und Modus |
| Colab-Badge im README | Regie-Konsole mit GPU-Check, Drive-Cache und Inline-Player |

## Kaggle-Limits, die du kennen solltest

- **GPU-Quota:** ca. 30 GPU-Stunden pro Woche pro Account. Ein Draft-Clip
  (848x480, 12 Steps, ~5 s) braucht typisch 3-8 Minuten inkl. Modell-Download.
- **Laufzeit:** Script-Kernel brechen nach 9 Stunden ab; ein einzelner Clip liegt
  weit darunter.
- **Internet:** muss im Kernel aktiviert sein (`enable_internet: true`), sonst
  koennen die Modellgewichte nicht geladen werden. Ist bereits gesetzt.
- **Persistenz:** `/kaggle/working` wird als Kernel-Output gesichert, alles andere
  ist nach dem Lauf weg. Fuer Modell-Caching in Colab den Drive-Mount in Zelle 2
  der Konsole aktiviert lassen.

## Fehlerbehebung

| Symptom | Ursache / Loesung |
|---------|-------------------|
| `403 Forbidden` beim Push | `KAGGLE_KEY` falsch oder Token geloescht → neuen Token erzeugen, Secret aktualisieren |
| `Kernel push error: ... phone verification` | Schritt 1.2 nachholen |
| `CUDA out of memory` | Szene auf `mode: draft` stellen oder `--mode draft` rendern; `render_scene.py` aktiviert bereits Offload, VAE-Slicing und -Tiling |
| `401` / `gated repo` beim Modell-Download | `HF_TOKEN` als Secret setzen und Modell-Lizenz auf Hugging Face akzeptieren |
| Notebook zeigt kein Video | Zelle 7 erneut ausfuehren; `outputs/` liegt im Drive-Cache (`CACHE_DIR/outputs`) |
| Workflow meldet "secrets missing" | Schritt 2 nachholen, Workflow neu starten |

## Sicherheitsregeln im Repo

- Keine Tokens in JSON, YAML, Notebooks oder Python - nur Secrets/Umgebungsvariablen.
- `scripts/ci_checks.py --only secrets` scannt jeden Push nach GitHub-, Hugging-Face-,
  AWS-, Slack- und Kaggle-Schluesseln.
- Der Kaggle-Push baut ein temporaeres Staging-Verzeichnis (`.kaggle_staging/`,
  gitignored) und setzt den Kontonamen erst dort ein.
