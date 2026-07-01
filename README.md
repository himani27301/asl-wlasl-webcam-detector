# Pretrained ASL Word Detector — WLASL Webcam Version

This is a separate **pretrained American Sign Language word detector**.

It is **not alphabets-only**.

It uses a pretrained WLASL TGCN model from Hugging Face. The available pretrained variants are:

- `asl100` = 100 ASL words
- `asl300` = 300 ASL words
- `asl1000` = 1000 ASL words
- `asl2000` = 2000 ASL words

Default is `asl100` because it is lighter and easier to run on a normal laptop.

---

## Very important

This is an **experimental webcam adaptation**.

The pretrained model was trained on WLASL video pose/keypoint sequences. Webcam lighting, camera angle, distance, and body framing can change accuracy a lot.

For a college demo, this is useful because it shows:

> Pretrained ASL word recognition using full motion sequence, not just alphabets.

But for maximum accuracy, the custom trainer ZIP is more reliable.

---

## Setup

Open PowerShell inside this folder:

```powershell
.\setup_windows.bat
```

Then download model:

```powershell
.\download_wlasl_model.bat
```

Then run webcam:

```powershell
.\run_asl_words_webcam.bat
```

If camera 0 does not open:

```powershell
.\run_asl_words_webcam_camera1.bat
```

---

## Controls

| Key | Action |
|---|---|
| `q` | Quit |
| `a` or `Enter` | Add predicted word |
| `b` | Backspace |
| `c` | Clear sentence |
| `p` | Pause / resume |

---

## Notes

- Use full upper body in camera frame.
- Keep both hands visible.
- Stand/sit slightly away from camera.
- Use plain background.
- Move slowly and clearly.
- Wait 2 seconds before judging prediction because it needs motion frames.

---

## If predictions look random

That can happen because this is a pretrained research model being used on live webcam. Try:

1. Better lighting
2. Full body/upper body visible
3. Same sign repeated slowly
4. Plain background
5. Lower `--conf` only for adding words

---

## Use bigger model

For 300 words:

```powershell
.\download_asl300_model.bat
```

Then edit `run_asl_words_webcam.bat` and change:

```txt
--variant asl100
```

to:

```txt
--variant asl300
```

`asl1000` and `asl2000` are heavier and may be slower.

---

## Sources

This project uses WLASL, a word-level ASL dataset, and a pretrained TGCN WLASL model from Hugging Face.
