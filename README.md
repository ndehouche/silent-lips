# Silent Lips

A webcam version of [silent-dictation](https://github.com/oliverbhull/silent-dictation). It works the same way, but reads lip movement from the laptop camera where the original reads AirPods head motion. You record each word spoken aloud, then mouthed silently. The app saves the mouth movement from both takes as templates. It then recognizes silent words and types them.

Everything runs in the browser on your laptop: face tracking, training and recognition. Takes stay in the browser's local storage. Nothing is uploaded.

## Run

```sh
cd silent-lips
python3 -m http.server 8000
```

Open http://localhost:8000 in Chrome or Edge and allow camera access. Use good, even light on your face, and keep the camera at about eye level.

## Workflow

1. **Setup**: the default vocabulary is the NATO alphabet plus `space` and `delete`, with 3 pairs per word. Lips alone can't tell apart letter names like *bee*, *pee* and *em*. NATO words look different from one another. For a first test, **Use 6-word test set** loads the six phrases from the original app.
2. **Collect**: first record 4 controls (2 with a still face, 2 with normal head movement). Then do each word as a pair: say it aloud once, then mouth it silently once. Press **Space** to start and stop a take, and **Esc** to cancel one. Click a slot in the grid to review or redo it.
3. **Train**: this builds two models, as in the original. One uses only the spoken templates. The other uses spoken plus silent templates and weights the silent ones higher. **Quick check** holds out each pair in turn and reports accuracy on your existing takes. **Evaluate** records one fresh silent take per word plus two controls, then compares the two models.
4. **Keyboard**: mouth a word, close your lips, and pause for about half a second. The app finds where each word starts and ends, recognizes it, and types its output. Use **Sensitivity** and **Pause ends word** to tune word detection. The red line in the plot shows mouth movement, and the dashed line shows the threshold for starting a word.

## How it maps to the original

| silent-dictation (AirPods) | Silent Lips (camera) |
|---|---|
| 6 IMU channels: rotation rate, user acceleration | 20 lip channels: 17 MediaPipe mouth/jaw blendshapes, plus lip gap, mouth opening and mouth width (each divided by eye-corner distance) |
| Resample to 40 steps, smooth, center | Same, after trimming the still lead-in and tail of each take |
| Normalize amplitude, banded DTW, nearest template per phrase | Same (`core.js`) |
| Calibrated match limit (85th percentile leave-pair-out distance × 1.55) | Same |
| Idle / head controls: magnitude gate + nearest-control rejection | Same |
| Spoken-only vs. spoken+silent models; spoken templates weighted 1.25× | Same |
| Push-to-record only | Push-to-record for training, plus automatic word segmentation for the keyboard |
| Whistle transcribes spoken takes to check labels | No microphone. Spoken takes record video only |

## Limits

- It recognizes only the words you trained, and works best for the person, camera and lighting it was trained on. Retrain or add pairs when you change the setup.
- Typed output stays in the page; use **Copy**. Typing into other apps would need a small native helper, for example a local Python process that receives words over a WebSocket and sends key presses.
- Takes are stored in browser local storage, which holds a few MB. Use **Export** to keep a copy and to move data between machines.
- The pipeline was tested end to end with a scripted synthetic face, not with a real camera. Real accuracy and word-detection thresholds are untested.

## Files

- `index.html`: layout and styles
- `app.js`: camera, face tracking, collection, training, evaluation and keyboard UI
- `core.js`: features, traces, DTW classifier, cross-validation and word segmenter (no DOM; runs in Node)
- `tests/core.test.mjs`: synthetic test for the classifier and segmenter, run with `node tests/core.test.mjs`

MediaPipe Face Landmarker (`@mediapipe/tasks-vision` 1.2.3) loads from jsDelivr, and its model loads from Google's model storage. After the first load the browser usually caches both.
