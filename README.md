# Air Drawing

A touchless drawing application for a Windows PC and USB webcam. Built for Aditya Savaliya's school science exhibition using Python, OpenCV, and Google's pretrained MediaPipe Hands model.

## Features

- Visible, mirrored webcam background.
- Two hands can draw using the selected colour.
- Exactly six top-panel controls: **GREEN, BLUE, BLACK, RED, CLEAR, ERASE**.
- Move your index cursor onto a panel to select immediately. No pinch, timer, or click is required; mouse clicks also work.
- Pinch thumb and index finger to lift the pen; release to draw.
- Colour stays selected when a hand disappears or tracking restarts.
- Adaptive smoothing and short-gap reconnection to reduce broken strokes.
- Separate camera/tracking threads keep only the newest frame.
- White-background and transparent PNG export.

## Windows setup in VS Code

1. Install Python **3.11, 64-bit** if you do not already have it.
2. Extract the downloaded ZIP, then open the inner folder containing `air_drawing.py` in VS Code.
3. Connect your USB webcam and close other applications using it.
4. Open **Terminal > New Terminal** and run each command separately:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe air_drawing.py --camera 0
```

If the wrong camera opens, change `--camera 0` to `--camera 1`.
The pinned package versions are intentional: this code uses the legacy Hands API in MediaPipe 0.10.21. No separate model file is needed. Installing packages requires internet; normal Python operation does not fetch scripts from a CDN.

If you already have the previous project's `.venv`, you can copy this Python file into that folder and reuse the environment if it has these dependency versions.

## Controls

| Action | Control |
|---|---|
| Draw | Release thumb/index pinch |
| Lift pen | Pinch thumb and index |
| Select colour | Enter its top panel with the fingertip cursor, or mouse-click |
| Erase | Enter ERASE, then use normal drawing motion |
| Resume coloured drawing | Select any colour |
| Clear everything | Enter CLEAR; immediate and cannot be undone |
| Pause/resume ink globally | Space |
| Fullscreen | F |
| Save PNGs | S |
| Exit | Q or Escape |

Both hands share the selected colour and eraser mode. If both enter different tools simultaneously, the last processed selection wins; use one hand to select a tool. There is no undo in this focused version. A single stationary touch does not create an ink dot: move slightly to start a stroke.

## Performance and tracking

The drawing buffer is 640x480; the initial 960x720 window enlarges it. Native 1080p/4K output is not claimed. Default inference uses the lite model with a 320-pixel-wide image.

Lighter one-hand mode:

```powershell
.\.venv\Scripts\python.exe air_drawing.py --hands 1 --tracking-width 256
```

More hand detail, at increased processing cost:

```powershell
.\.venv\Scripts\python.exe air_drawing.py --tracking-width 480
```

CAM measures observed frame capture rate. AI measures processed input-frame rate. The milliseconds are model processing time, not complete physical-motion-to-display latency. Camera drivers can ignore requested FPS, resolution, and buffer size.

A brief missed detection (up to about 0.22 s) can reconnect a nearby stroke. This fills small gaps but may draw an inaccurate short segment if the hand moves while hidden. Longer losses and large jumps lift the pen. Hands crossing or occluding each other can still confuse single-camera tracking. Keep them separated, adequately lit, and visible.

The selected colour changes only through a toolbar selection. Because hover is deliberately immediate, physically moving a detected fingertip into another colour panel does select that colour. Move with a pinch to reposition without ink; toolbar selection works independently of the pinch.

## Saved artwork

Press S. PNGs are written to `saved_drawings` beside the Python file. One has a white background; the other has transparency. Webcam footage and toolbar are excluded. Save before exiting: automatic session restoration is not implemented.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests cover immediate colour changes and persistence, short tracking gaps, pinch/long-loss stroke breaks, black ink, erasing, clearing, visible camera composition, and smoothing. They do not establish real webcam accuracy or Windows performance.

## Upload to GitHub using the website

1. Sign in at https://github.com and open https://github.com/new.
2. Name the repository `Air-Drawing`. Add a description. Choose Public if you want others to view it, otherwise Private.
3. Leave the initial README option unchecked because this project already includes one. Create the repository.
4. On its empty page click **uploading an existing file**. If the repository already has files, choose **Add file > Upload files**.
5. Drag the extracted project contents into the upload area: `air_drawing.py`, `requirements.txt`, `README.md`, `.gitignore`, and the `tests` folder. Drag the contents, not the enclosing folder, to keep the README at the repository root.
6. Do not upload `.venv`, `__pycache__`, or saved drawings. A browser upload does not filter your selection using `.gitignore`; select only the source files listed above.
7. Enter `Add Air Drawing project` as the commit message and commit the upload to your own new repository.
8. Open the repository link to verify its source files and README are visible.

Uploading a Python program to GitHub stores its code; it does not make this desktop webcam application run on GitHub Pages.

## Credits and validation

Application developed with ChatGPT assistance. Hand detection uses Google's pretrained MediaPipe Hands model, not a model trained by this project. MediaPipe documentation: https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/hands.md

Local automated checks are reported in `VALIDATION.txt`. Live Windows USB webcam operation and end-to-end latency still require testing on your PC. No zero-lag or zero-missed-frame guarantee is made.
