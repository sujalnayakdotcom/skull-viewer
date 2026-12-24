# Hand-controlled skull viewer

Run it from this folder, because browsers only allow the camera on localhost or https:

    python3 -m http.server 8000

Then open http://localhost:8000 in Chrome or Edge and press Start camera.

- `app.js`: 3D view, slicing, gestures, labels
- `tracking.js`: MediaPipe hand and face tracking, on device
- `data/`: skull mesh, 1 mm volumes, label points
- `models/`, `lib/`: MediaPipe models and runtime (Apache 2.0), three.js (MIT)

## Sources

- Skull, brain and label shapes: BodyParts3D, © The Database Center for Life Science, CC Attribution-Share Alike 2.1 Japan. Simplified and resampled; `skull.json`, `shape.png` and the label data stay under that licence.
- Tissue photographs: Visible Human Project, U.S. National Library of Medicine. Warped to fit the skull.
- MRI: ICBM 152 2009 template, McConnell Brain Imaging Centre, McGill University. Warped to fit the skull.

The tissue and MRI are from other people than the skull, so slices are illustrative and not for medical use.
