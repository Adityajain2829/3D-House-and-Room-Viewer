# 3D House and Room Viewer

An interactive cutaway 3D house and room viewer implemented in Python, NumPy, and Matplotlib. The renderer performs the 3D graphics pipeline explicitly with NumPy; Matplotlib is used as a 2D drawing canvas.

## Features
- Hand-built model, view, perspective/orthographic projection, and viewport matrices
- House geometry with a cutaway front, pitched roof, door, window, table, and chair
- Back-face culling, near-plane clipping (Sutherland–Hodgman), painter's depth sorting, and flat Lambert shading
- Camera presets, mouse orbit/zoom, projection toggle, roof/wireframe/grid toggles
- Global translation, rotation, and scale sliders; live Model/View/Projection matrices
- Headless smoke test covering transforms, clipping, rendering, widgets, and camera controls

## Requirements
Python 3.10+ recommended. Install dependencies:
```bash
python -m pip install -r requirements.txt
```

## Run
Start the interactive viewer:
```bash
python house_room_3d_viewer_v2.py
```

Run the headless verification:
```bash
python house_room_3d_viewer_v2.py --smoke-test
```

## Controls
- Left-drag in the scene to orbit the camera
- Mouse wheel to zoom
- Use Front, Side, Top-down, and Isometric presets
- Toggle perspective/orthographic projection, back-face culling, wireframe, roof, grid, and axes
- Adjust global translation, rotation, scale, and field of view with sliders

## Graphics pipeline
1. Model transformation (per-component and global)
2. Look-at view transformation
3. Back-face culling
4. Near-plane polygon clipping
5. Projection and perspective divide
6. Viewport mapping
7. Painter's algorithm depth sorting
8. Flat Lambert shading and 2D polygon drawing

## Verification
The uploaded v2 source compiled successfully and its `--smoke-test` completed successfully in a headless Matplotlib backend.

The renderer uses a painter's algorithm and centroid depth ordering; this is a teaching/demo renderer rather than a production z-buffer renderer.
