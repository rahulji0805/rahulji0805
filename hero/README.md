# How the banner is made

The word is real MonoCarta output, not an animation of one.

1. `1_letters.py` and `2_film.cpp` render a 260-frame video of textured 3D letters with a moving virtual camera.
2. `3_slam.py` runs MonoCarta (ORB, on the CPU) on that video. The calibration is exact because the camera is virtual. All 250 frames after initialization were tracked.
3. `4_align.py` compares the result with the true camera path, after aligning position, rotation and scale. RMS error: 0.0067, on a word 10 units wide and a path 14 units long.
4. `5_detailed.py` computes MonoCarta's detailed view.
5. `6_banner.py` draws the saved run. For looks only, it dims the floor, hides dark fringe points around the letters, and inverts lightness for the light theme.

```bash
git clone https://github.com/rahulji0805/MonoCarta
(cd MonoCarta && uv sync --extra learned && uv pip install pillow)
PY=MonoCarta/.venv/bin/python
$PY 1_letters.py
g++ -O3 -march=native -ffast-math -fopenmp 2_film.cpp -o film
./film 260 1 | ffmpeg -f rawvideo -pix_fmt rgb24 -s 960x540 -r 30 -i - -c:v libx264 -crf 10 -pix_fmt yuv444p rahul.mp4
$PY 3_slam.py && $PY 4_align.py && $PY 5_detailed.py
$PY 6_banner.py dark && $PY 6_banner.py light
```

`1_letters.py` needs the Inter Bold font; change its path to where yours is installed.
