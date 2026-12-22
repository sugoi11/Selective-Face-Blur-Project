# Selective Face Blur

A live webcam program that blurs only the faces you choose. Everyone else stays clear.

Built with Python, OpenCV and NumPy as a computer vision final project.

Demo video: https://youtu.be/uGs3uU0NWjE

## Setup

You need Python 3 and a webcam.

```
pip install opencv-python numpy
python selective_face_blur.py
```

The first run needs internet. It downloads two model files into a `models` folder. After that, the program works offline.

## Quick start

1. Look at the camera, with your face the biggest one in view.
2. Press `e` and keep still while it saves 8 face samples.
3. You are now P1, with blur turned on.
4. Press `1` to turn your blur off or on.

## Controls

Click the video window first so it receives your key presses.

| Key | Action |
| --- | --- |
| `e` | Enroll the biggest face in view (up to 4 people) |
| `1`-`4` | Turn blur on or off for person P1-P4 |
| `a` | Blur all faces |
| `u` | Blur unknown faces (people who aren't enrolled) |
| `m` | Switch between Gaussian blur and pixelate |
| `x` | Delete all enrolled people |
| `s` | Save a screenshot |
| `q` | Quit |

## How it works

1. **Detect:** YuNet finds every face in the frame.
2. **Recognize:** SFace turns each face into 128 numbers and compares them with the saved samples. A best score of 0.363 or higher counts as a match.
3. **Track:** Each face keeps its identity and speed. If the detector loses a face, the program predicts its position for up to 45 frames.
4. **Decide:** Each enrolled person has a blur switch.
5. **Blur:** The chosen faces are blurred or pixelated. The blurred area grows when a face moves fast or is lost.

## Limitations

This is a learning project, not a guaranteed privacy tool.

- Unknown faces stay clear by default, so a missed match can show a face. Press `u` to blur unknown faces too.
- Side angles, low light and fast movement can make detection or recognition fail.
- When people cross, the program can mix them up.
- If someone leaves the view, their box can stay on screen briefly.
- It works with a live webcam only, not video files.

## Privacy

Face samples are kept in memory and are gone when you quit. Nothing is saved to disk except the model files and any screenshots you take with `s`.

Ask people before you enroll or record them.

## Credits

The YuNet and SFace models come from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo).
