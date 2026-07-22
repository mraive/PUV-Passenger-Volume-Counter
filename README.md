# PUV Passenger Volume Counter with Drop-off Recognition

A low-cost real-time passenger counting system for Philippine PUVs built on Raspberry Pi 4.

## Features
- Real-time person detection using YOLOv8 nano
- Multi-object tracking via ByteTrack
- Occupancy classification — Konti, Sakto, Puno
- Offline Filipino speech recognition for "Para po" drop-off detection
- IIR Butterworth bandpass filter for audio noise reduction

## Hardware
- Raspberry Pi 4 Model B (2GB)
- USB webcam with built-in microphone (1080p)
- 7-inch HDMI display

## Software Requirements
- Raspberry Pi OS (64-bit, Bookworm)
- Python 3.11
- ultralytics, supervision, opencv-python
- vosk, pyaudio, numpy, scipy, pygame

## Installation
```bash
pip3 install ultralytics supervision opencv-python vosk pyaudio numpy scipy pygame --break-system-packages
```

## Usage
```bash
cd puv_system
python3 main.py
```

## Vosk Model
Download the Filipino language model from:
https://alphacephei.com/vosk/models
Look for: vosk-model-tl-ph-generic-0.6
Place it in the project folder as `/puv_system/model/`

## Notes
- YOLOv8 nano weights (yolov8n.pt) are downloaded automatically on first run
- No internet connection required during operation
- Set CAPACITY variable in main.py to match your PUV's passenger limit

## Authors
- Emmanuel A. Berenguer
- Cristian Dave R. Juan
- Bela S. Magno
- Marden Raive E. Mendoza (Programmer)
- Rechel V. Royales
- Krizzia Ann Dl. Sarmiento

Rizal Technological University — Department of Electronics Engineering
