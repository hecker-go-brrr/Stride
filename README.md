<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&height=110&color=0:010208,60:071436,100:3b0764&text=Stride&fontColor=dbeafe&fontSize=46&desc=real-time%20rehab%20exercise%20mirror&descAlignY=78&descSize=15" width="100%"/>

<img src="https://img.shields.io/badge/Python-3.11-a78bfa?style=for-the-badge&logo=python&logoColor=white&labelColor=02050f"/>
<img src="https://img.shields.io/badge/MediaPipe-pose%20%7C%20hands%20%7C%20face-3b82f6?style=for-the-badge&labelColor=02050f"/>
<img src="https://img.shields.io/badge/OpenCV-video-60a5fa?style=for-the-badge&logo=opencv&logoColor=white&labelColor=02050f"/>
<img src="https://img.shields.io/badge/Streamlit-UI-7c3aed?style=for-the-badge&logo=streamlit&logoColor=white&labelColor=02050f"/>

</div>

**Stride** helps people recovering from injuries or surgery do their rehab exercises correctly. It turns your webcam feed into a live stick figure of your body, hands and face, then compares your movement against a reference video and scores how closely you match.

## Features

- Real-time webcam capture with an overlaid stick figure (body, hands and face landmarks)
- Upload a reference exercise video and get a live **similarity score** as you follow along
- Sidebar toggles for body, hands and face overlays
- Offline video mode: process an uploaded clip into a side-by-side stick-figure video

## Quick start

```bash
git clone https://github.com/hecker-go-brrr/Stride.git
cd Stride
python3.11 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run RunThis.py
```

| Script | What it does |
| --- | --- |
| `RunThis.py` | Main app: webcam mirror plus similarity scoring against a reference video |
| `WebCamStickFig.py` | Webcam-only stick-figure tracker (body, hands, face) |
| `VidUploadStickFig.py` | Upload a video and render a side-by-side stick-figure version |

## How it works

```text
webcam / video ──► OpenCV frame ──► MediaPipe (Pose · Hands · FaceMesh)
                                          │
                                 normalized landmarks
                                          │
                 ┌────────────────────────┴───────────────────────┐
           draw stick figure                          compare to reference landmarks
                 │                                                │
                 └──────────────► Streamlit UI ◄──── similarity %─┘
```

A full write-up is in [`README.pdf`](./README.pdf).
