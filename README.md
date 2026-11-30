# 🥊 Fighter Analyzer

**Computer vision for UFC broadcasts.** One camera goes in. Tracked fighters, 3D bodies and fight statistics come out.

<p align="center">
  <img src="assets/rig-3d.gif" width="683" alt="Two 3D fighter bodies performing a double-leg takedown inside a wireframe cage, seen from the broadcast camera and then from orbit, side and top views" />
</p>
<p align="center"><sub>The 3D rig: each fighter's own fitted body, posed on every frame of a double-leg takedown (Makhachev vs Tsarukyan).
It starts from the broadcast camera's view, then orbits and switches to the side and top views. Everything here is rendered by the project. The broadcast itself isn't shown.</sub></p>

---

## 🎯 What it does

One command takes a single-camera UFC broadcast and produces:

- **who is who on every frame**: both fighters and the referee, including through clinches and ground work
- **2D skeletons and a 3D body** for each fighter
- **the camera and the cage** for every shot, and each fighter's **place on the mat**, with its uncertainty
- **events**: clinches, cage control, ground positions, distance
- **per-round statistics** graded against official UFCStats numbers

A full fight runs in about two hours on one RTX 4090.

<p align="center">
  <img src="assets/rig-views.png" width="820" alt="The same moment of the takedown shown in four views: broadcast camera, free orbit, side and top" />
</p>
<p align="center"><sub>One moment, four views. The rings on the mat show who is who (cyan and orange).</sub></p>

---

## ⚙️ How it works

```mermaid
flowchart LR
    V[Broadcast video] --> S[Shots, replays<br/>and round clock]
    S --> I[Fighter identity<br/>fighters + referee]
    I --> M[Masks through<br/>overlaps]
    M --> P[2D pose<br/>and gloves]
    P --> R[3D body rig]
    S --> C[Camera and<br/>cage geometry]
    C --> F[Floor positions<br/>with uncertainty]
    R --> F
    F --> E[Events: clinch, cage<br/>control, ground, range]
    E --> L[Fight library<br/>and statistics]
    R --> X[Renders and<br/>3D viewer]
    L --> G{{Graded against<br/>official UFCStats}}
```

The pipeline has 12 stages. Each stage reads only the outputs of the stages before it, writes its own metrics and
review sheets, and can be re-run and checked alone. Runs record their inputs, model hashes and output hashes, so a
result can be traced back to the exact build that made it.

- **Six fine-tuned models:** RF-DETR fighter and glove detectors, a mat segmenter, a cage-keypoint network, PMPose,
  and the SAM 3D Body decoder. They were trained on labelled UFC frames and public datasets.
- **Identity through clinches:** when two bodies overlap, boxes stop working. Segmentation masks separate the two
  fighters, and a small per-fight classifier on DINOv3 features says which one is which.
- **Speed:** the models run through ONNX Runtime and TensorRT (FP16) on the GPU. The pipeline refuses to fall back
  to the CPU silently.

<p align="center">
  <img src="assets/readout.png" width="520" alt="Readout panel: round 3, striking range, 4.8 feet apart, each fighter's distance to the fence, both measured" />
</p>
<p align="center"><sub>Per-frame readout for a striking exchange (Dern vs Jandiroba): distance apart, range, and each fighter's distance to the fence.</sub></p>

---

## 📊 Results

<p align="center">
  <img src="assets/results.png" width="860" alt="Bar charts: median 3D joint error fell from 6.2 to 4.9 cm; ground-contact pose errors fell from 21.0% to 9.7%" />
</p>

- **3D accuracy:** median joint error cut from **6.2 to 4.9 cm** on unseen sequences with multi-camera ground truth.
- **Ground contact:** fighters with a pose error during ground contact cut from **21.0% to 9.7%** in a blind test.
- **Identity:** **99.1%** in testing, and **141 of 142** checks on the final review sheets.
- **Control time:** within 20 seconds of the official figure on **90% of 208 fighter-rounds** (r = 0.985).

<p align="center">
  <img src="assets/control-time.png" width="560" alt="Scatter plot of measured against official control time per fighter-round, with most points inside a band of plus or minus 20 seconds" />
</p>
<p align="center"><sub>From the project's library report card on 30 Nov 2026, after the library grew to 37 fights: 284 fighter-rounds,
89% within 20 s of the official control time, r = 0.984. The shaded band is ±20 s.</sub></p>

---

## 🧪 How it's tested

- **2,700+ automated tests** (pytest).
- **Held-out fights**, plus **five locked exam fights** that are never used for tuning.
- **Official numbers as the reference:** the statistics are graded against UFCStats.
- **Review sheets** cover what a test can't judge, like identity in a scramble or a pose in contact. I grade those by hand.
- **A baseline to beat:** official statistics alone pick **61.7% of winners across 5,356 UFC bouts** (2016–2026).
  That's the bar the video-based round simulator has to clear.

---

## 🥋 Strike library and training app (in progress)

Alongside the pipeline there's a **3D strike library** of 80+ strikes and 30 combinations with
footwork. It was built from coaching videos and motion capture, and it feeds a striking training app and an
Unreal Engine 5 prototype.

<p align="center">
  <img src="assets/strike-library.gif" width="600" alt="A 3D fighter throws a cross, a head kick, a spinning back kick, a body kick and a front kick at a training dummy, at half speed" />
</p>
<p align="center"><sub>Five strikes from the library at half speed: cross, head kick, spinning back kick, body kick, front kick.</sub></p>

<p align="center">
  <img src="assets/strike-library.png" width="860" alt="Strike library viewer with a fighter in stance next to a dummy and a list of punches and kicks" />
</p>

<p align="center">
  <img src="assets/training-app.png" width="860" alt="Five phone screens of the striking training app: today's session, drill setup, a jab lesson, a four-week plan and progress" />
</p>
<p align="center"><sub>The training app, phone layout: today's session, drill setup, a lesson, a four-week plan, progress.</sub></p>

---

## 📈 Activity

<p align="center">
  <img src="assets/commit-activity.png" width="860" alt="Bar chart of commits per week in the main repository from September to November 2026" />
</p>

I built it with AI coding agents (Claude Code, Codex). I set the architecture, the stage contracts and the
acceptance criteria, label the data, and accept or reject every result.

---

## 🛠 Tech Stack

`Python` · `PyTorch` · `ONNX Runtime` · `TensorRT` · `OpenCV` · `RF-DETR` · `RTMPose` · `SAM 3` · `DINOv3` ·
`MuJoCo` · `three.js` · `pytest` · `FFmpeg` · `Unreal Engine 5`

---

> 🔒 Source code is private while the project is in development. Happy to walk through the code on a call.
>
> More of my work: [github.com/Gigisk](https://github.com/Gigisk)
