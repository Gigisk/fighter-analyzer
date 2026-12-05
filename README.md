# 🥊 Fighter Analyzer

**Computer vision for UFC broadcasts.** One camera goes in. Tracked fighters, 3D bodies and fight statistics come out.

https://github.com/user-attachments/assets/0cade55f-c84c-479f-b0c3-6c33aed0ce68

<p align="center"><sub>▶ The 35-second demo (muted): skeletons, then the same fighters rebuilt in 3D, a camera move no broadcast camera
could make, a fight read as it happens, and the results. Everything shown is rendered by the project; the broadcast
itself isn't shown. Also <a href="https://www.linkedin.com/feed/update/urn:li:activity:7534681942190080000/">on LinkedIn</a>.</sub></p>

<p align="center">
  <img src="assets/best-moments.gif" width="600" alt="Pairs of 3D fighter bodies trading punches on a plain mat inside a cage: Blaydes vs Hokit from the broadcast camera's position and again with the camera moved, then Holloway vs Poirier, Nurmagomedov vs McGregor and Volkanovski vs Lopes" />
</p>
<p align="center"><sub>Four striking exchanges rebuilt in 3D from single-camera broadcasts, seen from where the broadcast camera stood; the
first is replayed with the camera moved to the side. The moments were picked by measurement (one live shot, both
fighters fully in view, strikes thrown, the steadiest 3D in the final build), then checked frame by frame against the
broadcast. Everything here is rendered by the project: the broadcast isn't shown, and the mat is drawn plain.</sub></p>

<p align="center">
  <img src="assets/camera-lift.gif" width="360" alt="Two 3D fighter bodies trading punches on a plain gridded mat; the camera starts where the broadcast camera stood, then cranes up and circles round to the far side of the fighters" />
</p>
<p align="center"><sub>With both fighters rebuilt in 3D, the camera can go anywhere. Blaydes vs Hokit: the shot starts at the broadcast
camera's own position, then cranes up and round to the far side of the fighters, a view no broadcast camera had.</sub></p>

---

## 🎯 What it does

One command takes a single-camera UFC broadcast and produces:

- **who is who on every frame**: both fighters and the referee, including through clinches and ground work
- **2D skeletons and a 3D body** for each fighter
- **the camera and the cage** for every shot, and each fighter's **place on the mat**, with its uncertainty
- **events**: strikes, kicks, knees, clinches, cage control, takedowns, ground positions, distance
- **per-round statistics** graded against official UFCStats numbers

A full five-round fight runs in under two hours on one RTX 4090.

<p align="center">
  <img src="assets/rig-3d.gif" width="683" alt="Two 3D fighter bodies performing a double-leg takedown inside a wireframe cage, seen from the broadcast camera and then from orbit, side and top views" />
</p>
<p align="center"><sub>Grappling is the hard case: a double-leg takedown (Makhachev vs Tsarukyan), each fighter's own fitted body on every frame,
from the broadcast camera's view, then orbit, side and top.</sub></p>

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
    F --> E[Events: strikes, clinch,<br/>takedowns, ground, range]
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
- **Bodies that stay physical:** where two fighters press together, a MuJoCo contact pass keeps the bodies from
  passing through each other.
- **Speed:** the models run through ONNX Runtime and TensorRT (FP16) on the GPU. The pipeline refuses to fall back
  to the CPU silently.

<p align="center">
  <img src="assets/readout.png" width="520" alt="Readout panel: round 3, striking range, 4.8 feet apart, each fighter's distance to the fence, both measured" />
</p>
<p align="center"><sub>Per-frame readout for a striking exchange (Dern vs Jandiroba): distance apart, range, and each fighter's distance to the fence.</sub></p>

---

## 👊 Strike recognition

Every punch, kick and knee is found, named and counted from the 3D bodies.

| What | Result | Checked against |
|---|---|---|
| Strikes thrown standing, per fighter-round | **83.3%** within 15% or 3 strikes (35 of 42 rounds) | official counts, five sealed exam fights |
| The same, on ten fights never used for tuning | **81.6%** | official counts |
| Leg kicks per fighter | rank agreement **0.95** | official leg strikes, 24 fighter-fights |
| Kind of kick (round, teep, oblique, spinning) | **81%** right | hand-checked kicks of fighters it never saw |
| Kind of punch (straight, hook, uppercut) | **78%** right | 179 hand-named punches |
| Head or body | **91%** right | hand-checked punches |

<sub>From the project's review log, 30 Nov 2026.</sub>

**Teaching the strike reader without labels.** The punch scorer first learned from a boxing dataset with labelled
punches. Hand-labelling more punches made it worse. The fix needed no labels at all: UFCStats publishes every
fighter's strike attempts per round, so the scorer was taught to make each round's picks add up to the official count
(learning from label proportions), with the decision threshold fitted on the training fights only. Scored once on
the sealed exam, the strike count went from **78.6% to 83.3%** of rounds within the mark, past the 80% target.

---

## 📊 Results

<p align="center">
  <img src="assets/results.png" width="860" alt="Bar charts: median 3D joint error fell from 6.2 to 4.9 cm; ground-contact pose errors fell from 21.0% to 9.7%" />
</p>

- **3D accuracy:** median joint error cut from **6.2 to 4.9 cm** on unseen sequences with multi-camera ground truth.
- **Ground contact:** fighters with a pose error during ground contact cut from **21.0% to 9.7%** in a blind test.
- **Identity:** **99.1%** in testing, and **141 of 142** checks on the final review sheets.
- **Control time:** within 20 seconds of the official figure on **90% of 208 fighter-rounds** (r = 0.985).
- **Takedowns landed:** exactly right on **83%** of the sealed exam's rounds.

<p align="center">
  <img src="assets/control-time.png" width="560" alt="Scatter plot of measured against official control time per fighter-round, with most points inside a band of plus or minus 20 seconds" />
</p>
<p align="center"><sub>From the project's library report card on 30 Nov 2026, after the library grew to 37 fights: 284 fighter-rounds,
89% within 20 s of the official control time, r = 0.984. The shaded band is ±20 s.</sub></p>

### Still hard

- **Did it land?** One camera often hides the glove on the face. Ranking a landed punch above a blocked or missed one
  works about two times in three; the broadcast's own replays are being matched in as second camera views.
- **Lined-up camera angles:** when the camera looks along the line between the fighters, far fewer punches are found
  than from the side.
- **Picking winners:** official statistics alone pick **61.7% of winners across 5,356 UFC bouts** (2016–2026), close to
  the betting favourite's ~63%. Beating that with video needs hundreds of fights per division, so the library is
  growing one division at a time.

---

## 🧪 How it's tested

- **2,940 automated tests** in the pipeline (pytest), and 681 more in the strike library and game.
- **Held-out fights**, plus **five sealed exam fights** that are never used for tuning and are scored only at milestones.
- **Official numbers as the reference:** the statistics are graded against UFCStats.
- **Review sheets** cover what a test can't judge, like identity in a scramble or a pose in contact. I grade those by hand.
- **A baseline to beat:** the 61.7% winner baseline above is walk-forward: each year is predicted by a model fitted
  only on the years before it.

---

## 🥋 Strike library, game and training app (in progress)

Alongside the pipeline there's a **3D strike library** of 80+ strikes and 29 punch combinations with footwork, plus
kickboxing combinations. It was built from coaching videos and motion capture, and it feeds a striking training app and
an Unreal Engine 5 prototype. Every clip passes an automated **body gate** before it's shown: no joint past its limit,
no limb through the target or the floor, feet that stay planted, and strikes that land on the target's surface.

<p align="center">
  <img src="assets/kick-combos.gif" width="600" alt="A 3D fighter throws jab-cross-body kick, lead hook-body kick and cross-knee at a training dummy" />
</p>
<p align="center"><sub>Kickboxing combinations: jab, cross, body kick; lead hook, body kick; cross, knee. Each strike is entered so its
hips and thigh move at the real fighter's own pace (a gate check fails any join faster than 1.25× the strike alone).</sub></p>

<p align="center">
  <img src="assets/showcase-strikes.gif" width="600" alt="A 3D fighter throws a 540 kick, a tornado kick, a cartwheel kick and a flying knee at a training dummy" />
</p>
<p align="center"><sub>The hard ones: 540 kick, tornado kick, cartwheel kick, flying knee.</sub></p>

<p align="center">
  <img src="assets/strike-library.gif" width="600" alt="A 3D fighter throws a cross, a head kick, a spinning back kick, a body kick and a front kick at a training dummy, at half speed" />
</p>
<p align="center"><sub>Five strikes from the library at half speed: cross, head kick, spinning back kick, body kick, front kick.</sub></p>

<p align="center">
  <img src="assets/training-app.png" width="860" alt="Five phone screens of the striking training app: today's session, drill setup, a jab lesson, a four-week plan and progress" />
</p>
<p align="center"><sub>The training app, phone layout: today's session, drill setup, a lesson, a four-week plan, progress.</sub></p>

---

## 🧠 Skills this project shows

- **Computer vision:** detection, tracking and re-identification through occlusion; segmentation; keypoints; camera
  calibration from the cage and the mat; single-view 3D human reconstruction.
- **Machine learning:** fine-tuning detectors and a 3D body decoder; weak supervision from official counts; calibration;
  gradient-boosted and graph-network classifiers; honest evaluation with held-out and sealed exam fights.
- **3D and physics:** a per-fighter body rig, contact handled with MuJoCo, a three.js viewer, animation retargeting and
  inverse kinematics for the strike library, an Unreal Engine 5 prototype.
- **Performance engineering:** TensorRT FP16 engines, GPU scheduling and profiling, a full fight in under two hours.
- **Data and statistics:** UFCStats ingestion, per-round grading, walk-forward prediction, bootstrap intervals.
- **Software engineering:** a 12-stage pipeline with contracts and provenance, ~3,600 tests, reproducible runs.
- **Working with AI agents:** I plan the work and the acceptance criteria; coding agents implement; every result is
  checked against ground truth before it's kept.

---

## 📈 Activity

<p align="center">
  <img src="assets/commit-activity.png" width="860" alt="Bar chart of commits per week in the main repository from September to November 2026" />
</p>

I built it with AI coding agents (Claude Code, Codex). I set the architecture, the stage contracts and the
acceptance criteria, label the data, and accept or reject every result.

---

## 🛠 Tech Stack

`Python` · `PyTorch` · `ONNX Runtime` · `TensorRT` · `OpenCV` · `RF-DETR` · `RTMPose` · `SAM 3` · `SAM 3D Body` ·
`DINOv3` · `MuJoCo` · `scikit-learn` · `Polars` · `three.js` · `Playwright` · `pytest` · `FFmpeg` · `Unreal Engine 5`

---

> 🔒 Source code is private while the project is in development. Happy to walk through the code on a call.
>
> More of my work: [github.com/Gigisk](https://github.com/Gigisk)
