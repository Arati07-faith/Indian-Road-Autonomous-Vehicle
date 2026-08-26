# Indian Road Autonomous Vehicle

**Adaptive Path Planning & Collision Avoidance for Autonomous Vehicles on Unstructured Indian Roads**

A single, integrated **Three.js** 3D simulation of a self-driving car that follows a road, senses the objects around it, *predicts* how each one will behave, and steers a **collision-free** path through three chaotic Indian traffic scenarios — village, market, and highway.

> Smart India Hackathon — Problem **26037** (Organisation: **MathWorks**) · Category: Software · Theme: Robotics & Drones

---

## Table of contents

- [The problem](#the-problem)
- [What it does](#what-it-does)
- [The autonomy pipeline](#the-autonomy-pipeline)
- [Scenarios](#scenarios)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Controls](#controls)
- [On-screen HUD & overlays](#on-screen-hud--overlays)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Configuration & tuning](#configuration--tuning)
- [Team roles](#team-roles)
- [Limitations & roadmap](#limitations--roadmap)

---

## The problem

Indian roads are **unstructured**: no reliable lane markings, mixed traffic (cows, pedestrians, auto-rickshaws, carts, bikes, buses), potholes, and unpredictable movement. Classical lane-following autonomy breaks down here.

This project demonstrates an autonomy stack that reasons about **drivable free space** rather than painted lanes, classifies each hazard by its *behaviour*, predicts where it is going, and continuously re-plans a safe corridor around it — all rendered live in 3D.

## What it does

- 🛣️ **Drives itself** around a closed loop road built from a smooth spline, using a Frenet (`s`, `d`) coordinate frame instead of lane lines.
- 👁️ **Senses** nearby objects and static obstacles (including buildings) within a forward sensor fan.
- 🔮 **Predicts** each object's near-future motion as a growing "danger bubble" whose shape depends on the object's category (static / erratic / linear).
- 🧭 **Plans** a collision-free path by sampling many lateral corridors and picking the lowest-cost one via space-time collision checks.
- 🛞 **Controls** a kinematic-bicycle car with pure-pursuit steering, a longitudinal speed controller, and category-aware **Automatic Emergency Braking (AEB)**.
- 🏙️ Runs across **three distinct scenarios** with procedurally textured roads, scenery, and a full telemetry HUD — no external art assets.

## The autonomy pipeline

Every frame, the ego vehicle runs a five-stage loop (`src/main.js`):

```
        ┌───────────────┐   tracks   ┌───────────────┐   danger    ┌──────────────┐
 world →│  PERCEPTION   │──────────► │  PREDICTION   │──bubbles──► │   PLANNER    │
        │  "the Eyes"   │            │"the Imagination"            │"the Reflexes"│
        └───────────────┘            └───────────────┘            └──────┬───────┘
                                                                  chosen │ corridor
                                                                         ▼
                          ┌───────────────┐   commands   ┌──────────────────────────┐
                          │ ROAD / WORLD  │◄─────────────│  VEHICLE CONTROL         │
                          │ (Frenet frame)│              │  bicycle + pure-pursuit  │
                          └───────────────┘              │  + longitudinal + AEB    │
                                                          └──────────────────────────┘
```

1. **Perception** — casts a forward field-of-view fan, returns tracked objects and static colliders in range.
2. **Prediction** — turns each track into a time-growing danger bubble; erratic objects (pedestrians/bikes) grow fastest, linear objects (cars/trucks) drift forward along their velocity.
3. **Planner (Dynamic Corridor)** — samples 21 lateral offsets from the centreline, runs space-time collision checks against the predicted bubbles, and selects the minimum-cost corridor.
4. **Vehicle control** — tracks the chosen corridor with pure-pursuit steering; a longitudinal controller and AEB handle speed and hard stops.
5. **Road / world model** — the Frenet road provides the `s`/`d` frame that lets every other stage reason in road-relative terms; obstacles step forward for the next frame.

## Scenarios

Switch live with keys **1 / 2 / 3** or the top-bar buttons.

| # | Scenario | Character | Hazard cast |
|---|----------|-----------|-------------|
| 1 | **Village Road** | Gentle curves, open fields | A cow in the lane, a crossing pedestrian, a slow auto-rickshaw, a pothole, a wandering bike |
| 2 | **Crowded Market** | Narrow & dense, *no centre line* | Parked carts, wandering pedestrians, a slow rickshaw, a barrier — tight clearances everywhere |
| 3 | **Highway Merge** | Fast & wide | Overtaking trucks and buses, faster cars, and one **stalled car** that forces a lane change |

Each scenario is a closed loop, so the demo runs indefinitely. Object placement is deterministic, so every reset is identical.

## Tech stack

| | |
|---|---|
| **Rendering** | [Three.js](https://threejs.org/) `^0.169` (WebGL) |
| **Build / dev server** | [Vite](https://vitejs.dev/) `^5.4` |
| **Language** | Vanilla JavaScript (ES modules) — no framework |
| **Assets** | 100% procedural (canvas-generated textures, code-built meshes) — nothing to download |

## Getting started

**Prerequisites:** [Node.js](https://nodejs.org/) 18+ and npm.

```bash
# 1. install dependencies
npm install

# 2. start the dev server (hot-reload)
npm run dev
```

Then open the URL Vite prints (default **http://localhost:5173**).

Production build:

```bash
npm run build     # bundle into dist/
npm run preview   # serve the built bundle locally
```

## Controls

The car is on **autopilot** by default — just watch it drive. You can also take over at any time.

| Input | Action |
|-------|--------|
| **W A S D** / **Arrow keys** | Manually override steering & speed |
| **P** | Pause / resume |
| **R** | Reset the current scenario |
| **1 / 2 / 3** | Switch scenario (Village / Market / Highway) |
| **C** | Cycle camera |

**Camera views** (bottom bar): `Chase` · `Top-down` · `Orbit` · `Driver`.

**Autopilot** can be toggled off with the checkbox in the *Sim* control group to drive fully manually.

## On-screen HUD & overlays

- **Left panel — telemetry:** current maneuver state (e.g. `CRUISE`), speedometer (km/h), throttle/brake and steering gauges, lateral offset, objects-tracked count, and nearest hazard.
- **Right panel — perception & prediction feed:** a live list of tracked objects with their category, plus a colour legend.
- **Overlay toggles** (bottom bar) let you show/hide the internal reasoning of the AV:
  - **Sensor** — the forward field-of-view / free-space fan.
  - **Danger bubbles** — predicted object footprints, coloured by category:
    🟠 static/slow · 🔴 erratic · 🔵 linear.
  - **Candidate paths** — all the lateral corridors the planner is evaluating.
  - **Chosen path** — the winning corridor the car is actually following.

## How it works

**Frenet road model.** The road is a closed Catmull-Rom spline sampled into an arc-length table, giving every point a station `s` (distance along the road) and offset `d` (lateral distance from the centreline). Planning and prediction happen in this `(s, d)` frame, so the car reasons about *free space*, not lane markings — the key to handling "unstructured" roads.

**Category-based prediction.** Each object type maps to a behaviour category (see the catalogue in `config.js`). Over a short horizon the predictor inflates a "danger bubble" around each object: **static** objects barely grow, **erratic** objects (pedestrians, two-wheelers) grow quickly in all directions, and **linear** objects (cars, buses, trucks) drift forward along their heading.

**Dynamic Corridor planner.** The planner samples a fan of lateral offsets from the centreline, builds a smooth candidate path for each, and runs **space-time collision checks** against the predicted bubbles. Candidates are scored on a weighted cost (safety clearance, centre-seeking, smoothness/hysteresis, and a speed incentive that rewards overtaking a slow leader). The lowest-cost, collision-free corridor wins.

**Vehicle control & AEB.** A kinematic **bicycle model** integrates the car's motion; **pure-pursuit** steering tracks the chosen corridor; a longitudinal controller manages cruise/follow speed. If a collision becomes imminent, **category-aware Automatic Emergency Braking** applies — more cautious around erratic hazards than around predictable linear traffic.

## Project structure

```
.
├── index.html              # HUD markup + canvas; app entry
├── package.json
├── vite.config.js
└── src/
    ├── main.js             # bootstrap, render loop, cameras, scenario loader
    ├── config.js           # central tuning params + object catalogue
    ├── world/
    │   ├── Road.js         # Frenet road model + procedural road mesh
    │   ├── scenarios.js    # the three scenario definitions
    │   ├── Obstacles.js    # obstacle actors + their motion models
    │   ├── Scenery.js      # ground, buildings (with colliders), trees, clutter
    │   └── textures.js     # procedural canvas textures (asphalt / earth / dashes)
    ├── vehicle/
    │   └── Vehicle.js      # kinematic bicycle + pure-pursuit + longitudinal/AEB
    ├── av/
    │   ├── Perception.js   # sensing & tracking          — "the Eyes"
    │   ├── Prediction.js   # danger-bubble prediction     — "the Imagination"
    │   └── Planner.js      # Dynamic Corridor planner      — "the Reflexes"
    ├── ui/
    │   ├── HUD.js          # telemetry & perception panels
    │   ├── Debug.js        # 3D overlays (fan, bubbles, corridors, path)
    │   └── hud.css         # HUD styling
    └── util/
        └── math.js         # small math helpers
```

## Configuration & tuning

All simulation parameters live in **`src/config.js`** (units: metres, seconds, radians). Highlights you can tweak:

- `road` — drivable width, shoulder, centreline resolution.
- `vehicle` — top speed (`maxSpeed` 16.5 m/s ≈ 60 km/h), steering limits, accel/decel, look-ahead.
- `perception` — sensor range (42 m) and field of view (~112°).
- `prediction` — horizon (3 s) and per-category bubble growth/drift.
- `planner` — number of candidate corridors (21), planning horizon (22 m), and the cost weights (`wSafety`, `wCenter`, `wChange`, `wSpeed`, …).

The `OBJECT_TYPES` table at the bottom of `config.js` is the object catalogue — label, icon, behaviour **category**, physical radius, colour, and height for every hazard type.

## Team roles

The stack is split into five subsystems, mirroring the "member" hats annotated in the source:

| Hat | Subsystem | Where |
|-----|-----------|-------|
| 👁️ The Eyes | Perception — sensing & tracking | `src/av/Perception.js` |
| 🔮 The Imagination | Prediction — danger bubbles | `src/av/Prediction.js` |
| 🧭 The Reflexes | Planning — Dynamic Corridor | `src/av/Planner.js` |
| 🛞 The Body | Vehicle control — bicycle + pure-pursuit + AEB | `src/vehicle/Vehicle.js` |
| 🗺️ The Stage | Road / world model, scenarios & integration | `src/world/*`, `src/main.js` |

## Limitations & roadmap

- This is a **prototype simulation** for demonstration — a kinematic (not dynamic) vehicle model, simplified sensor and prediction models, and scripted obstacle motion.
- Prediction is category-heuristic rather than learned; a natural next step is a data-driven trajectory predictor.
- Roads are closed test loops rather than real map geometry.

---

*Built for Smart India Hackathon 2025 · Problem 26037 (MathWorks) — a 3D prototype of adaptive path planning and collision avoidance on unstructured Indian roads.*
