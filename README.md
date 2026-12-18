LINK FOR THE PRESENTATION VIDEO: https://www.youtube.com/watch?v=wJ5IP4haXb8 

# UAV Collision Detection Using Random Forest and PX4–Gazebo

A simulation-based UAV obstacle-proximity detection project integrating **PX4 SITL**, **Gazebo**, **MAVSDK**, Python, and a scikit-learn Random Forest classifier. The repository contains the experimental datasets, trained models, Gazebo/PX4 data-collection scripts, live inference scripts, and evaluation outputs.

> **Important scope clarification:** The currently used live model is a distance-based classifier. It estimates whether the UAV is within a configured 1.5 m centre-to-centre distance of the obstacle. It does not predict a future collision, estimate time-to-collision, or command the flight controller to avoid an obstacle. The labels used for the final model are generated from the same distance rule, so high agreement demonstrates learning/reproduction of that rule, not independent collision-prediction capability or real-world flight safety.

## 1. Repository contents

```text
UAV-Collision-Detection/
├── data/
│   ├── experiments/                 # Eight directional/proximity experiments
│   ├── live_experiments/             # Live detector logs and evaluation CSVs
│   ├── combined_uav_collision_dataset.csv
│   ├── dataset_labeled.csv
│   └── other exploratory/validation datasets
├── models/
│   ├── box_obstacle.sdf              # 1 m × 1 m × 1 m static red box
│   ├── direction_invariant_rf.joblib # Model used by live detector
│   ├── direction_independent_rf.joblib
│   ├── predictive_collision_rf.joblib # Experimental model; not used live
│   └── uav_collision_random_forest.joblib
├── reports/                          # Evaluation CSVs and plots
├── scripts/
│   ├── gazebo_live_receiver.py       # Gazebo poses → UDP JSON
│   ├── live_collision_detector.py    # UDP → distance → Random Forest
│   ├── gazebo_recorder.py            # Record Gazebo poses for offline dataset
│   ├── collect_telemetry.py          # Record PX4/MAVSDK telemetry
│   ├── merge_dataset.py              # Timestamp-match telemetry and Gazebo
│   ├── combine_all_datasets.py       # Combine eight scenario datasets
│   ├── train_direction_invariant_rf.py
│   ├── evaluate_live_detection.py
│   └── additional diagnostics/experiments
├── test_connection.py
├── gazebo_log.txt
└── .gitignore
```

The project was developed and tested in an Ubuntu 22.04 / Python 3.10 / PX4 SITL / Gazebo environment. Gazebo Python imports in the recorder and receiver are specifically `gz.transport13` and `gz.msgs10`; use a Gazebo installation that provides those Python modules (Gazebo Harmonic generation). Gazebo and PX4 package installation can vary with the PX4 release, so follow the official PX4 installation instructions for the selected release rather than mixing Gazebo distributions.

## 2. System requirements

- Ubuntu 22.04 (recommended; native Ubuntu is preferred over WSL for Gazebo graphics and simulation).
- Git and basic build tools.
- PX4-Autopilot with the Gazebo SITL target `gz_x500` working.
- Gazebo Harmonic-compatible Python bindings: `gz.transport13` and `gz.msgs10`.
- Python 3.10 and `python3.10-venv`.
- MAVSDK Python package for PX4 telemetry collection.
- A desktop session capable of running Gazebo if using the GUI.

### Install PX4 and its simulation dependencies

Follow the official PX4 Ubuntu setup guide for the PX4 release being installed:

- PX4 documentation: https://docs.px4.io/main/en/dev_setup/dev_env.html
- Gazebo simulation documentation: https://docs.px4.io/main/en/sim_gazebo_gz/

Clone PX4 and install its documented dependencies using the PX4-provided setup script/documentation. Then verify the simulator starts:

```bash
cd ~/PX4-Autopilot
make px4_sitl gz_x500
```

The first build may take several minutes. Keep this terminal running while testing. Confirm that the Gazebo world opens and the `x500` vehicle appears. The project scripts expect the Gazebo world name `default`, vehicle model name `x500_0`, obstacle model name `box_obstacle`, and pose topic `/world/default/pose/info`.

Check the topic:

```bash
gz topic -l | grep '/world/default/pose/info'
```

Inspect messages if needed:

```bash
gz topic -e -t /world/default/pose/info
```

If the topic/world/model names differ in your PX4/Gazebo version, update the constants in `scripts/gazebo_live_receiver.py` and `scripts/gazebo_recorder.py` to match the running simulation.

## 3. Get the repository

```bash
git clone https://github.com/Mamba-out9/UAV-Collision-Detection.git
cd UAV-Collision-Detection
```

Alternatively, download the repository ZIP from GitHub and extract it.

## 4. Create the Python environment

Use Python 3.10, which was used for the development environment:

```bash
sudo apt update
sudo apt install -y python3.10 python3.10-venv python3-pip git
cd ~/UAV-Collision-Detection
python3.10 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

Install the Python dependencies:

```bash
python -m pip install numpy pandas scikit-learn==1.7.2 joblib mavsdk
```

The saved scikit-learn model was created with scikit-learn **1.7.2**. Keep that version when loading the committed `.joblib` model. Loading a scikit-learn pickle/joblib artifact with a different scikit-learn version can produce compatibility warnings or failures. `joblib` files are pickle-based: only load model files from a trusted source.

Verify the main imports:

```bash
python -c "import numpy, pandas, sklearn, joblib, mavsdk; print('numpy', numpy.__version__); print('pandas', pandas.__version__); print('scikit-learn', sklearn.__version__); print('MAVSDK import OK')"
```

The Gazebo bindings are supplied by the Gazebo installation, not by the ordinary PyPI dependency list. Verify them with the system Python/environment used by Gazebo:

```bash
python -c "from gz.transport13 import Node; from gz.msgs10.pose_v_pb2 import Pose_V; print('Gazebo Python bindings OK')"
```

If this import fails, resolve the Gazebo Python environment/PYTHONPATH for your Gazebo installation before running the Gazebo scripts. Do not install a random `gz` PyPI package as a substitute for the system Gazebo bindings.

## 5. Understand the model

The live detector loads:

```text
models/direction_invariant_rf.joblib
```

The artifact metadata in the repository identifies:

- Model: `center_distance_random_forest`
- Algorithm: `RandomForestClassifier`
- Number of trees: 500
- Input feature: `center_distance`
- Geometric risk distance: 1.5 m
- Probability decision threshold: 0.5
- Random state: 42
- Target column: `collision_risk_label`

The distance is calculated from the UAV and obstacle centre coordinates:

\[
d = \sqrt{(x_o-x_u)^2+(y_o-y_u)^2+(z_o-z_u)^2}
\]

The model outputs the probability of class 1 (RISK). The live script reports RISK when this probability is at least 0.5. The geometric reference used in the log is RISK when `center_distance <= 1.5` metres.

The obstacle SDF in `models/box_obstacle.sdf` describes a static 1 m cube, initially centred at `(3, 0, 0.5)` in Gazebo world coordinates. Its pose is part of the experiment setup; the model's 1.5 m rule is based on centre-to-centre distance, not surface-to-surface clearance.

## 6. Run live collision detection

The live system uses two Python processes. Start PX4/Gazebo first, then the receiver, then the detector. The receiver subscribes to Gazebo's pose topic and forwards UAV/obstacle positions as JSON over UDP to `127.0.0.1:5005`. The detector binds to that UDP port, calculates distance, runs the Random Forest, prints status, and records a CSV.

### Terminal 1 — Start PX4 SITL and Gazebo

```bash
cd ~/PX4-Autopilot
make px4_sitl gz_x500
```

Ensure the world and obstacle are present. The project expects `box_obstacle` to exist in the world. The model file is supplied at `models/box_obstacle.sdf`; insert it into the running world using Gazebo's model insertion workflow if it is not already present. Confirm the exact entity name is `box_obstacle`.

### Terminal 2 — Start the Gazebo-to-UDP receiver

The repository receiver uses Gazebo Harmonic Python modules. In the development setup it was run with the system Python and protobuf implementation override:

```bash
cd ~/UAV-Collision-Detection
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python /usr/bin/python3 -u scripts/gazebo_live_receiver.py
```

Expected startup text includes the topic `/world/default/pose/info` and UDP destination `127.0.0.1:5005`. It prints a status line every 100 received samples. If it reports that it cannot subscribe, check the topic and Gazebo Python imports.

### Terminal 3 — Start the live detector

```bash
cd ~/UAV-Collision-Detection
source venv/bin/activate
python -u scripts/live_collision_detector.py
```

Expected output identifies the model, feature, 500 estimators, 1.5 m risk distance, and 0.5 probability threshold. When telemetry arrives, it prints distance, UAV/obstacle positions, Random Forest result, and geometric reference. Stop with `Ctrl+C`.

The live CSV is saved automatically under:

```text
data/live_experiments/live_detection_YYYYMMDD_HHMMSS.csv
```

Each row contains timestamp, UAV and obstacle coordinates, relative offsets, horizontal and 3D centre distance, RF prediction, RF risk probability, and geometric reference.

### Troubleshooting live execution

- **No packets / detector waits:** ensure PX4 and Gazebo are running, the receiver is running, and the receiver sees both named entities.
- **Receiver cannot subscribe:** check `gz topic -l`, the world name, topic name, and Gazebo Python module versions.
- **Missing UAV or obstacle:** inspect entity names in `/world/default/pose/info`; scripts require `x500_0` and `box_obstacle`.
- **Port conflict:** UDP port 5005 must be available. Stop older receiver/detector processes before restarting.
- **Model not found:** run from the cloned repository; the detector resolves the model path relative to its own script location.
- **Protobuf compatibility:** the documented receiver command sets `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` and uses `/usr/bin/python3`, matching the development setup. If your Gazebo bindings live in a different Python environment, adapt the interpreter while ensuring it can import both Gazebo modules.

## 7. Reproduce offline dataset generation

The repository already includes the collected experiment CSVs and the combined dataset. Re-running data collection is optional if you only want to inspect, retrain, or run inference with the committed data/model.

The eight scenario names used by the recorder and dataset scripts are:

```text
west, north, east, south,
east_proximity, north_proximity, south_proximity, west_proximity
```

### 7.1 Record Gazebo positions

With PX4/Gazebo running and the obstacle present, in one terminal run (replace the scenario each time):

```bash
cd ~/UAV-Collision-Detection
source venv/bin/activate
python scripts/gazebo_recorder.py east
```

The recorder subscribes to `/world/default/pose/info` and writes:

```text
data/experiments/east/gazebo_positions.csv
```

Stop with `Ctrl+C`. Repeat for each scenario name. Each scenario needs a matching MAVSDK telemetry CSV in the same directory named `mavsdk_positions.csv` before merging.

### 7.2 Collect MAVSDK telemetry

`scripts/collect_telemetry.py` records PX4 position and velocity for 60 seconds by default, connecting to `udpin://0.0.0.0:14540`. Its default output is `data/uav_telemetry.csv`. The script is a general telemetry collector; it does not automatically create the per-scenario `mavsdk_positions.csv` files expected by `merge_dataset.py`. Use the project's scenario collection workflow/scripts and place the correctly formatted per-scenario MAVSDK data at the expected path before merging.

A separate connectivity smoke test is available:

```bash
python test_connection.py
```

or:

```bash
python scripts/test_connection.py
```

It waits for PX4 connection and prints one position/velocity sample. Start PX4 SITL first.

### 7.3 Merge the two data streams

For each scenario, `scripts/merge_dataset.py` expects:

```text
data/experiments/<scenario>/gazebo_positions.csv
data/experiments/<scenario>/mavsdk_positions.csv
```

Run:

```bash
python scripts/merge_dataset.py east
```

Repeat for all eight scenario names. The script uses nearest timestamp matching with a 0.05 s tolerance and creates `uav_collision_dataset.csv` in the scenario folder. It labels `collision_risk_label` using a 1.5 m obstacle-distance threshold.

**Portability note:** `scripts/merge_dataset.py` currently sets `PROJECT_DIR` to `/home/blackmamba09/uav_collision_project`. That is specific to the original developer's machine. On another computer, change that line to a portable path based on the script location, e.g. `PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`, before running the script. The committed pre-generated datasets do not require this step for model inference.

### 7.4 Combine scenario datasets

After all eight scenario files have been generated:

```bash
python scripts/combine_all_datasets.py
```

This creates/overwrites:

```text
data/combined_uav_collision_dataset.csv
```

## 8. Retrain the live Random Forest

The final live model is trained by:

```bash
cd ~/UAV-Collision-Detection
source venv/bin/activate
python scripts/train_direction_invariant_rf.py
```

This script reads `data/combined_uav_collision_dataset.csv`, reconstructs `center_distance` from `horizontal_distance` and `dz`, checks existing labels against the 1.5 m distance rule, performs leave-one-proximity-scenario-out validation for the four proximity scenarios, saves out-of-fold predictions to `data/rf_center_distance_oof.csv`, then fits the final model on all available rows and overwrites `models/direction_invariant_rf.joblib`.

The training configuration is 500 trees, `max_depth=4`, `min_samples_leaf=2`, `random_state=42`, and `n_jobs=-1`. The live detector requires the saved artifact to contain `model`, `features`, `threshold`, and `decision_threshold`, with `features == ['center_distance']`.

## 9. Evaluate saved live experiments

After collecting live detector CSV files, run:

```bash
python scripts/evaluate_live_detection.py
```

It reads files matching `data/live_experiments/live_detection_*.csv`, compares `rf_prediction` with `geometric_reference`, prints overall and directional metrics plus a confusion matrix, and writes:

```text
data/live_experiments/combined_live_evaluation.csv
```

**Evaluation caution:** This evaluator compares the RF output to the geometric 1.5 m reference, not to independently observed collisions. If you evaluate logs that were also used during model development or generated from the same rule, the scores are not an independent test of real-world collision prediction. The script's filename glob may also include previously generated combined/derived logs only if they match `live_detection_*.csv`; review the input file list to avoid accidental duplicate evaluation.

## 10. Results included in this repository

The development experiments previously reported the following live evaluation after tests in all four horizontal directions:

- 12 CSV files and 3,631 samples.
- Accuracy: 1.0000.
- Precision: 1.0000.
- Recall: 1.0000.
- F1-score: 1.0000.
- Confusion matrix: 2,184 SAFE samples correctly classified SAFE; 1,447 RISK samples correctly classified RISK; zero errors.

These are reported project-run results, not a guarantee that a fresh run will produce identical numbers. They represent agreement with the geometric threshold reference and must be interpreted with the limitation described above. The repository's `reports/` directory contains additional results and plots from earlier model variants and experiments; those variants are not all used by the current live pipeline.

## 11. Other scripts and experimental artifacts

The `scripts/` directory includes additional collection, movement, diagnostic, exploratory, and earlier model-training scripts. Some scripts are for historical experiments or earlier model variants. The principal final live path documented here is:

1. `scripts/gazebo_live_receiver.py`
2. `scripts/live_collision_detector.py`
3. `scripts/evaluate_live_detection.py`

The principal offline model-training path is:

1. `scripts/gazebo_recorder.py` and MAVSDK data collection
2. `scripts/merge_dataset.py`
3. `scripts/combine_all_datasets.py`
4. `scripts/train_direction_invariant_rf.py`

Do not substitute `direction_independent_rf.joblib`, `predictive_collision_rf.joblib`, or older model files into the live detector without checking their expected feature schema. The committed live detector explicitly requires the single `center_distance` feature and loads `direction_invariant_rf.joblib`.

## 12. Limitations and safety

- This is a simulation/research prototype, not a certified detect-and-avoid system.
- It detects proximity according to a centre-to-centre distance threshold. It does not account for the full geometry of the UAV and obstacle when computing clearance.
- It does not predict future trajectories, time-to-collision, or collision probability over a future horizon.
- It does not issue avoidance commands or control PX4.
- The final target labels are defined by the same distance threshold used as the model input. Perfect classification is therefore expected to be achievable and does not establish generalization to unseen obstacle shapes, sensor noise, dynamics, environments, or real aircraft.
- Gazebo world/entity names, UDP port, PX4 MAVLink routing, Gazebo transport bindings, and Python package versions must match the local installation.
- Use SITL and controlled simulation only. Do not rely on this project to protect a real UAV or people.

## 13. Useful references

- PX4 developer environment: https://docs.px4.io/main/en/dev_setup/dev_env.html
- PX4 Gazebo simulation: https://docs.px4.io/main/en/sim_gazebo_gz/
- MAVSDK Python: https://mavsdk.mavlink.io/main/en/python/
- scikit-learn Random Forest: https://scikit-learn.org/stable/modules/ensemble.html#random-forests

## License

No license file was included in the inspected repository archive. Unless a license is added, standard copyright restrictions apply; users should request permission before redistributing or reusing the code beyond what applicable law permits.
