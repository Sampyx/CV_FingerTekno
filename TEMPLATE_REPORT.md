# FingerTekno: A Real-Time Hand-Gesture Interface for Synchronized Techno Music

## Abstract

FingerTekno is a computer-vision system for controlling electronic-music loops
and audio effects without physical contact. A webcam is processed by the
MediaPipe Hand Landmarker, which extracts 21 three-dimensional landmarks for
each detected hand. The landmarks are normalized relative to the wrist and
classified by a lightweight seven-class PyTorch multilayer perceptron. The
right hand selects and toggles independent finger loops, while the left hand
uses pinch displacement to control delay, flanger-style modulation, and a
low-pass filter. Temporal smoothing and a gesture-hold mechanism reduce
accidental activations. Audio events are scheduled on the next four-beat bar
of a shared 150 BPM clock. This document follows the architecture and
experimental-pipeline template provided for the project. The current code
contains 7,766 labeled samples. An initial random 80/20 validation run
achieved 99.09% accuracy on 1,423 validation rows, while grouped
classification, latency, synchronization, and user-study results still need
to be measured.

**Keywords:** computer vision, hand gesture recognition, MediaPipe, landmark
classification, human-computer interaction, real-time audio, techno music.

## Implementation Status and Scope

This report distinguishes implemented behavior from planned evaluation. The
repository currently contains three separate layers:

1. `DataSet/Landmarks_Collector.py` records labeled, wrist-relative landmarks.
2. `Training/train_ai.py` trains and evaluates the seven-class MLP.
3. `Model/predict_gesture.py` performs two-hand inference, handedness-aware
   temporal filtering, and prints action/control events.

`Sounds/mixing.py` is a separate audio module that provides loop scheduling,
track toggling, and effect-control APIs. The predictor currently exposes
console placeholders for these actions; the end-to-end connection between
gesture events and audio API calls must be wired and measured before claims
about a fully integrated live performance system are made. The report uses
“supports” for available interfaces and “demonstrates” only for behavior
verified in the repository.

## 1. Introduction

Live electronic-music performance requires both discrete controls, such as
starting a loop, and continuous controls, such as changing a filter cutoff.
FingerTekno explores a webcam-based alternative to physical controllers. The
system is designed around two principles: gestures must be stable enough to
avoid unintended musical events, and accepted events must remain synchronized
with the musical tempo.

The implemented system uses a landmark-based classifier instead of classifying
raw camera images. This reduces the input dimensionality and makes the
downstream model small enough for interactive use. It also separates computer
vision from music rendering: the camera loop recognizes actions, while an
audio callback schedules and mixes tracks.

The main contributions are:

1. A seven-class hand-pose classifier based on 63 wrist-relative landmark
   coordinates.
2. A two-hand control scheme with separate discrete and continuous roles.
3. Temporal confidence filtering and gesture-hold logic for robust triggering.
4. Bar-quantized loop scheduling and concurrent per-finger audio tracks.
5. A reproducible evaluation protocol covering recognition, responsiveness,
   synchronization, and usability.

## 2. Architecture / Experimental Pipeline

The project follows the template pipeline below:

```text
1. Input Data
   Webcam frames and labeled landmark samples
              |
              v
2. Preprocessing
   MediaPipe detection, wrist-relative normalization
              |
              v
3. Feature Extraction / Backbone
   MediaPipe 21-landmark representation
              |
              v
4. Proposed Contribution
   Two-hand state machine, temporal filtering,
   beat-quantized music control, pinch effects
              |
              v
5. Prediction Head
   Seven-class PyTorch MLP
              |
              v
6. Evaluation
   Classification, latency, synchronization, CPU load,
   false triggers, and usability
```

The training loop is:

```text
Training samples -> MLP -> cross-entropy loss -> AdamW update
       ^                                      |
       |                                      v
       +----------- validation metrics <-----+
```

The experimental protocol surrounds the pipeline with three required
components: a grouped dataset split, baseline comparisons, and a critical
discussion of limitations and failure cases.

## 3. Input Data

### 3.1 Camera input

At runtime, the system reads frames from a webcam and sends them to MediaPipe
in video mode. Up to two hands are detected. MediaPipe also supplies a
handedness label, allowing the implementation to maintain independent state
for the left and right hands.

### 3.2 Training dataset

The current dataset is stored in `DataSet/gesture_dataset.csv`. Each row
contains one integer class label followed by 63 landmark values: 21 landmarks
with three coordinates each.

| Class | Gesture | Samples |
|---:|---|---:|
| 0 | `thumbs_down` | 1,101 |
| 1 | `index_down` | 1,111 |
| 2 | `middle_down` | 1,104 |
| 3 | `ring_down` | 1,118 |
| 4 | `pinky_down` | 1,114 |
| 5 | `idle` | 1,112 |
| 6 | `pinch` | 1,106 |
| **Total** |  | **7,766** |

The classes are approximately balanced. The final paper should additionally
record the number of participants, recording sessions, camera model, frame
rate, lighting conditions, hand orientations, and subject/session identifiers.
These metadata are necessary for a reliable subject-independent evaluation and
are not present in the current CSV.

## 4. Preprocessing

For each detected hand, landmark coordinates are translated relative to the
wrist landmark:

$$
\mathbf{f}_i=(x_i-x_0,\;y_i-y_0,\;z_i-z_0),
\qquad i=0,\ldots,20.
$$

The 21 resulting three-dimensional vectors are concatenated into a 63-value
feature vector. Wrist-relative translation removes the global position of the
hand in the camera image while preserving its local geometry.

The current implementation does not apply explicit scale normalization or
rotation canonicalization. These are appropriate ablation variables because
they may improve robustness to camera distance and hand orientation.

## 5. Feature Extraction / Backbone

MediaPipe provides the hand representation used by the classifier. It detects
the palm and estimates 21 hand landmarks, including the wrist, finger joints,
and fingertips. The system uses the same feature construction during training
and inference.

The MediaPipe configuration used by the predictor is:

| Parameter | Value |
|---|---:|
| Running mode | Video |
| Maximum number of hands | 2 |
| Minimum detection confidence | 0.70 |
| Minimum presence confidence | 0.70 |
| Minimum tracking confidence | 0.70 |
| Feature size | 63 |

The landmark stage is treated as the feature-extraction backbone. The trainable
project-specific component is the MLP described in the next section.

## 6. Proposed Contribution

The central contribution is not a new hand-detection network. It is the
integration of a compact gesture recognizer with a timing-aware musical
controller.

### 6.1 Two-hand role separation

The right hand controls discrete loop actions. Five finger gestures are
intended to map to the `thumb`, `index`, `middle`, `ring`, and `pinky` sound
directories. `Sounds/mixing.py` implements per-finger queueing and toggling;
the current predictor still contains placeholder action output and must call
`toggle_finger_sound()` or `stop_all()` for this behavior to be active
end-to-end.

The left hand controls continuous audio effects. A stable `pinch` establishes a
reference point. The predictor measures movement from that point using
wrist-relative normalized landmark coordinates, applies an exponential moving
average, and reports relative horizontal and vertical values. These values
are intended to be converted into four non-negative effect controls:

- up: echo amount;
- down: flanger-style chorus amount;
- right: opening the low-pass filter;
- left: closing the low-pass filter.

### 6.2 Temporal decision logic

The implementation stores predictions in a seven-frame history. Predictions
below confidence 0.65 are treated as uncertain. A class must obtain a
majority in the history before it is considered stable. Action handling then
requires a confidence of at least 0.70 and a 0.5-second hold.

This separates visual prediction from intentional interaction. It also creates
measurable parameters for ablation: the paper should compare no smoothing,
majority smoothing, no hold timer, and the implemented hold timer.

### 6.3 Musical synchronization

When a loop is activated, it is queued rather than started immediately. The
audio engine schedules it for the next four-beat bar of the shared 150 BPM
clock. Tracks have independent mixer channels and can overlap. New audio is
therefore aligned with the musical structure even when the gesture is detected
between beats.

### 6.4 Continuous effect mapping

The current predictor does not use a 90-pixel image-space cross or clip its
output directly. It reports a smoothed relative displacement:

```text
x = current_pinch_x - pinch_start_x
y = -(current_pinch_y - pinch_start_y)
```

The negative sign makes upward movement positive. The values are filtered by
an exponential moving average (`alpha = 0.15`) and updates smaller than
`0.005` are suppressed. The audio API then expects directional controls in
the range `[0,1]`; an integration layer must scale and clip the relative
coordinates before calling `set_effect_controls()`. Filter frequency uses
logarithmic interpolation:

$$
f_c=200\left(\frac{18000}{200}\right)^a,
\qquad a\in[0,1].
$$

The resulting range is 200 Hz to 18 kHz when the relative coordinates are
mapped to the full control range. The current predictor does not yet implement
the release-to-neutral audio policy; that behavior must be defined in the
integration layer and tested explicitly.

## 7. Prediction Head

The prediction head is a lightweight MLP:

| Component | Configuration |
|---|---|
| Input | 63 values |
| Layer 1 | Linear 63 -> 128 |
| Normalization | BatchNorm1d |
| Activation | ReLU |
| Regularization | Dropout 0.2 |
| Layer 2 | Linear 128 -> 64 |
| Normalization | BatchNorm1d |
| Activation | ReLU |
| Output | Linear 64 -> 7 logits |

The network has approximately 17,287 trainable parameters. The baseline
training configuration uses cross-entropy loss and AdamW with learning rate
`1e-3`, weight decay `1e-4`, batch size 32, and a stratified 80/20 split with
random seed 42. The latest run used 100 epochs; earlier runs used fewer
epochs and a smaller dataset.

The random split is the current implementation baseline. It should not be the
only reported protocol because neighboring webcam samples may be highly
correlated.

## 8. Training Loop

For each minibatch, the model computes seven class logits. Cross-entropy loss
is calculated against the recorded label, gradients are backpropagated, and
AdamW updates the parameters. The recorded runs used 40, 50, and 100 epochs.
After training, the model is evaluated on the validation partition and its
state dictionary is saved.

The final experiment should repeat training with several seeds and retain the
best checkpoint according to validation macro-F1 or a predefined validation
criterion. The training script currently reports a classification report and a
confusion matrix, but those outputs should be saved as experiment artifacts.

## 9. Prediction Head to Application Output

The classification output is connected to the application through the
following decision sequence:

```text
MLP probabilities
  -> confidence threshold
  -> seven-frame majority vote
  -> 0.5 s gesture hold
  -> right-hand loop event OR left-hand effect-control event
  -> audio API integration
  -> next-bar scheduling / real-time processing
```

The audio module renders at 44.1 kHz in stereo with a 1,024-sample block size.
Each active track has its own effect chain. The module supports concurrent
tracks and removes a track when its corresponding finger is toggled. The
predictor-to-audio callback wiring is an explicit integration task, not a
result established by classifier validation.

### 9.1 Safety and event semantics

The system must distinguish stateful and continuous controls:

- right-hand loop gestures are edge-triggered and should fire only when a
  stable gesture changes;
- `idle`, hand loss, or low confidence should clear the right-hand armed state;
- left-hand pinch control should be enabled only after the pinch hold period;
- hand loss or pinch release should stop sending effect updates or apply an
  explicitly documented neutral policy.

These rules prevent a single noisy frame from starting or stopping a loop.
They should be tested with false-trigger and missed-trigger trials rather than
assumed from frame-level accuracy.

## 10. Evaluation

### 10.0 Current measured baseline

The latest documented run used 100 epochs with the current seven-class MLP,
AdamW with learning rate `1e-3`, weight decay `1e-4`, batch size 32, and a
stratified 80/20 row-level split with seed 42. It achieved 1,413 correct
predictions out of 1,423 validation rows (99.30% accuracy). Per-class F1
scores ranged from 0.99 to 1.00. Two earlier runs used smaller datasets with
approximately 200 fewer samples per class; therefore, their results are
historical comparisons rather than directly controlled comparisons with this
latest run.

The result is useful as an in-distribution baseline, but it must not be
reported as subject-independent accuracy because successive webcam samples
from the same recording can occur in both partitions. The confusion matrix
for this run was:

```text
[[200, 0, 0, 0, 0, 1, 0],
 [  0,200, 0, 2, 0, 0, 0],
 [  0, 1,206, 0, 0, 0, 0],
 [  0, 0, 1,199, 0, 2, 0],
 [  0, 0, 0, 1,202, 0, 0],
 [  0, 0, 0, 0, 0,201, 2],
 [  1, 0, 0, 0, 2, 0,202]]
```

### 10.1 Classification evaluation

Report the following for both a random stratified split and a
subject/session-grouped split:

- accuracy;
- macro precision, recall, and F1-score;
- per-class precision, recall, and F1-score;
- normalized confusion matrix;
- mean and standard deviation over multiple random seeds.

The grouped split is the primary scientific result because it better estimates
generalization to a new performer.

### 10.2 Runtime evaluation

Measure:

1. MediaPipe processing time per frame;
2. MLP inference time per hand;
3. stable-prediction delay;
4. gesture-to-queue delay;
5. queue-to-audio-onset delay;
6. total CPU and memory usage.

Report mean, median, standard deviation, and 95th percentile. Do not claim
“real-time” only from the model size; verify the complete pipeline on the
target hardware.

### 10.3 Musical synchronization evaluation

For each triggered loop, record the intended bar boundary and the measured
audio onset. Report onset error in milliseconds and in beats at 150 BPM. Test
the system with one, three, and five simultaneous tracks to determine whether
mixing load affects synchronization.

### 10.4 Interaction evaluation

Use a scripted sequence of target actions. Record task-completion rate,
missed gestures, false activations per minute, and time to complete the
sequence. A small user study can additionally report SUS and NASA-TLX scores.

### 10.5 Data integrity and leakage checks

The current 80/20 split is stratified by row. Because the collector records
successive webcam frames, neighboring rows can be nearly identical and may
appear in both partitions. This can inflate validation accuracy. The primary
evaluation must split by recording session and, where possible, by
participant. At minimum, report:

- participant and session counts;
- whether both hands and all recording conditions appear in each split;
- the number of frames per session;
- a held-out session recorded on a different day or setup;
- class counts for every split.

The CSV should retain a versioned metadata file or a companion table linking
each row to participant, session, camera condition, handedness, and collection
timestamp. Without this information, the existing approximately 99% random
validation result should be described as an in-distribution baseline only.

## 11. Experimental Protocol

### 11.1 Dataset split

The recommended protocol is:

- training: 70%;
- validation: 15%;
- held-out test: 15%;
- grouping by participant and recording session.

If the current dataset does not contain grouping metadata, collect an
additional evaluation set with unseen participants and conditions. The existing
80/20 stratified split should be retained as a reproducibility baseline, not
as the only result.

### 11.2 Baselines

Compare the proposed pipeline with:

1. frame-level argmax without temporal smoothing;
2. seven-frame voting without the hold timer;
3. the complete temporal decision logic;
4. raw landmarks without wrist normalization;
5. wrist-relative landmarks with scale normalization;
6. a larger or smaller MLP;
7. immediate loop triggering instead of next-bar quantization.

The comparison should evaluate both classification quality and interaction
quality. A model with slightly lower frame accuracy may still be preferable if
it produces fewer false musical triggers.

### 11.3 Results table

The following values must be obtained from experiments:

| Experiment | Accuracy | Macro-F1 | False triggers/min | Median delay | P95 delay |
|---|---:|---:|---:|---:|---:|
| Frame-level baseline | — | — | — | — | — |
| Seven-frame voting | — | — | — | — | — |
| Voting + 0.5 s hold | — | — | — | — | — |
| Grouped subject test | — | — | — | — | — |

For the final paper, add the confusion matrix, latency distribution, audio
onset-error plot, CPU-load plot, and user-study results.

### 11.4 Reproducibility checklist

Record the following with every training or runtime experiment:

- repository commit and model-checkpoint filename or hash;
- Python, PyTorch, MediaPipe, OpenCV, NumPy, and scikit-learn versions;
- operating system, CPU, GPU, camera model, resolution, and capture rate;
- MediaPipe `.task` asset version;
- class-to-label mapping and dataset checksum;
- training seed, split-generation method, batch size, learning rate,
  weight decay, dropout, epoch count, and checkpoint-selection rule;
- smoothing window, confidence thresholds, hold duration, pinch smoothing
  coefficient, and update threshold;
- audio sample rate, block size, BPM, track lengths, and output device;
- raw timestamps for gesture acceptance, queue time, and audio onset.

## 12. Critical Discussion

### 12.1 Limitations

The current CSV does not identify participants or sessions, limiting claims
about generalization and making grouped evaluation impossible without new
data. The feature representation is translation-normalized but not scale- or
rotation-normalized. Pinch sensitivity is measured in normalized landmark
coordinates, so its physical meaning still changes with camera distance and
hand depth. The system also assumes compatible track sample rates, BPM, and
bar lengths; it does not time-stretch audio.

The current 0.5-second hold duration is an implementation choice, not a
human-factors optimum. It should be evaluated against shorter and longer
durations.

### 12.2 Failure cases

Expected failure cases include hand occlusion, poor lighting, motion blur,
crossing hands, incorrect handedness, gestures held outside the camera frame,
and transitions between visually similar finger poses. These cases should be
included in the test protocol and illustrated with representative examples.

### 12.3 Future work

Future versions could add scale and rotation normalization, session metadata,
dynamic gesture classes, confidence calibration, audio-track validation,
adaptive hold times, and a comparison with temporal neural models. A dedicated
evaluation instrument could also study whether the two-hand mapping is
learnable by musicians.

## 13. Conclusion

Following the provided architecture and experimental-pipeline template,
FingerTekno can be described as a complete input-to-evaluation system:
webcam data are preprocessed into MediaPipe landmarks, a compact MLP produces
gesture predictions, the proposed temporal and musical-control layer converts
predictions into actions, and evaluation measures recognition and
interaction-level performance.

The implementation facts are already available in the repository. The final
scientific claims require the experiments specified in Sections 10 and 11,
especially grouped testing, latency measurement, musical onset measurement,
and false-trigger evaluation.

## References

[1] F. Zhang, V. Bazarevsky, A. Vakunov, et al., “MediaPipe Hands: On-device
Real-time Hand Tracking,” *CVPR Workshop*, 2020.

[2] C. Lugaresi, J. Tang, H. Nash, et al., “MediaPipe: A Framework for Building
Perception Pipelines,” arXiv:1906.08172, 2019.

[3] P. Molchanov, X. Yang, S. Gupta, K. Kim, J. Kautz, and I. S. Kweon,
“Online Detection and Classification of Dynamic Hand Gestures with Recurrent
3D Convolutional Neural Networks,” *CVPR*, 2016.

[4] A. Sahoo et al., “A Survey on Hand Gesture Recognition Using Computer
Vision,” *International Journal of Computer Applications*, 2014.

[5] J. O. Wobbrock, M. R. Morris, and A. D. Wilson, “User-Defined Gestures for
Surface Computing,” *CHI*, 2009.
