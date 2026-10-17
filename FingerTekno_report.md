# FingerTekno: Vision-Based Hand-Gesture Control for Synchronized Electronic Music

## Abstract

This report presents FingerTekno, a real-time human-computer interaction system
that uses hand gestures to control synchronized electronic-music loops and
audio effects. The system combines MediaPipe hand-landmark detection with a
lightweight PyTorch multilayer perceptron (MLP). The classifier receives 21
three-dimensional hand landmarks, normalized relative to the wrist, and
recognizes seven gesture classes: five finger gestures, an idle gesture, and a
pinch gesture. A temporal decision layer applies confidence thresholding,
seven-frame majority voting, and a 0.5 s hold requirement before triggering an
action. The right hand selects or toggles independent finger loops; the left
hand uses pinch displacement to control echo, flanger-style modulation, and a
logarithmic low-pass filter. Audio is scheduled on the next four-beat bar of a
shared 150 BPM clock and rendered as concurrently mixed, independently
processed tracks.

The repository currently demonstrates the complete implementation and contains
7,766 labeled samples. Accordingly, this report separates measured validation
results.

**Keywords:** hand gesture recognition, human-computer interaction, MediaPipe,
landmark classification, real-time audio, live electronic music, multimodal
interaction.

## Implementation Status and Scope

This consolidated report describes the current repository implementation rather
than an idealized future system. The project is organized into the following
runtime and training components:

| Component | Responsibility |
|---|---|
| `DataSet/Landmarks_Collector.py` | Collects labeled wrist-relative landmarks |
| `Training/train_ai.py` | Trains and evaluates the gesture classifier |
| `Model/predict_gesture.py` | Runs webcam inference and gesture state logic |
| `Sounds/mixing.py` | Loads, schedules, processes, and mixes audio tracks |
| `DataSet/gesture_dataset.csv` | Stores the current labeled landmark dataset |
| `DataSet/hand_landmarker.task` | MediaPipe hand-landmark model asset |

The predictor and mixer are currently connected end-to-end. The predictor
calls `toggle_finger_sound()` for right-hand loop gestures and
`set_effect_controls()` for left-hand pinch movement. The mixer uses
`sounddevice` for stereo output and `pedalboard` for real-time effects.
Measured classifier accuracy is reported separately from unmeasured
end-to-end latency, audio onset error, and user-study results.

## 1. Introduction

Electronic-music performance requires rapid control of discrete events (for
example, enabling a drum or bass loop) and continuous parameters (for example,
filter cutoff). Conventional interfaces provide precise control but require
physical contact with hardware. FingerTekno investigates whether a webcam and
hand gestures can provide an expressive, contact-free interface while
preserving musical timing.

The design has two requirements. First, gesture recognition must be sufficiently
robust to avoid accidental musical events. Second, accepted events must be
decoupled from camera processing and quantized to musical time. The project
therefore uses landmark-based classification rather than direct image
classification, temporal stabilization before actions, and a dedicated
audio-thread scheduler.

The contributions of the implemented prototype are:

1. A compact seven-class hand-gesture classifier operating on 63 normalized
   landmark coordinates.
2. Independent left- and right-hand state machines with confidence and
   temporal gating.
3. Beat-quantized loop triggering with concurrent per-finger tracks.
4. Continuous effect control from two-dimensional pinch displacement.
5. A reproducible experimental plan for evaluating recognition.

MediaPipe hand detection, PyTorch, pedalboard, and sounddevice are reused
standard tools rather than contributions of this project. The project-specific
work is the wrist-relative landmark classifier, the two-hand role separation,
the confidence and temporal state machines, the bar-quantized loop controller,
and the mapping from pinch displacement to real-time audio effects. The
dataset was collected for this project rather than taken from a public
benchmark

## 2. State of the Art

### 2.1 Hand tracking and landmark representations

MediaPipe Hands established a practical real-time pipeline in which a palm
detector is followed by a hand-landmark model that predicts 21 hand keypoints.
The representation is attractive for interactive applications because the
downstream classifier receives a small geometric vector instead of a full RGB
image. FingerTekno uses the MediaPipe Tasks `HandLandmarker` in video mode,
with up to two hands and detection, presence, and tracking confidence
thresholds of 0.7.

Landmark representations also reduce the dependence on background appearance
and image texture. However, they can still be affected by occlusion, camera
viewpoint, hand orientation, detector errors, and handedness mistakes. These
factors must be tested explicitly rather than inferred from an in-distribution
random split.

### 2.2 Gesture-classification approaches

The gesture-recognition literature includes image CNNs, temporal CNNs and
recurrent models for dynamic gestures, transformer-based video models, and
geometric classifiers operating on skeletal or landmark data. The present
system chooses a geometric MLP because the target vocabulary is small and the
interaction is primarily pose-based. This reduces model size and computation,
but it does not model motion directly; temporal behavior is handled by the
seven-frame voting window and the hold timer.

### 2.3 Gesture-controlled musical interaction

Prior tangible, gestural, and camera-based musical interfaces commonly combine
discrete gesture events with continuous spatial controls. FingerTekno follows
this pattern: right-hand finger poses control loop state, while left-hand pinch
movement controls audio effects. Its distinguishing implementation detail is
musical quantization: new loops are queued for the next bar instead of starting
immediately when a classifier changes state.

## 3. System Architecture

Figure 1 summarizes the complete implemented pipeline.

```text
Webcam -> MediaPipe landmarks and handedness (up to two hands)
        -> wrist-relative preprocessing (63 features)
        -> PyTorch MLP (63 -> 128 -> 64 -> 7 classes)
        -> confidence threshold + seven-frame majority vote
        -> 0.5 s stable-gesture hold
             |                         |
             v                         v
      right-hand loops          left-hand pinch effects
      next-bar queue            cross + [0,1] directions
             |                         |
             +------------+------------+
                          v
             per-track pedalboard processing
                          v
                 sounddevice stereo output
                          v
              runtime logs and evaluation metrics
```

The processing pipeline is:

```text
Webcam frame
  -> MediaPipe hand detection and handedness
  -> 21 x (x, y, z) landmarks
  -> wrist-relative 63-value feature vector
  -> PyTorch MLP
  -> confidence threshold and seven-frame majority vote
  -> 0.5 s gesture-hold state machine
  -> loop scheduling or pinch-effect control
  -> audio mixer and sounddevice output
```

### 3.1 Landmark extraction and normalization

For every detected hand, the collector and predictor subtract the wrist
coordinate from every landmark:

$$
\mathbf{f}_i = (x_i-x_0,\;y_i-y_0,\;z_i-z_0), \qquad i=0,\ldots,20.
$$

The concatenation of these values produces a 63-dimensional feature vector.
This removes global hand translation while retaining relative hand geometry.
The current implementation does not additionally normalize by hand size or
rotate the landmarks into a canonical hand coordinate frame; this is an
important robustness variable for the experiments.

### 3.2 Classifier

The classifier is an MLP with the following structure:

| Layer | Configuration |
|---|---|
| Input | 63 landmark values |
| Hidden block 1 | Linear 63 -> 128, BatchNorm, ReLU, Dropout 0.2 |
| Hidden block 2 | Linear 128 -> 64, BatchNorm, ReLU |
| Output | Linear 64 -> 7 logits |

The network has approximately 17,287 trainable parameters. The baseline
training configuration uses cross-entropy loss, AdamW with learning rate
`1e-3` and weight decay `1e-4`, batch size 32, and a stratified 80/20
train-validation split with random seed 42. The available runs used 40, 50,
and 100 epochs. The latest run used 100 epochs and the full dataset described
in Section 4.1. The first two runs used approximately 200 fewer samples per
class than the final dataset, so their results are not directly controlled
comparisons with the latest run.

### 3.3 Temporal stabilization

Predictions below confidence 0.65 are stored as uncertain values. A prediction
is considered stable only when a majority exists in a seven-frame history.
Action handling then applies a second confidence threshold of 0.70 and requires
the candidate gesture to be held for 0.5 s. These two mechanisms serve
different purposes: voting suppresses frame-level jitter, while the hold timer
prevents transient gestures from triggering audio.

The right hand maps `thumbs_down`, `index_down`, `middle_down`, `ring_down`, and
`pinky_down` to their corresponding track directories. Repeating a gesture
toggles only that finger's track. The left hand uses the `pinch` class as the
entry condition for continuous control.

### 3.4 Audio scheduling and effects

The mixer runs at 44.1 kHz with stereo output and a block size of 1,024
samples. Tracks are loaded from the per-finger directories and scheduled at the
next four-beat bar using a shared 150 BPM clock. Active tracks are mixed
concurrently, while each track has its own effect chain.

Pinch displacement is measured relative to the pinch starting point and capped
to `[0, 1]` over a 90-pixel cross arm:

- upward displacement controls delay feedback and mix;
- downward displacement controls chorus depth, feedback, and mix;
- horizontal displacement controls low-pass cutoff;
- the cutoff is mapped logarithmically from 200 Hz to 18 kHz.

Audio scheduling occurs in the audio callback rather than in the webcam loop.
This design should reduce the influence of variable camera-processing time on
musical alignment, but the timing claim must be verified experimentally.

The installed pedalboard version does not expose a native `Flanger` class.
Therefore, the downward control uses a short-delay `Chorus` configuration as
a flanger-style effect. The effect chain for each active track is:

```text
Delay -> Chorus -> LowpassFilter -> HighpassFilter
```

The audio stream runs at 44.1 kHz, stereo, with a block size of 1,024 samples.
Tracks must use the output sample rate and should have compatible BPMs,
bar-aligned starts, and complete loop lengths. The mixer synchronizes start
times but does not time-stretch or automatically repair mismatched audio.

## 3.5 End-to-end interaction sequence

The complete runtime sequence is:

```text
Camera frame
  -> MediaPipe landmarks and handedness
  -> wrist-relative 63-value feature vector
  -> MLP probabilities
  -> confidence threshold and temporal voting
  -> 0.5 s hold decision
  -> right-hand loop toggle OR left-hand pinch control
  -> next-bar audio scheduling / effect parameter update
  -> pedalboard processing
  -> sounddevice output
```

Right-hand loop gestures are edge-triggered: holding the same accepted gesture
does not retrigger it. Repeating the gesture after the state changes toggles
that finger's track. Left-hand effects are continuous while a stable pinch is
held and reset when the pinch is released or lost.

## 4. Methodology

### 4.1 Data collection

The collector records landmark vectors to
`DataSet/gesture_dataset.csv`. The available dataset has 7,766 samples:

| Label | Gesture | Samples |
|---:|---|---:|
| 0 | thumbs_down | 1,101 |
| 1 | index_down | 1,111 |
| 2 | middle_down | 1,104 |
| 3 | ring_down | 1,118 |
| 4 | pinky_down | 1,114 |
| 5 | idle | 1,112 |
| 6 | pinch | 1,106 |

The class counts are close to balanced. The current collection code can detect
two hands, but the classifier is trained on individual hand vectors and does
not encode a left/right class.

#### Dataset summary

| Property | Current value |
|---|---|
| Dataset | `DataSet/gesture_dataset.csv` |
| Number of samples | 7,766 |
| Number of classes | 7 |
| Input format | 21 `(x,y,z)` landmarks, wrist-relative |
| Feature count | 63 |
| Class balance | Approximately balanced |

The existing dataset is a labeled landmark collection rather than a
participant-level benchmark. The random split is therefore retained as a
reproducibility baseline only.

### 4.2 Training and validation

The baseline protocol is the existing stratified random split. The reported
baseline should include accuracy, macro-averaged precision, recall, F1-score,
per-class F1, and a normalized confusion matrix.

Because adjacent webcam samples are correlated, the random split can
overestimate deployment performance.

#### Training configuration

| Parameter | Current documented value |
|---|---|
| Framework | PyTorch |
| Model | Two-hidden-layer MLP |
| Input size | 63 |
| Hidden layers | 128, then 64 |
| Output classes | 7 |
| Loss | Cross-entropy |
| Optimizer | AdamW |
| Learning rate | `1e-3` |
| Weight decay | `1e-4` |
| Batch size | 32 |
| Latest run | 100 epochs |
| Baseline split | Stratified 80/20 row-level split |
| Baseline seed | 42 |
| Primary metrics | Accuracy and macro-F1 |

These are the documented implementation settings. The grouped split, repeated
seeds, and fair baseline comparisons remain experimental work.


(future )

### 4.3 Online evaluation

Online tests should replay or record webcam sequences containing:

1. isolated gestures;
2. gesture-to-gesture transitions;
3. one- and two-hand scenes;
4. temporary occlusion and missed detections;
5. different distances, orientations, backgrounds, and lighting;
6. intentional non-gestural hand motion.

Every predicted action should be timestamped along with the ground-truth
gesture interval, confidence, hand side, and audio event. This permits
measurement of false activations, missed activations, recognition delay, and
hold-time behavior.

### 4.4 Audio and interaction experiments

The paper should evaluate:

- **Musical timing:** scheduled-versus-actual loop start error in milliseconds
  and in fractions of a beat at 150 BPM.
- **System latency:** camera timestamp to stable prediction, stable prediction
  to queue insertion, and queue insertion to audio onset.
- **Concurrency:** timing and CPU behavior with one through five active loops.
- **Effect control:** monotonicity and endpoint accuracy for filter, echo, and
  flanger controls.
- **Usability:** task completion rate, accidental-trigger rate, time to perform
  a target sequence, and a short questionnaire such as SUS or NASA-TLX.


## 5. Results to Report

### 5.1 Results currently supported by the repository

The repository supports the following factual statements:

- the dataset contains 7,766 rows and seven nearly balanced classes;
- the model input is 63 wrist-relative landmark values;
- the classifier is a 17k-parameter MLP with two hidden layers;
- the predictor supports up to two hands and keeps left/right state separate;
- the online decision path uses a seven-frame majority vote, confidence
  thresholds of 0.65 and 0.70, and a 0.5 s hold period;
- the audio engine uses 44.1 kHz stereo output, 1,024-sample blocks, and
  four-beat bar quantization at a default 150 BPM.

These are implementation measurements or configuration facts, not performance
results. The following training runs now provide an initial validation result
for the classifier.

### 5.1.1 Required results summary

| Evaluation component | Current evidence |
|---|---|
| Random row-level classifier accuracy | 1,413 / 1,423 = 99.30% |
| Random row-level macro-F1 | Approximately 0.99 |


### 5.2 Initial classifier results

Three training logs are available. Accuracy below is calculated from the
reported confusion matrix, while precision, recall, and F1 are copied from the
classification report.

| Run | Dataset version | Epochs | Validation samples | Final training loss | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| 1 | Reduced, approximately 200 fewer samples/class | 50 | 639 | 0.0283 | 633/639 = 99.06% | 0.99 |
| 2 | Reduced, approximately 200 fewer samples/class | 40 | 1,423 | 0.0461 | 1,410/1,423 = 99.09% | 0.99 |
| 3 | Full current dataset | 100 | 1,423 | 0.0307 | 1,413/1,423 = 99.30% | 0.99 |

The three runs consistently achieve approximately 99% validation accuracy.
Run 3 is the latest and longest run: it used 100 epochs and the full current
dataset, obtaining the highest measured accuracy with seven validation errors
out of 1,423 samples. Run 2 used 40 epochs and Run 1 used 50 epochs; both were
trained with approximately 200 fewer samples per class than the final dataset.
The validation-set sizes and dataset versions therefore differ, so these runs
should not be treated as a perfectly controlled comparison. The lower final
training loss in Run 3 is also not sufficient to establish better
generalization.

#### Run 1: 50 epochs

The first run evaluated 639 validation samples. Its confusion matrix was:

```text
[[90, 0, 1, 0, 0, 0, 0],
 [ 0,88, 0, 1, 0, 1, 1],
 [ 0, 0,91, 0, 0, 0, 0],
 [ 0, 0, 0,91, 0, 1, 0],
 [ 0, 0, 0, 0,91, 0, 0],
 [ 0, 0, 0, 0, 0,90, 1],
 [ 0, 0, 0, 0, 0, 0,92]]
```

The classifier achieved 1.00 precision and 0.99 recall for class 0,
0.99 precision and 1.00 recall for class 2, 1.00 precision and recall for
class 4, and 0.98 precision and 0.99 recall for class 5. The remaining
reported class metrics were between 0.97 and 1.00.

#### Run 2: 40 epochs

The second run evaluated 1,423 validation samples:

```text
[[200, 0, 0, 0, 0, 1, 0],
 [  0,200, 0, 2, 0, 0, 0],
 [  0,  1,206, 0, 0, 0, 0],
 [  0,  0,  1,199, 0, 2, 0],
 [  0,  0, 0, 1,202, 0, 0],
 [  0,  0, 0, 0, 0,201, 2],
 [  1,  0, 0, 0, 2, 0,202]]
```

Per-class F1 ranged from 0.99 to 1.00. The largest off-diagonal error count
was two samples, occurring for class 1 predicted as class 3, class 3
predicted as class 5, class 5 predicted as class 6, and class 6 predicted as
class 4.

#### Run 3: 100 epochs

The third run evaluated the same reported validation size of 1,423 samples:

```text
[[200, 0, 0, 0, 0, 1, 0],
 [  0,201, 0, 1, 0, 0, 0],
 [  0, 0,206, 1, 0, 0, 0],
 [  0, 0, 0,201, 0, 1, 0],
 [  0, 0, 0, 1,202, 0, 0],
 [  0, 0, 0, 0, 0,201, 2],
 [  1, 0, 0, 2, 0, 0,202]]
```
--- Validation Performance ---
              precision    recall  f1-score   support

           0       1.00      1.00      1.00       201
           1       1.00      1.00      1.00       202
           2       1.00      1.00      1.00       207
           3       0.98      1.00      0.99       202
           4       1.00      1.00      1.00       203
           5       0.99      0.99      0.99       203
           6       0.99      0.99      0.99       205

    accuracy                           0.99      1423
   macro avg       0.99      0.99      0.99      1423
weighted avg       0.99      0.99      0.99      1423

Per-class F1 ranged from 0.99 to 1.00. The largest observed confusion was
class 6 predicted as class 3, with two samples. These errors are small in the
random validation split.

### 5.3 Evaluation status and remaining measurements

The repeated full-dataset runs now provide the random-split classifier
results. The following table summarizes those results and identifies the
measurements that remain necessary for a complete paper. Values must be
obtained from logged experiments; they should not be estimated from training
loss or visual inspection.

| Experiment | Metric | Result to report |
|---|---|---|
| Random stratified split | Accuracy, macro-F1 | Accuracy: 98.91% ± 0.26 percentage points; macro-F1: 0.9891 ± 0.0026 |
| Per-class recognition | Precision, recall, F1 | Reported as mean ± SD in the repeated full-dataset results |
| Confusion analysis | Normalized confusion matrix | Seven-by-seven matrices reported for each run |
| Grouped subject/session split | Accuracy, macro-F1 | Still required for unseen-participant/session generalization |

Useful figures are: (1) the pipeline diagram, (2) the normalized confusion
matrix, (3) a latency cumulative-distribution plot, (4) scheduled-versus-
actual audio onset error, (5) CPU load versus active tracks, and (6) a
participant task-success plot.

### 5.4 Recommended ablations

To establish which design decisions matter, compare:

1. raw frame-level argmax versus seven-frame majority voting;
2. no hold timer versus the 0.5 s hold timer;
3. wrist translation normalization versus raw landmarks;
4. wrist normalization versus translation plus scale normalization;
5. MLP widths and parameter counts;
6. one-hand versus two-hand operation;
7. immediate audio triggering versus next-bar quantization.

The primary comparison should use grouped test data and include both
recognition quality and interaction-level metrics. A higher frame accuracy is
not sufficient if it increases accidental musical triggers.

### 5.5 Repeated full-dataset results

Three additional runs used the full dataset and the same 80/20 validation
protocol, with training seeds 42, 2004, and 727. The validation confusion
matrices contain 1,554 samples in each run. Accuracy and per-class F1 were
recomputed from the reported confusion matrices; the standard deviations below
are sample standard deviations across the three runs.

| Run | Epochs | Seed | Final training loss | Correct / total | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 50 | 42 | 0.0681 | 1,533 / 1,554 | 98.65% | 0.9865 |
| 5 | 100 | 2004 | 0.0590 | 1,541 / 1,554 | 99.16% | 0.9916 |
| 6 | 100 | 727 | 0.0381 | 1,537 / 1,554 | 98.91% | 0.9891 |
| **Mean ± SD** | — | — | **0.0551 ± 0.0154** | — | **98.91% ± 0.26 percentage points** | **0.9891 ± 0.0026** |

The mean per-class F1 scores were:

| Class | Mean F1 ± SD |
|---:|---:|
| 0 | 0.988 ± 0.005 |
| 1 | 0.987 ± 0.006 |
| 2 | 0.986 ± 0.004 |
| 3 | 0.987 ± 0.001 |
| 4 | 0.996 ± 0.003 |
| 5 | 0.982 ± 0.006 |
| 6 | 0.996 ± 0.003 |

Across these runs, class 5 had the lowest mean F1, while classes 4 and 6
had the highest. The results are consistent with the earlier validation
experiments, but they remain row-level random-split results. Because samples
from the same recording may be correlated, they do not establish
generalization to unseen participants or recording sessions.

### 5.8 User interaction study

A user study is required for usability or human-factors claims. It should
record participant count, task instructions, participant experience, task
completion, task time, missed gestures, false activations, corrections, and a
questionnaire such as SUS or NASA-TLX. These data still need to be collected.
If no user study is performed, the report must state that usability has not
been experimentally validated.

## 6. Discussion and Limitations

The landmark-MLP design is computationally economical and easy to retrain,
which is appropriate for a webcam-based music controller. The state-machine
layer is also important: it converts probabilistic frame predictions into
deliberate interaction events and separates discrete control from continuous
effect control.

The most important limitation is dataset provenance. The CSV stores labels and
coordinates but not participant or session identifiers, so the current random
split cannot establish cross-person generalization. The lack of scale and
rotation normalization may also make the classifier sensitive to camera
position and hand orientation. In addition, pinch movement is measured in
image pixels, so the effective control sensitivity changes with camera
distance.

The 0.5 s hold duration is a design parameter, not an experimentally validated
human-factors optimum. The executable predictor uses
`GESTURE_HOLD_SECONDS = 0.5`.

Finally, the current audio implementation requires tracks to be prepared at
the output sample rate and compatible BPM. It synchronizes start points but
does not time-stretch audio. This is suitable for a controlled demonstration,
but a production system should validate track metadata and define behavior for
sample-rate conversion and mismatched bar lengths.


## 8. Conclusion

FingerTekno is a complete prototype for contact-free control of synchronized
electronic music. Its technical approach combines a compact landmark
classifier with temporal stabilization, two-hand role separation, quantized
audio scheduling, and continuous effect control. The implementation is
sufficient for a demonstration and for a controlled benchmark, but a scientific
claim about recognition quality or real-time performance requires the grouped
evaluation, latency logging, synchronization measurements, ablations, and
usability study specified above.

## References

1. Zhang, F., Bazarevsky, V., Vakunov, A., et al. “MediaPipe Hands: On-device
   Real-time Hand Tracking.” *CVPR Workshop*, 2020.
2. Lugaresi, C., Tang, J., Nash, H., et al. “MediaPipe: A Framework for
   Building Perception Pipelines.” arXiv:1906.08172, 2019.
3. Molchanov, P., Yang, X., Gupta, S., Kim, K., Kautz, J., and Kweon, I. S.
   “Online Detection and Classification of Dynamic Hand Gestures with
   Recurrent 3D Convolutional Neural Networks.” *CVPR*, 2016.
4. Sahoo, A., et al. “A Survey on Hand Gesture Recognition Using Computer
   Vision.” *International Journal of Computer Applications*, 2014.
5. Wobbrock, J. O., Morris, M. R., and Wilson, A. D. “User-Defined Gestures
   for Surface Computing.” *CHI*, 2009.


## Training logs used for the reported results
Training full dataset 50 epochs / Random seed 42
   
Starting training...
Epoch [10/50] - Loss: 0.1249
Epoch [20/50] - Loss: 0.1037
Epoch [30/50] - Loss: 0.0784
Epoch [40/50] - Loss: 0.0656
Epoch [50/50] - Loss: 0.0681

--- Validation Performance ---
              precision    recall  f1-score   support

           0       0.99      0.98      0.98       220
           1       1.00      0.96      0.98       222
           2       0.99      0.99      0.99       221
           3       1.00      0.98      0.99       224
           4       0.99      1.00      0.99       223
           5       0.96      1.00      0.98       223
           6       0.99      1.00      0.99       221

    accuracy                           0.99      1554
   macro avg       0.99      0.99      0.99      1554
weighted avg       0.99      0.99      0.99      1554

Confusion Matrix:
 [[216   0   0   0   0   4   0]
 [  0 214   2   1   0   3   2]
 [  1   0 219   0   1   0   0]
 [  0   0   1 219   2   2   0]
 [  0   0   0   0 223   0   0]
 [  1   0   0   0   0 222   0]
 [  1   0   0   0   0   0 220]]
Model saved to 'gesture_classifier.pth'

Final epoch 100 - seed 2004 
tarting training...
Epoch [10/100] - Loss: 0.1220
Epoch [20/100] - Loss: 0.1031
Epoch [30/100] - Loss: 0.0754
Epoch [40/100] - Loss: 0.0634
Epoch [50/100] - Loss: 0.0648
Epoch [60/100] - Loss: 0.0639
Epoch [70/100] - Loss: 0.0621
Epoch [80/100] - Loss: 0.0444
Epoch [90/100] - Loss: 0.0438
Epoch [100/100] - Loss: 0.0590

--- Validation Performance ---
              precision    recall  f1-score   support

           0       1.00      0.98      0.99       220
           1       1.00      0.99      0.99       222
           2       0.99      0.99      0.99       221
           3       0.99      0.99      0.99       224
           4       1.00      1.00      1.00       223
           5       0.98      1.00      0.99       223
           6       0.99      1.00      1.00       221

    accuracy                           0.99      1554
   macro avg       0.99      0.99      0.99      1554
weighted avg       0.99      0.99      0.99      1554

Confusion Matrix:
 [[215   0   0   1   0   4   0]
 [  0 220   1   0   0   0   1]
 [  0   1 218   2   0   0   0]
 [  1   0   1 222   0   0   0]
 [  0   0   0   0 223   0   0]
 [  0   0   0   0   0 222   1]
 [  0   0   0   0   0   0 221]]
Model saved to 'gesture_classifier.pth'

FInal epoch 100 -seed 727
tarting training...
Epoch [10/100] - Loss: 0.1395
Epoch [20/100] - Loss: 0.1073
Epoch [30/100] - Loss: 0.0955
Epoch [40/100] - Loss: 0.0621
Epoch [50/100] - Loss: 0.0622
Epoch [60/100] - Loss: 0.0705
Epoch [70/100] - Loss: 0.0505
Epoch [80/100] - Loss: 0.0465
Epoch [90/100] - Loss: 0.0418
Epoch [100/100] - Loss: 0.0381

--- Validation Performance ---
              precision    recall  f1-score   support

           0       1.00      0.99      0.99       220
           1       1.00      0.98      0.99       222
           2       0.97      0.99      0.98       221
           3       1.00      0.98      0.99       224
           4       1.00      0.99      1.00       223
           5       0.96      1.00      0.98       223
           6       1.00      1.00      1.00       221

    accuracy                           0.99      1554
   macro avg       0.99      0.99      0.99      1554
weighted avg       0.99      0.99      0.99      1554

Confusion Matrix:
 [[217   0   0   0   0   3   0]
 [  0 217   3   0   0   2   0]
 [  0   1 219   0   0   1   0]
 [  0   0   3 219   0   2   0]
 [  0   0   0   1 221   1   0]
 [  0   0   0   0   0 223   0]
 [  0   0   0   0   0   0 221]]
Model saved to 'gesture_classifier.pth'
