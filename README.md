# CV_FingerTekno

Computer vision project based on HGR to create a tekno track.

## Technical report

The scientific-paper-style technical report is available in
[TECHNICAL_REPORT.md](TECHNICAL_REPORT.md). It documents the implemented
pipeline, state of the art, methodology, reproducible experiments, and the
results that still need to be measured before making performance claims.

## Try the trained model

Copy the trained `gesture_classifier.pth` file into this project folder, next to
`predict_gesture.py` and `hand_landmarker.task`. Install the dependencies:

```powershell
python -m pip install torch pandas numpy scikit-learn mediapipe opencv-python pedalboard sounddevice
```

Add one `.ogg`, `.wav`, or `.mp3` file to each relevant folder under
`Sounds/tracks` (`thumb`, `index`, `middle`, `ring`, or `pinky`), then start the
webcam prediction:

```powershell
python predict_gesture.py
```

When a finger gesture is held long enough, its track is queued and starts on
the next four-beat bar of the shared 150 BPM clock. Tracks play on independent
mixer channels, so multiple finger tracks can overlap. New tracks fade in at
the bar boundary, and stopped tracks fade out briefly to avoid clicks.
Repeating any finger gesture, including `thumbs_down`, toggles only that
finger's track; it does not stop the other tracks. The track files should use
the same BPM, start on beat 1, and contain an exact number of bars. The mixer
synchronizes their start point but does not time-stretch audio. Scheduled
starts are handled independently of the webcam loop, so camera processing
does not delay a track's bar-boundary start.

When a left-hand pinch is held, a reference cross appears at the pinch's
starting position. The cross disappears when the pinch ends. The pinch has no
a separate audio function assigned yet. While it is active, movement is tracked in the
four cardinal directions: right, left, down, and up. Each direction is
normalized from `0.0` to `1.0`; reaching the corresponding cross arm gives
`1.0`, and moving beyond it remains capped at `1.0`.

Pinch movement controls the live pedalboard effects:

- Moving up increases an echo effect from 0% to 100%.
- Moving down increases a flanger-style effect from 0% to 100%.
- Moving right opens the low-pass filter from 200 Hz to 18 kHz; moving left
  closes it. The cutoff uses a logarithmic scale so both directions are
  audible.
- Releasing the pinch resets the effects to dry audio with a neutral filter.

Show one or two hands to the camera. Each hand is classified independently and
MediaPipe labels it as `Left` or `Right`. Press `q` to quit.

The `CLASSES` mapping in `predict_gesture.py` must match the numeric labels used
when collecting data in `Landmarks_Collector.py`. For example, if label `0` was
trained as `fist`, change both mappings to use `0: "fist"`.

## Two-hand control

The classifier receives one hand at a time, so the same trained weights can be
used for both hands. `Model/predict_gesture.py` detects up to two hands and
keeps separate state for each side:

- The right-hand gesture change is the place to select or start a sound loop.
- A left-hand `pinch` displays a reference cross at its starting position.
- An action is accepted only after the same confident gesture has been held for
  0.5 seconds. A brief prediction change resets the timer.
- Predictions are also smoothed over seven frames using a majority vote.
  Low-confidence frames are treated as uncertain instead of immediately
  changing the gesture.

The hand collector currently uses `num_hands=1`, which is sufficient for
training a gesture classifier. For better robustness, collect examples with
both physical hands and different orientations, then retrain. Do not combine
left/right into the class labels unless left and right should perform
different gestures.

The predictor is organized into separate sections for model loading, landmark
detection, prediction smoothing, gesture stability, and action handling. Edit
`right_hand_action()` for sound-loop actions and `update_left_hand()` for
equalizer or pitch mappings.






