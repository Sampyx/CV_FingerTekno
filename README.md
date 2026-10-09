# CV_FingerTekno

Computer vision project based on HGR to create a tekno track.

## Try the trained model

Copy the trained `gesture_classifier.pth` file into this project folder, next to
`predict_gesture.py` and `hand_landmarker.task`. Install the dependencies:

```powershell
python -m pip install torch pandas numpy scikit-learn mediapipe opencv-python
```

Add one `.ogg`, `.wav`, or `.mp3` file to each relevant folder under
`Sounds/tracks` (`thumb`, `index`, `middle`, `ring`, or `pinky`), then start the
webcam prediction:

```powershell
python predict_gesture.py
```

When a finger gesture is held long enough, its track is queued and starts on
the next beat of the shared 120 BPM clock. Tracks play on independent mixer
channels, so multiple finger tracks can overlap. The track files should use
the same BPM if they are looped together; the mixer synchronizes their start
point but does not time-stretch audio.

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
- A left-hand `pinch` is the place to send an equalizer parameter to the audio
  engine. The current script prints these events; replace the two print
  statements in `handle_actions` with calls to your audio code.
- An action is accepted only after the same confident gesture has been held for
  one second. A brief prediction change resets the timer.
- Predictions are also smoothed over seven frames using a majority vote.
  Low-confidence frames are treated as uncertain instead of immediately
  changing the gesture.
- The left-pinch value is relative to where the pinch started: the starting
  position is `0.0`, moving right produces a positive value, and moving left
  produces a negative value.
- The same relative value is now available on both axes: `x=0.0, y=0.0` at
  pinch start. Moving down produces a positive `y` value; moving up produces a
  negative `y` value because image coordinates increase downward.

The hand collector currently uses `num_hands=1`, which is sufficient for
training a gesture classifier. For better robustness, collect examples with
both physical hands and different orientations, then retrain. Do not combine
left/right into the class labels unless left and right should perform
different gestures.

The predictor is organized into separate sections for model loading, landmark
detection, prediction smoothing, gesture stability, and action handling. Edit
`right_hand_action()` for sound-loop actions and `update_left_hand()` for
equalizer or pitch mappings.
