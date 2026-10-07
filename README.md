# CV_FingerTekno

Computer vision project based on HGR to create a tekno track.

## Try the trained model

Copy the trained `gesture_classifier.pth` file into this project folder, next to
`predict_gesture.py` and `hand_landmarker.task`. Install the dependencies:

```powershell
python -m pip install torch pandas numpy scikit-learn mediapipe opencv-python
```

Then start the webcam prediction:

```powershell
python predict_gesture.py
```

Show one hand to the camera. The predicted gesture and confidence will appear
on screen. Press `q` to quit.

The `CLASSES` mapping in `predict_gesture.py` must match the numeric labels used
when collecting data in `Landmarks_Collector.py`. For example, if label `0` was
trained as `fist`, change both mappings to use `0: "fist"`.
