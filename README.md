# CCTV Monitoring AI Detection

Seat occupancy detection using YOLOv8 and OpenCV, made for the Texawave Innovations technical assessment.

## Approach
No training dataset was provided, so I used the pretrained YOLOv8n model (`yolov8n.pt`). It detects `person` and `chair`. I added overlap logic to decide the seat status.

## Seat Logic
- Chair with a person overlapping it: **OCCUPIED** (red box)
- Chair with no person: **EMPTY** (green box)
- Chair with low confidence (below 0.4): **UNCERTAIN** (yellow box)
- Person: blue box

## Files
- `predict.py`: runs detection on the video and saves `output.mp4`
- `train.py`: training script, ready to use when a dataset is available
- `output.mp4`: result video
- `screenshots/`: detection result images
- `requirements.txt`: required libraries

## Setup
```
python -m pip install -r requirements.txt
```

## Run
Put your video in the folder as `cctv_video.mp4`, then run:
```
python predict.py
```
Press `q` to stop. The result is saved as `output.mp4`.

## Limitations
- The pretrained model does not detect the custom classes from the assessment (such as WATCH).
- Precision, Recall and mAP are not reported because no labeled dataset was available.
- With the Texawave dataset, I can run `train.py` to train the full 7-class model and use `best.pt` in `predict.py`.

## Author
Nivetha
GitHub: github.com/nivethalaxmi
