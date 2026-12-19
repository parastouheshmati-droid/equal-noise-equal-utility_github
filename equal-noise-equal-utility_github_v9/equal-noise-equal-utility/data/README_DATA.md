# Datasets

All datasets are public. Download them and place them in this folder with the layout below
(the scripts read from `../data` relative to `src/`).

| Dataset | Download | Place as |
|---|---|---|
| MotionSense | https://github.com/mmalekzadeh/motion-sense (folder `data/`) | `data/A_DeviceMotion_data/`, `data/data_subjects_info.csv` |
| MHEALTH | https://archive.ics.uci.edu/dataset/319/mhealth+dataset | `data/MHEALTHDATASET/mHealth_subject*.log` |
| UCI-HAR | https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones | `data/UCI HAR Dataset/` |

MotionSense ships `data/A_DeviceMotion_data.zip`: unzip it so that `data/A_DeviceMotion_data/` exists.

WISDM Smartphone and Smartwatch Activity and Biometrics Dataset (UCI repository): unzip so that `data/wisdm/raw/{phone,watch}/{accel,gyro}/data_*.txt` exist.
