# SemanticSense: a smart-home camera that sends states, not pictures

Runs on an Adafruit MEMENTO (ESP32-S3 with an OV5640 camera) in CircuitPython. Every two seconds it compares two frames in memory and broadcasts one line of text over UDP on the local network. No image is stored or sent.

Example: `OCC=1,MOT=34,ACT=ACTIVE,POST=SITTING,TREND=STABLE,AFFECT=CALM,FATIGUE=LOW,RESP=100,POST_TR=STABLE,SAFE=NORMAL,PRES_T=42,CONF=100,ENV_INT=NO_ACTION`

## Set up

1. Install CircuitPython and the `adafruit_pycamera` library bundle on the board.
2. Set `WIFI_SSID`, `WIFI_PASS` and `UDP_TARGET_IP` at the top of `ang_Circ_Dig_2.py`, on the board only.
3. Copy the file to the board as `code.py`. Listen on UDP port 5005, for example with `nc -ul 5005`.
4. Set `STAND_CY` and `SIT_CY` for the height and angle of the camera.

## Limits

- There is no machine learning in the script. `face_detect_model.h` is a face-detection model for a later version and is not used.
- Posture comes from the average height of bright areas, so lighting and furniture affect it. `AFFECT` and `FATIGUE` are labels for how much motion varies; they do not measure emotion or tiredness.
- `SAFE` is not a safety alarm. Do not rely on it for fall detection or for watching over a person.
- The UDP messages are not encrypted, and any device on the network can read them.
- The image logic is tested on a PC (`python3 test_logic.py`). This version has not been run on the camera yet.
