import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

LEFT = "target"
RIGHT = "refined"

left = np.load(os.path.join(ROOT, f"data/processed/Pop_Off_{LEFT}.npy"))
right = np.load(os.path.join(ROOT, f"data/processed/Pop_Off_{RIGHT}.npy"))

left = left * np.array([-1, 1, 1])
right = right * np.array([-1, 1, 1])

OFFSET = -1.5
CX = OFFSET / 2
CAM_POS = (CX, 0.3, -4.5)
CAM_LOOK = (CX, 0.3, 0.0)

vis = PoseViser(fps=30)
vis.server.scene.set_up_direction("+y")

if hasattr(vis.server, "initial_camera"):
    vis.server.initial_camera.position = CAM_POS
    vis.server.initial_camera.look_at = CAM_LOOK
    vis.server.initial_camera.up = (0.0, 1.0, 0.0)

@vis.server.on_client_connect
def _(client):
    client.camera.up_direction = (0.0, 1.0, 0.0)
    client.camera.position = CAM_POS
    client.camera.look_at = CAM_LOOK

vis.play_two_sequences(left, right, offset=OFFSET)
