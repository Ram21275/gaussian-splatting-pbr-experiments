"""Official render.py with one change made in memory: set_envmap keeps the environment in GAINS's own training orientation
instead of adding rotation_y(90). Arguments are passed straight to render.py. Run from the GAINS clone."""
import runpy, sys, os; sys.path.insert(0, os.getcwd())
import torch
from scene.gaussian_model import GaussianModel
from scene.light import EnvLight


def set_envmap(self, path, isBlender=True):
    self.env_map = EnvLight(path=path, device="cuda", trainable=False).cuda()
    self.env_map.set_transform(torch.tensor([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=torch.float32, device="cuda"))


GaussianModel.set_envmap = set_envmap
sys.argv[0] = "render.py"; runpy.run_path("render.py", run_name="__main__")
