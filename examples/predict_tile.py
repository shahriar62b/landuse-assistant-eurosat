import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import resnet18

CLASSES = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
           'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_model(weights=None, repo=None):
    if weights is None:
        from huggingface_hub import hf_hub_download
        weights = hf_hub_download(repo, 'model.safetensors')
    if str(weights).endswith('.safetensors'):
        from safetensors.torch import load_file
        state = load_file(weights)
    else:
        state = torch.load(weights, map_location='cpu')
    m = resnet18()
    m.fc = torch.nn.Linear(512, len(CLASSES))
    m.load_state_dict(state)
    return m.eval()


@torch.no_grad()
def label_tile(model, path, review_threshold=0.6):
    x = torch.tensor(np.asarray(Image.open(path).convert('RGB').resize((64, 64)))).permute(2, 0, 1)[None].float() / 255.
    x = F.interpolate(x, size=224, mode='bilinear', align_corners=False, antialias=True)
    p = model((x - MEAN) / STD).softmax(1)[0]
    top = p.topk(2)
    return {'land_use': CLASSES[top.indices[0]], 'confidence': round(float(top.values[0]), 3),
            'needs_review': bool(top.values[0] < review_threshold), 'runner_up': CLASSES[top.indices[1]]}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('image')
    ap.add_argument('--repo', default=None)
    ap.add_argument('--weights', default=None)
    a = ap.parse_args()
    print(label_tile(load_model(a.weights, a.repo), a.image))
