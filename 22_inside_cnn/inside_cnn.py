"""Day 22: what happens inside a CNN. Feature maps, activation maximisation and Grad-CAM on VGG16.

python 22_inside_cnn/inside_cnn.py photo.jpg          (downloads the pretrained weights once, ~528 MB)
python 22_inside_cnn/inside_cnn.py photo.jpg --random (untrained weights, only to check that the code runs)"""
import argparse

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.transforms import functional as TF

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
LAST_CONV = 29          # output of the last convolution block (after its ReLU) in vgg16.features


def capture(model, layer, x):
    """run the model and keep the output of one layer, using a forward hook"""
    kept = {}
    hook = model.features[layer].register_forward_hook(lambda m, i, o: kept.update(maps=o))
    out = model(x)
    hook.remove()
    return out, kept["maps"]


def grad_cam(model, x):
    """which places of the photo pushed the winning class score up (Selvaraju et al., 2016)"""
    scores, maps = capture(model, LAST_CONV, x.requires_grad_())
    cls = scores.argmax(1).item()
    grads, = torch.autograd.grad(scores[0, cls], maps)
    weights = grads.mean((2, 3), keepdim=True)               # importance of each map
    cam = F.relu((weights * maps).sum(1, keepdim=True))
    cam = F.interpolate(cam, x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    return cls, (cam / (cam.max() + 1e-8)).detach()


def maximise(model, layer, channel, steps=60, size=128):
    """start from noise and change the image (never the weights) until one filter responds strongly"""
    img = (torch.rand(1, 3, size, size) * 0.2 + 0.4).requires_grad_()
    opt = torch.optim.Adam([img], lr=0.05)
    for _ in range(steps):
        x = (img - MEAN) / STD
        for module in model.features[:layer + 1]:
            x = module(x)
        opt.zero_grad()
        (-x[0, channel].mean()).backward()
        opt.step()
        with torch.no_grad():
            img.clamp_(0, 1)
    return img.detach()[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--random", action="store_true")
    args = ap.parse_args()

    weights = None if args.random else models.VGG16_Weights.IMAGENET1K_V1
    model = models.vgg16(weights=weights).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, torch.nn.ReLU):
            m.inplace = False

    photo = TF.to_tensor(Image.open(args.image).convert("RGB").resize((224, 224)))
    x = ((photo - MEAN) / STD)[None]
    _, maps = capture(model, LAST_CONV, x)
    peak = maps[0].amax((1, 2))
    print(f"last conv block: {maps.shape[1]} maps, {(peak < 0.1 * peak.max()).sum()} never reach 10% of the strongest")

    cls, cam = grad_cam(model, x.clone())
    name = cls if weights is None else weights.meta["categories"][cls]
    print("predicted class:", name)
    TF.to_pil_image(0.5 * photo + 0.5 * torch.stack([cam, cam * 0, 1 - cam])).save("grad_cam.png")
    TF.to_pil_image(maximise(model, 2, 0)).save("filter.png")
    print("wrote grad_cam.png and filter.png")
