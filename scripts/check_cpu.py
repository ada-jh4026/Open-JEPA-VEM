"""Smoke-test every release checkpoint with a history longer than the local window."""
import torch
from sg_vem_jepa.eval_pomdp import load_pomdp_checkpoint
from weights import HASHES, ROOT, verify


@torch.no_grad()
def main():
    device = torch.device("cpu")
    image = torch.zeros(1, 3, 128, 128, dtype=torch.uint8)
    for name in HASHES:
        path = ROOT / "checkpoints" / name
        verify(path)
        model, state = load_pomdp_checkpoint(path, device)
        cfg = state["config"]
        buf = model.make_online_buffer(cfg.get("num_prefix", 8), cfg.get("window_frames", 6),
                                       device=device, surprise_filter=False)
        for k in range(9):
            out = model.act_direct_contextual(image, image, torch.zeros(1, 12), torch.zeros(1, 35),
                                               torch.zeros(1, 768), buf, tick=5*k)
            action = out[0] if isinstance(out, tuple) else out
            assert action.shape == (1, 5, 7) and torch.isfinite(action).all(), action.shape
        print("CPU inference OK", name)


if __name__ == "__main__":
    main()
