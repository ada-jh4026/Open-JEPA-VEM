import json, sys, time, torch
from pathlib import Path
from sg_vem_jepa.eval_pomdp import load_pomdp_checkpoint
dev = torch.device("cuda")
runs_dir = Path(sys.argv[1])
av = torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8, device=dev)
wr = torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8, device=dev)
pr = torch.randn(1, 12, device=dev); pa = torch.zeros(1, 35, device=dev); e = torch.randn(1, 768, device=dev)
out = {}
for v in ["v0_markov", "local_visual_hybrid", "local_prefix_hybrid", "sg_vem_hybrid"]:
    m, pl = load_pomdp_checkpoint(runs_dir / f"{v}.pt", dev)
    cfg = pl["config"]
    buf = m.make_online_buffer(int(cfg.get("num_prefix", 8)), int(cfg.get("window_frames", 6)), device=dev, surprise_filter=False)
    for k in range(20): m.act_direct_contextual(av, wr, pr, pa, e, buf, tick=k * 5)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for k in range(20, 120): m.act_direct_contextual(av, wr, pr, pa, e, buf, tick=k * 5)
    torch.cuda.synchronize()
    ms = round((time.perf_counter() - t0) * 10.0, 3)
    out[v] = {"ms_per_replan": ms, "hz": round(1000.0 / max(ms, 1e-3), 1)}
    print(f"[Latency] {v:22s}: {ms:.2f} ms ({out[v]['hz']:.1f} Hz)")
(runs_dir / "r3_isolated_latency.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
