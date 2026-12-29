"""Verify a real CUDA training step on synthetic game sequences."""
import torch

def main():
    if not torch.cuda.is_available():
        raise RuntimeError('No usable CUDA device')
    torch.manual_seed(42)
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
    x = torch.randn(32, 20, 16, device='cuda')
    y = torch.randint(0, 2, (32,), device='cuda')
    model = torch.nn.Linear(16, 2).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    before = model.weight.detach().clone()
    opt.zero_grad()
    logits = model(x).mean(dim=1)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    delta = (model.weight - before).abs().max().item()
    assert torch.isfinite(loss) and torch.isfinite(model.weight).all() and delta > 0
    print(f'CUDA training passed. Loss={loss.item():.6f}, max weight change={delta:.6f}')

if __name__ == '__main__':
    main()
