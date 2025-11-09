# main.py
import os, torch
from skimage import data, color
from model import DnCNN
from utils import add_gaussian_noise, compute_metrics
from denoise_pipeline import cnn_denoise, selective_nlm_refine


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✅ Using device: {device}")

    # --------------------------------------------------
    # Step 1: Initialize model and load pretrained weights
    # --------------------------------------------------
    model = DnCNN(channels=1).to(device)
    weights_path = "dncnn_gray.pth"

    if not os.path.exists(weights_path):
        print("📥 Downloading pretrained DnCNN weights using curl...")
        os.system(
            f"curl -L -o {weights_path} https://github.com/SaoYan/DnCNN-PyTorch/releases/download/v1.0/DnCNN_gray.pth"
        )

    try:
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print("✅ Pretrained DnCNN weights loaded successfully.")
    except Exception as e:
        print(f"⚠️ Could not load pretrained weights ({e}). Running quick demo training...")

        # Fallback mini-training for demo
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.MSELoss()

        imgs = [data.camera(), data.coins()]
        for epoch in range(1):
            total_loss = 0
            for im in imgs:
                if im.ndim == 3:
                    im = (color.rgb2gray(im) * 255).astype("uint8")
                noisy = add_gaussian_noise(im, 25)
                clean = torch.tensor(im / 255.0).unsqueeze(0).unsqueeze(0).float().to(device)
                noisy_t = torch.tensor(noisy / 255.0).unsqueeze(0).unsqueeze(0).float().to(device)
                optimizer.zero_grad()
                out = model(noisy_t)
                loss = loss_fn(out, clean)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"Demo training done, avg loss: {total_loss/len(imgs):.5f}")

    # --------------------------------------------------
    # Step 2: Load test image and add Gaussian noise
    # --------------------------------------------------
    img = data.camera()
    if img.ndim == 3:
        img = (color.rgb2gray(img) * 255).astype("uint8")
    noisy = add_gaussian_noise(img, 25)

    # --------------------------------------------------
    # Step 3: CNN denoising
    # --------------------------------------------------
    denoised = cnn_denoise(model, noisy, device)

    # --------------------------------------------------
    # Step 4: Selective NLM refinement
    # --------------------------------------------------
    refined, mask = selective_nlm_refine(denoised, noisy)

    # --------------------------------------------------
    # Step 5: Compute metrics
    # --------------------------------------------------
    metrics = compute_metrics(img, noisy, denoised)
    print("\n== CNN Denoising Metrics ==")
    for k, v in metrics.items():
        print(f"{k}: {v:.3f}")

    # --------------------------------------------------
    # Step 6: Evaluate hybrid refinement
    # --------------------------------------------------
    from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

    psnr_nlm = psnr(img, refined)
    ssim_nlm = ssim(img, refined, data_range=255)
    print(f"\n== After Selective NLM Refinement ==")
    print(f"PSNR (Hybrid): {psnr_nlm:.2f} dB")
    print(f"SSIM (Hybrid): {ssim_nlm:.4f}")

    # --------------------------------------------------
    # Step 7: Display results
    # --------------------------------------------------
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    titles = ["Original", "Noisy", "DnCNN", "Refined (Hybrid)"]
    for a, img_, title in zip(ax, [img, noisy, denoised, refined], titles):
        a.imshow(img_, cmap="gray")
        a.set_title(title)
        a.axis("off")

    plt.tight_layout()
    plt.show()

    # --------------------------------------------------
    # Step 8: Save output (optional)
    # --------------------------------------------------
    os.makedirs("results", exist_ok=True)
    from PIL import Image

    Image.fromarray(refined).save("results/hybrid_output.png")
    print("\n📸 Saved result to results/hybrid_output.png")


if __name__ == "__main__":
    main()
