# Security

## Upload path

- Allowed types: PNG, JPEG
- Max bytes: `API_MAX_UPLOAD_BYTES` (default 5 MiB)
- Max side: `API_MAX_IMAGE_SIDE` (default 1024)
- Filenames are stripped to the final path segment; `..` is rejected
- Decode via Pillow; corrupt bytes return `corrupt_image`

## Secrets

Never commit `.env`, cloud keys, or MVTec archives. `.env.example` has no credentials.

## Models

Checkpoints in `artifacts/models/` are tiny smoke weights. Do not load untrusted pickle/`torch.load` files from outside this project. Autoencoder load uses `weights_only=True`.

## Supply chain

GitHub Actions + Dependabot for pip, npm, and actions. CI does not download MVTec or VLMs.

## Honest failure mode

If no detector is on disk, `/ready` and `/api/v1/inspect` return **503**.
