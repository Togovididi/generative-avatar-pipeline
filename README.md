# Generative Avatar Pipeline

**Automated weekly batch pipeline generating stylized portrait illustrations from profile photos using Stable Diffusion — deployed on AWS SageMaker.**

Built over 4 months as the sole engineer. In production. 10,000+ avatars generated.

> Source code is not publicly available — this system was built for a commercial platform. This document covers the full architecture, key decisions, trade-offs, and engineering challenges.

---

## Problem

A staffing platform protects its business model by anonymizing freelancer profiles before client introductions — preventing direct contact outside the platform.

The previous solution: a binary icon (male/female silhouette). Functional, but impersonal. Profiles felt generic and did not convey the diversity of a 6,000-person network.

The goal: transform each professional's real photo into a stylized line-drawing portrait — recognizable as human, anonymous enough to protect identity. A profile that remains engaging without revealing who the person is.

The request: "We want drawn avatars generated from the professionals' photos."

No technical specification. Full autonomy on architecture and implementation.

---

## Why This Approach

**Stable Diffusion + ControlNet over a style transfer API:** Commercial style-transfer APIs produce inconsistent, unpredictable results across different photos. Stable Diffusion with ControlNet Canny gives full control over the generation: the structural lines of the face drive the output, ensuring the result is always a coherent portrait rather than an artistic filter applied blindly.

**On-demand GPU over always-on instance:** The batch runs once per week. A GPU instance running 24/7 would cost ~$360/month for processing that takes a few hours per week. An on-demand instance that starts, processes the batch, and stops automatically costs a fraction of that.

**SageMaker Notebook Instance over EC2:** SageMaker provides managed lifecycle configurations — shell scripts that execute on startup and shutdown. This enabled clean start/stop automation without managing EC2 userdata or custom AMIs.

**Batch over real-time:** Avatar generation takes ~15 seconds per image. Real-time generation per profile view would be prohibitively slow. Weekly batch processing at 3 AM covers all new and updated profiles with zero impact on user-facing latency.

---

## Architecture

```mermaid
graph TD
    A[EventBridge - Sunday 3 AM cron] --> B[Start Lambda]
    B --> C[Start SageMaker Notebook Instance - ml.g4dn.xlarge GPU]
    C --> D[Lifecycle Config runs generate_images.py]
    D --> E[Fetch profile list and photos from platform API]
    E --> F[Step 1 - R-ESRGAN 4x+ Upscaling]
    F --> G[Step 2 - rembg Background Removal]
    G --> H[Step 3 - OpenCV Canny Edge Detection]
    H --> I[Step 4 - Stable Diffusion 1.5 + ControlNet Canny via Automatic1111 API]
    I --> J[Styled portrait]
    J --> K[Upload to platform API with HMAC signature]
    K --> L{More profiles?}
    L -- Yes --> F
    L -- No --> M[Auto-stop instance via network activity monitor]
    M --> N[Email report via Mailjet SMTP]
    N --> O[CloudWatch logs archived]
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| GPU compute | AWS SageMaker Notebook Instance (ml.g4dn.xlarge — NVIDIA T4) |
| Image generation | Stable Diffusion 1.5 (pruned_emaonly checkpoint) + ControlNet Canny |
| Generation server | Automatic1111 (AUTOMATIC1111/stable-diffusion-webui) |
| Upscaling | R-ESRGAN 4x+ (via Automatic1111 extras API) |
| Background removal | rembg (ONNX segmentation model) |
| Edge detection | OpenCV Canny (thresholds: 100–200) |
| Scheduling | AWS EventBridge (weekly cron) |
| Orchestration | AWS Lambda (start/stop SageMaker instance) |
| Monitoring | AWS CloudWatch (centralized logs) |
| Notifications | Mailjet SMTP (execution report) |
| Storage | AWS S3 (model backup, configuration) |
| Language | Python 3.9 |

---

## Processing Pipeline Detail

Each avatar goes through 4 sequential steps:

**Step 1 — Upscaling (R-ESRGAN 4x+)**
Many profile photos are low-resolution (100-200px). R-ESRGAN is a neural network specialized in super-resolution — it reconstructs plausible high-frequency detail rather than simply interpolating. This dramatically improves results on small or blurry input photos.

**Step 2 — Background Removal (rembg)**
Removes the background to isolate the subject. This reduces noise in the subsequent edge detection step and prevents background patterns (office walls, outdoor scenes) from interfering with the Canny edge map.

**Step 3 — Edge Detection (OpenCV Canny)**
Extracts the structural lines of the face — the contours that define the portrait. These edges serve as the conditioning input for ControlNet. Thresholds were calibrated at 100 (lower) and 200 (upper) through systematic manual testing across diverse photo types.

**Step 4 — Controlled Stylized Generation (SD 1.5 + ControlNet Canny)**
Stable Diffusion generates a new image conditioned on the Canny edge map. The ControlNet guidance ensures the output face structure matches the input. The final prompt, after hundreds of iterations:

```
"a line drawing lineart linework, minimalist, vector style, comics style,
black and white, monochrome, beautiful smiling [man/woman]"
```

The gender token is injected dynamically from the profile metadata. A fixed seed ensures batch-to-batch reproducibility.

---

## Key Challenges

### 1. Reproducibility: Playground vs API

The prompt and parameters that produced excellent results in Automatic1111's web UI gave different results when called via the API directly. The same seed, same model, same parameters — different output.

After investigation: the web UI applies additional preprocessing and sampler state initialization not exposed in the API.

**Solution:** Rather than calling the raw API, I expose the web UI itself via Ngrok (an authenticated HTTP tunnel) and call its internal REST endpoints — the same ones the browser calls when the user clicks "Generate." This guarantees identical behavior between manual testing and automated production runs.

This is an unconventional choice, but it solves the reproducibility problem completely. The trade-off: Ngrok adds a network hop, adding ~50ms latency per call. Acceptable for a batch process.

### 2. Lambda Constraints for GPU Workloads

The initial proposal from my technical lead was to run generation inside AWS Lambda. I identified this as infeasible early:

- Stable Diffusion model checkpoints are 2–7 GB — exceeding Lambda's 10 GB ephemeral storage and package size limits
- Lambda has no GPU support
- The 15-minute timeout would not accommodate a batch of thousands of images

**Proposed alternative:** On-demand SageMaker Notebook Instance with automated start/stop, switching from serverless to a managed GPU instance only activated during processing. This proposal was approved and became the production architecture.

### 3. Auto-Stop Logic

If the stop mechanism fails, the GPU instance continues running indefinitely at ~$0.50/hour. I implemented a network-activity-based auto-stop:

```python
# Simplified auto-stop logic
def check_and_stop():
    current_bytes = get_network_bytes_out()
    if current_bytes - previous_bytes < IDLE_THRESHOLD:
        idle_seconds += POLL_INTERVAL
        if idle_seconds >= IDLE_LIMIT:
            stop_instance()
    else:
        idle_seconds = 0
```

The script runs as a background daemon. If the main processing script crashes or hangs without network output for a defined period, the instance stops itself. This prevents runaway costs from any failure mode.

### 4. Edge Cases at Scale

Processing 6,000+ photos surfaces every possible input issue:

| Problem | Solution |
|---------|----------|
| Very low resolution photos | R-ESRGAN upscaling recovers most cases |
| Profile photos with dark backgrounds | rembg isolation reduces interference |
| Side-profile or angled faces | Canny still extracts usable contours; output degrades gracefully |
| Missing gender data | Fallback to gender-neutral "UNKNOWN" token in prompt |
| API timeout on single photo | Per-image try/except with logging; batch continues |

---

## Trade-offs

**Ngrok tunnel for Automatic1111 vs raw SD API:** Introduces an external dependency (Ngrok service) and a network hop. The alternative — fixing the API reproducibility issue — would require deep debugging of the Automatic1111 source code. The Ngrok approach is pragmatic and stable.

**Stable Diffusion 1.5 vs newer models (SDXL, SD 3):** SD 1.5 with ControlNet Canny produces consistently clean line drawings. Newer models generate higher-fidelity images but are harder to control for a specific minimalist style and require larger GPU instances. For this use case — consistent, reproducible line drawings — SD 1.5 is the right choice.

**Batch over real-time:** A real-time endpoint would allow instant avatar generation on profile creation. The additional infrastructure complexity (always-on GPU, API latency management) was not justified given that new profiles are processed within one week.

---

## Results

| Metric | Value |
|--------|-------|
| Avatars generated | ~10,000 |
| Processing time per avatar | ~15 seconds |
| Success rate | 99% |
| Manual retouching required | None |
| Batch frequency | Weekly (Sunday 3 AM) |
| GPU cost per batch | A few euros (on-demand, auto-stop) |
| Time in production | Several months |

---

## Future Improvements

- **Trigger on profile creation** rather than weekly batch, using a webhook-driven architecture (S3 + Lambda) to reduce the delay between profile creation and avatar availability.
- **A/B test newer ControlNet models** (depth, normal maps) to evaluate whether they produce better results on challenging photos (strong side lighting, unusual angles).
- **Automated quality scoring** using a face detection confidence score to flag low-quality outputs for manual review, replacing the current manual spot-check process.
