# VISIONGUARD AI — Known Limitations & Responsible AI Boundaries

## 1. Ethical & Scope Boundaries
- **Decision-Support Platform Only**: VISIONGUARD AI surfaces spatial, temporal, and occupancy cues for human operators. It does not determine criminal intent or classify human behavior/violence.
- **No Biometric Identification**: The platform intentionally omits facial recognition, gait fingerprinting, or any personally identifiable re-identification across disconnected video sessions.
- **No Uncalibrated Spatial Claims**: Without camera intrinsic/extrinsic calibration (homography matrix), the system cannot validly compute people per square metre (`people/m²`) or real-world speed (`m/s`). All density counts use frame/region people counts, and movement velocities are reported strictly in image-plane pixels per second (`px/s`).

## 2. Technical & Operational Limitations
- **Perspective Foreshortening**: Pixel-space speed (`px/s`) depends on distance from the camera; objects near the foreground appear to move faster in pixels than objects near the horizon.
- **Occlusion & Small Object Sensitivity**: Pretrained `yolov8n.pt` prioritizes throughput over maximum recall on heavily occluded crowds or tiny distant figures.
- **CPU Inference Latency**: When running without an NVIDIA CUDA-enabled PyTorch runtime, frame processing runs on CPU (typically several FPS depending on resolution and `FRAME_INTERVAL`), making batch/asynchronous analysis appropriate rather than zero-latency real-time streaming.
- **Video Codec Constraints**: OpenCV writes browser-playable `.webm` (`VP80`) streams cleanly without external Cisco OpenH264 or system `ffmpeg` binaries, though H.264 hardware encoding requires installing `openh264` or `ffmpeg` in production environments.
- **Live Camera Streams (Future Work)**: Live RTSP/webcam analytics is intentionally excluded from the MVP to avoid unverified partial implementations; the modular `iter_video_frames` abstraction can be extended to RTSP sources in future iterations.
