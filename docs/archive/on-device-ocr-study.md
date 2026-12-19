> **Archive:** this document is kept for history and does not reflect the current state of the project (the study was rejected: the phone stays only a camera).

# OCR right on the phone: a study for sub-reader

Date: 13.12.2026. Context: [architecture.md](../architecture.md) ("concept 2": video from the phone goes to the PC, OCR is done on the PC) and [tools-catalog.md](tools-catalog.md).

Legend: ✅ — checked against official documentation or source code (link nearby); ⚠️ — not checked or a secondary source; **(estimate)** — my number without a measurement. I found no benchmarks for the "S24 + PP-OCRv5 eslav" combination, so all speed figures for the S24 are estimates.

---

## Short answer

**Yes, Russian OCR can be done entirely on a Galaxy S24**, but not through Google ML Kit: ML Kit Text Recognition v2 still has no Russian. The working path is the same model as on the PC, **PP-OCRv5 `eslav_mobile_rec`**. It can be run through ONNX Runtime Android (PaddleOCR has an official Android SDK on ORT) or through ncnn (there is an open demo project with a Cyrillic model and a live camera). There is a latency gain compared with sending video to the PC, but it is **moderate: about 30–80 ms (estimate) out of the total ~300–400 ms**. The main part of the budget is still taken by TTS and waiting for the subtitle to settle. We gain more in stability: no video jitter over Wi-Fi, no H.264 artifacts on the letters, the frame is analyzed at full resolution. **Recommendation:** build a Kotlin application on CameraX on the phone. It cuts out the subtitle strip and detects a text change. The first step is a hybrid: a small ROI picture goes to the PC. The second step is OCR on the phone, JSON with the text goes to the PC. Channel: WebSocket over USB (`adb reverse`), fallback — Wi-Fi with `WIFI_MODE_FULL_LOW_LATENCY`.

---

## 0. Which processor the S24 has and what it means

| Model | SoC | Where sold |
|---|---|---|
| Galaxy S24 / S24+ (SM-S921B, SM-S926B etc., index **B**) | **Exynos 2400** (CPU 10 cores, GPU Xclipse 940 on RDNA3, Samsung NPU) | Europe, the UK, India, the UAE and most other markets. In Russia mostly these versions are imported ⚠️ |
| Galaxy S24 / S24+ (indexes U/U1/0/N) | **Snapdragon 8 Gen 3 for Galaxy** (Adreno 750, Hexagon NPU v75) | USA, Canada, China, Taiwan, Hong Kong, Korea |
| Galaxy S24 Ultra | Snapdragon 8 Gen 3 for Galaxy | everywhere |

Sources: [Android Authority](https://www.androidauthority.com/samsung-galaxy-s24-snapdragon-vs-exynos-countries-3402659/), [GSMArena](https://www.gsmarena.com/samsung_galaxy_s24_and_s24_exynos_snapdragon_split_confirmed-news-61246.php), [SamMobile](https://sammobile.com/news/galaxy-s24-series-exynos-snapdragon-countries). You can find out your variant like this: `adb shell getprop ro.soc.model` (or `ro.hardware`, `ro.product.model`).

**What this means for acceleration:**

- **CPU (ARM64, NEON/XNNPACK)** is equally available on both variants. For a tiny rec model (~2M parameters) this is the main and most predictable path. The ncnn author writes directly in his demo: *"Most small models run slower on GPU than on CPU, this is common"* ✅ ([nihui/ncnn-android-ppocrv5](https://github.com/nihui/ncnn-android-ppocrv5)).
- **GPU.** On Snapdragon this is the Adreno 750 (OpenCL, Vulkan, well supported by LiteRT GPU and ncnn Vulkan). On Exynos this is the Xclipse 940: in synthetics OpenCL is on the level of the Adreno 750 ([Wccftech](https://wccftech.com/exynos-xclipse-940-slower-than-the-snapdragon-8-gen-3-adreno-750-in-opencl-vulkan-tests/)), but how the LiteRT GPU delegates and ncnn Vulkan work with it, I did not check ⚠️.
- **NPU.** NNAPI is declared deprecated in Android starting with Android 15 ✅ ([NNAPI Migration Guide](https://developer.android.com/ndk/guides/neuralnetworks/migration-guide)), it should not be relied on.
  - Snapdragon: ONNX Runtime QNN EP (the Maven package `onnxruntime-android-qnn`, [documentation](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html)) and LiteRT NPU (the Qualcomm runtime for Hexagon v75) ✅.
  - Exynos: LiteRT declares "Samsung Exynos AI LiteCore", but there is no ready runtime module, the dispatch library has to be built from source ✅ ([LiteRT NPU](https://developers.google.com/edge/litert/next/npu)). For a home project this is impractical.
  - Conclusion: **we do not need the NPU for our task.** A rec model with a dynamic input width fits an NPU poorly: fixed shapes and quantization are usually needed. The gain on a model of this size is doubtful (estimate).
- **OS:** the S24 shipped with Android 14 and gets updates. In December 2026 it is probably on Android 16 / One UI 8.x ⚠️. Any of these versions suits us: CameraX, a foreground service and a low-latency WifiLock are available since Android 10–14.

---

## 1. OCR on the phone: options

### 1.1 Google ML Kit Text Recognition v2 — **no Russian** ❌

- **What it is:** a free on-device OCR from Google (`com.google.mlkit:text-recognition`), nicely integrated with CameraX (`MlKitAnalyzer`).
- **Russian:** **not supported** ✅. The official languages page ([v2/languages](https://developers.google.com/ml-kit/vision/text-recognition/v2/languages)) supports only the Latin, Chinese, Devanagari, Japanese and Korean scripts. Russian is not among the 37 "supported" languages. A "Cyrillic script model" is mentioned only in the "mapped languages" table (for Ossetian and Turkmen), and it cannot be selected through the public API: there is no `TextRecognizerOptions` class for Cyrillic.
- **Conclusion:** not suitable for "Name: text" subtitles in Cyrillic.

### 1.2 PP-OCRv5 `eslav` / `cyrillic` via ONNX Runtime Android — **the main candidate** ✅

- **What it is:** the same PaddleOCR models as in the PC plan. `eslav_PP-OCRv5_mobile_rec` covers Russian, Belarusian, Ukrainian and English. Accuracy on the internal set is 81.6% per the [multilingual models page](https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html) (tools-catalog has 85.8% from the release notes; the sources disagree ⚠️). `cyrillic_PP-OCRv5_mobile_rec` gives 80.27%.
- **A ready ONNX model:** [PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx) (`inference.onnx` + `inference.yml`, updated 05.2026) ✅. The character dictionary lies right in `inference.yml` (`PostProcess.character_dict`) ✅.
- **The official PaddleOCR Android SDK:** [`deploy/ppocr-android`](https://github.com/PaddlePaddle/PaddleOCR/tree/main/deploy/ppocr-android) ✅. It is Kotlin, ONNX Runtime 1.21.1, OpenCV, minSdk 26, Apache-2.0. API: `PaddleOCR.create(context, config, engineConfig, detModelAssetPath, recModelAssetPath, recConfigAssetPath)`, then `recognize(bitmap)`. The result contains timings by stage ([documentation](https://www.paddleocr.ai/v3.7.0/en/version3.x/inference_deployment/cross_platform/android_deployment.html)).
  - PP-OCRv5_mobile and PP-OCRv6 are officially verified. Multilingual rec models are not mentioned in the documentation, but the rec config is supplied as `inference.yml`, so substituting eslav will most likely work without code changes ⚠️ (not checked).
  - By the code (`ORTSessionManager.kt`) only the ORT CPU EP is used with `numThreads=4` by default. XNNPACK, NNAPI and QNN are not connected ✅. The XNNPACK EP is part of the standard `onnxruntime-android` ✅ ([XNNPACK EP documentation](https://onnxruntime.ai/docs/execution-providers/Xnnpack-ExecutionProvider.html)), it can be added and compared.
  - There is no live camera in the demo, only picking a picture from the gallery. The camera would have to be added through CameraX by ourselves.
  - The rec preprocessor: height 48, width proportional, maximum 3200 ✅ (`RecPreprocessor.kt`).
- **The speed measurement I managed to find:** the documentation has an example benchmark output: device GM1900 (OnePlus 7, Snapdragon 855, 2019), Android 9, 5 lines, **recognition 66.2 ms for all 5 lines**, detection 348.7 ms, cold load 158 ms ✅. This is a single run of an old model (v5 mobile, Chinese dictionary, which is larger than eslav), not an official benchmark.
- **Estimate for the S24:** the S24's single-thread CPU is about 1.5–2.5 times faster than the SD855 (estimate). So **rec of one or two lines will take ~5–30 ms** (estimate), the detector (if needed) ~80–200 ms (estimate). We do not need the detector: we cut the lines ourselves, by the mask projection.

### 1.3 PP-OCRv5 via ncnn — **a ready demo with Cyrillic and a live camera** ✅

- [nihui/ncnn-android-ppocrv5](https://github.com/nihui/ncnn-android-ppocrv5): by the ncnn author, actively updated (10.2026), a ready APK exists. NDK camera, live recognition, a choice of CPU or GPU (Vulkan). The models were converted to a dynamic input shape.
- [MistAsh/ncnn-android-ppocrv5-ru-fuzzy](https://github.com/MistAsh/ncnn-android-ppocrv5-ru-fuzzy): a fork where the Chinese rec model is **replaced by `cyrillic_PP-OCRv5_mobile_rec`** (converted to ncnn) ✅ per the README. It recognizes on a button press, not as a stream.
- Ready ncnn weights for eslav and cyrillic: [HF qefro/pp-OCRv5-6-ncnn](https://huggingface.co/developerabu/pp-OCRv5-6-ncnn) ⚠️ (a third-party repository).
- **Pros:** native C++, very fast on ARM, the demo already handles the camera. **Cons:** C++/JNI code, building with the NDK, opencv-mobile, ncnn. There are no speed figures in the README.

### 1.4 PP-OCRv5 via LiteRT (TFLite)

- [iFleey/PPOCRv5-Android](https://github.com/iFleey/PPOCRv5-Android): CameraX, live OCR, LiteRT with GPU (OpenCL) and a fallback CPU XNNPACK, FP16 .tflite. Only the main models (CJK + Latin, `keys_v5.txt`), no Cyrillic. We would have to convert eslav to .tflite ourselves ⚠️. The author writes about a "2-4x speedup" on the GPU without per-device figures. For us it is interesting as a code sample of "CameraX → JNI → OCR".

### 1.5 Paddle Lite / FastDeploy

- Paddle Lite: an official shell demo in `Paddle-Lite-Demo` (branch `feature/paddle-x`), Paddle Lite 2.14rc, CPU only (`valid_targets=arm`), PP-OCRv3/v4/v5 mobile verified ✅ ([documentation](https://www.paddleocr.ai/v3.3.1/en/version3.x/deployment/on_device_deployment.html)). PaddleOCR itself moved to ONNX Runtime for Android in 3.7 (see 1.2). Paddle Lite can be considered a fading path ⚠️.
- [equationl/paddleocr4android](https://github.com/equationl/paddleocr4android): a convenient wrapper over Paddle Lite (v1.3.0, 02.2026). Multilingual models have to be converted to `.nb` ourselves ⚠️.
- FastDeploy for Android has had no new releases. I do not recommend it ⚠️ (not re-checked).

### 1.6 MNN

- [alibaba/MNN](https://github.com/alibaba/MNN) 3.6.2 (10.2026) is actively developed. RapidOCR can use MNN as a backend on the PC. I found no ready Android demo with eslav. There is no point in choosing it over ORT or ncnn.

### 1.7 RapidOCR on Android

- [RapidAI/RapidOcrAndroidOnnx](https://github.com/RapidAI/RapidOcrAndroidOnnx): the last release 1.3.0 of 02.2023, PP-OCRv3 models, no Cyrillic ✅ (per the GitHub API). Effectively abandoned. It was replaced by the official `ppocr-android` from PaddleOCR.

### 1.8 Tesseract4Android (rus)

- [adaptech-cz/Tesseract4Android](https://github.com/adaptech-cz/Tesseract4Android) 4.9.0 (06.2025), Apache-2.0, Tesseract 5. Needs `rus.traineddata` (tessdata_fast or best).
- Russian is supported ✅. Speed per line — tens to hundreds of ms (estimate). On a camera shot of a screen (moiré, subtitle outline) Tesseract's LSTM is usually worse than PP-OCR (estimate). Suitable as a simple fallback, but not as the main one.

### 1.9 Gemini Nano / ML Kit GenAI, Galaxy AI, built-in APIs — **not suitable**

- **ML Kit GenAI Prompt API** (`com.google.mlkit:genai-prompt`, GA) accepts an image and text ✅ ([documentation](https://developers.google.com/ml-kit/genai/prompt/android)). But **the Galaxy S24 is not in the lists of supported devices**: for Samsung starting from the S25 ✅ ([GenAI overview](https://developers.google.com/ml-kit/genai)). Besides, the API works only in the foreground, there is a battery quota (`PER_APP_BATTERY_USE_QUOTA_EXCEEDED`), and a single image encoding takes ~0.6–0.8 s even on a Pixel 10 Pro ✅ ([Android Developers blog, 08.2025](https://android-developers.googleblog.com/2025/08/the-latest-gemini-nano-with-on-device-ml-kit-genai-apis.html)). For subtitles with a latency of tens of ms this is no good.
- **ML Kit GenAI Image Description** describes a scene, does not recognize text, and only in English ✅ ([documentation](https://developers.google.com/ml-kit/genai/image-description/android)).
- **Galaxy AI** (AI Select, text extraction in the Gallery etc.) — user-facing features. I found no public API for third-party applications ⚠️. Exynos AI Studio (formerly ENN SDK) is NPU tooling, not an OCR service.
- **There is no built-in OCR API in Android.** Google Lens works only through the UI, without a programmatic interface.

### 1.10 Summary of OCR on the phone

| Option | Russian | Rec speed for 1–2 lines on the S24 | Readiness | Verdict |
|---|---|---|---|---|
| ML Kit Text Recognition v2 | ❌ no | — | high | not suitable |
| PP-OCRv5 eslav + ONNX Runtime (PaddleOCR `ppocr-android`) | ✅ | ~5–30 ms (estimate) | an official Kotlin SDK, no camera | **main** |
| PP-OCRv5 eslav/cyrillic + ncnn (nihui / MistAsh) | ✅ (cyrillic is already in the fork) | ~5–30 ms (estimate) | a demo with a camera, C++ | **alternative** |
| PP-OCRv5 + LiteRT (iFleey) | needs conversion | GPU/CPU, no figures | a demo with CameraX | a code sample |
| Paddle Lite | needs `.nb` conversion | CPU | fading | no |
| Tesseract4Android rus | ✅ | tens to hundreds of ms (estimate) | high | fallback |
| Gemini Nano / GenAI | S24 not supported | ≥0.6 s for encoding alone | — | no |

### 1.11 Heating and battery over 2 hours

- The camera on Samsung flagships heats the phone a lot. Samsung forums write about heating within minutes of camera use and about the camera going dark or limiting operation on overheating ⚠️ (these are user reports, not measurements: [Samsung Community](https://eu.community.samsung.com/t5/galaxy-s24-series/samsung-s24-ultra-overheating-and-draining-battery-while-using/td-p/9278852)). The Exynos version is complained about separately ⚠️.
- **How to reduce heating (estimates and practice):**
  - Analysis resolution: not 4K, but 1280×720 or 1920×1080 (CameraX `ImageAnalysis` defaults to 640×480 ✅). For the large subtitle text 1080p is usually enough (estimate).
  - 30 fps instead of 60, if measurements show 30 is enough.
  - **Do not encode video** (this is the main advantage of OCR on the phone) and do not keep `Preview` at full brightness. The screen must stay on (see section 2), but the brightness can be set to the minimum.
  - Run OCR only on a text change (this is already built into the change detector), not on every frame.
  - Watch `PowerManager.getThermalHeadroom()` and `addThermalStatusListener()` and lower the fps as the temperature rises.
  - Charging: charging heats more than running from the mains. Samsung has "Pause USB PD charging when gaming" (power bypassing the battery), but it works **only for games in Game Booster** and requires PPS charging ≥25 W ✅ ([Samsung](https://www.samsung.com/uk/support/apps-services/pause-usb-pd-power-delivery-charging-when-gaming-feature-on-your-galaxy-device)). Whether it works if our own application is added to Game Launcher as a game is not checked ⚠️. Another option is "Battery protection" (charging to 80%): when the battery is full, it heats less ⚠️.
  - Take off the case, place the phone so that its back is ventilated, keep it away from the warm TV.
- **Battery:** with a charger of 15–25 W connected there should be no discharge over 2 hours. Camera + CPU + screen consume, by estimate, 3–6 W (estimate). When powered from a PC USB port (USB 2.0/3.0, 2.5–4.5 W) **the phone may slowly discharge** (estimate). The USB communication variant needs a hub with separate power or a PC port with PD.

---

## 2. The phone ↔ PC communication channel

The traffic is tiny: a few messages per second of ~200–500 bytes of JSON (or 5–30 KB with the hybrid with an ROI picture). So everything is decided by the **latency and jitter of one small packet**, not by throughput.

### 2.1 Protocol comparison

| Option | Small-message latency (estimate) | Android complexity | PC complexity (Python) | Comment |
|---|---|---|---|---|
| **Plain TCP** (JSON lines, `\n`) + `TCP_NODELAY` | ≈ network RTT/2, +0 | `java.net.Socket`, simple | `asyncio.start_server`, simple | minimal overhead; reconnection is written by hand |
| **WebSocket** (OkHttp on the phone, `websockets` on the PC) | ≈ like TCP (+2–14 bytes of frame) | OkHttp, simple | `websockets`, simple | ping/pong, clear frames, easy to debug; **recommended** |
| UDP | ≈ RTT/2, without retransmission delays | simple | simple | a lost packet means a lost utterance; acks and retries would have to be built. The gain over TCP on a LAN is units of ms (estimate) |
| HTTP POST / long-poll | +1–5 ms per request (estimate) | simple | FastAPI/aiohttp | extra headers, and long-poll adds one more delay for nothing |
| MQTT | +broker (Mosquitto), +1–5 ms (estimate) | Paho/HiveMQ | paho-mqtt | an extra process; useful only if there are many consumers |
| gRPC (streaming) | ≈ TCP + HTTP/2 | grpc-kotlin + protobuf, heavier | grpcio | a strict schema, but excessive for one message type |
| WebRTC DataChannel | ≈ UDP/SCTP, but ICE, DTLS, signaling | heavy | aiortc | makes sense only if video is streamed at the same time |
| **ADB over USB** (`adb reverse tcp:8765 tcp:8765`) | ~1 ms and stable (estimate) | the app connects to `127.0.0.1:8765` | the server listens on localhost | no Wi-Fi, no jitter; the phone charges at the same time; USB debugging is needed (it is already needed for scrcpy) |

### 2.2 Wi-Fi: what to pay attention to

- **Wi-Fi power-save mode** (802.11 power save, "doze") makes the phone wake up only for beacons and DTIM. So packets to and from the phone may wait up to ~100–300 ms (estimate, depends on the router's DTIM). Transmission from the phone is affected less than reception, but it is still affected.
- **Solution:** `WifiManager.createWifiLock(WIFI_MODE_FULL_LOW_LATENCY, tag).acquire()` (since Android 10) ✅ ([WifiManager](https://developer.android.com/reference/android/net/wifi/WifiManager#WIFI_MODE_FULL_LOW_LATENCY), [AOSP Wi-Fi low latency](https://source.android.com/docs/core/connect/wifi-low-latency)):
  - the framework explicitly disables power save, and the driver may reduce scanning and roaming;
  - **the lock works only if** the phone is connected to an access point, **the screen is on and the application is in the foreground** ✅;
  - `WIFI_MODE_FULL_HIGH_PERF` is deprecated (API 34) and automatically replaced by LOW_LATENCY ✅;
  - check that the mode really switched on: `adb shell cmd wifi force-low-latency-mode enabled` for a test and `ping` from the PC to the phone with and without the mode, as in the AOSP methodology ✅.
- A typical LAN RTT on 5 GHz without load is 2–10 ms, with rare spikes of tens of ms (estimate; depends on the router and the air). 2.4 GHz and a busy air give more spikes. It is better to keep the phone and the PC on one 5/6 GHz network and connect the PC to the router by cable.
- **Discovering the PC:** the simplest is a fixed PC IP (a DHCP reservation on the router) in the application settings. NSD/mDNS (`NsdManager` on Android, `zeroconf` in Python) is more convenient, but adds code and sometimes glitches on Windows (firewall, several network adapters) ⚠️. For the USB variant discovery is not needed, it is always `127.0.0.1`.

### 2.3 How to keep the camera and screen on for 2 hours

- **Best of all — a foreground Activity** with `FLAG_KEEP_SCREEN_ON` (or `android:keepScreenOn`), minimal brightness and a camera preview (can be small). This also satisfies the conditions of the LOW_LATENCY WifiLock (screen on, application in the foreground).
- Additionally a foreground service of type `camera` (`FOREGROUND_SERVICE_CAMERA`, Android 14+). The camera falls under the while-in-use restriction: **such a service cannot be started from the background**, only while the application is visible ✅ ([FGS types](https://developer.android.com/develop/background-work/services/fgs/service-types#camera)). The service insures against the system killing the process if the application is accidentally minimized.
- Turn off battery optimization for the application (Settings → Apps → Battery → "Unrestricted") and remove it from Samsung's "sleeping apps" ⚠️ (Samsung's menu depends on the One UI version).
- `PARTIAL_WAKE_LOCK` is not needed with the screen on. But if one day you want to work with the screen off, keep in mind: the LOW_LATENCY lock does not work then.

### 2.4 Message format

One JSON line per event (NDJSON over TCP or a WebSocket text frame):

```json
{
  "v": 1,
  "type": "line",            // line | clear | roi | hello | ping
  "seq": 1842,
  "t_frame_ns": 123456789000,   // the frame's SensorTimestamp (elapsedRealtimeNanos)
  "t_settled_ns": 123456840000, // the text settled
  "t_sent_ns": 123456861000,    // sent
  "text": "Иван: Где ты был всю ночь?",
  "speaker": "Иван",            // can also be parsed on the PC, here — for debugging
  "lines": [{"text": "Иван: Где ты был всю ночь?", "conf": 0.97}],
  "ocr_ms": 14.2,
  "engine": "ppocrv5-eslav-ort"
}
```

- Speaker parsing and voice choice are better **left on the PC**: pymorphy3, RapidFuzz and the config are already there. Raw text and confidence come from the phone.
- To measure latency, common clocks are needed: on connection do a `ping/pong` exchange and estimate the phone's clock offset relative to the PC (as in NTP, by minimal RTT). Then the PC metrics show the latency of the "frame → PC" stage.
- For the hybrid: `type: "roi"` with an `img` field (base64 PNG/JPEG) or a binary WebSocket frame with a small header.

### 2.5 Channel recommendation

**WebSocket. The main transport is USB via `adb reverse`, the fallback is Wi-Fi with the LOW_LATENCY WifiLock and a fixed IP.**

Why: the phone needs power for 2 hours anyway, and scrcpy already requires ADB. One USB cable to the PC (through a powered hub) gives both charging and a latency of about 1 ms without spikes. The application code is the same for both paths, only the address changes (`127.0.0.1` or the PC's IP). If ADB does not suit for some reason, TCP is only slightly simpler than WebSocket, so the choice between them is a matter of taste. WebSocket is more convenient because of the built-in keepalive and frames.

---

## 3. Latency comparison: three architectures

**Architectures:**
- **A. Video → PC → OCR** (the current plan): scrcpy/DroidCam, H.264, OCR on the PC.
- **B. OCR on the phone → text**: CameraX `ImageAnalysis` → ROI → change detector → PP-OCRv5 eslav on the phone → JSON to the PC → TTS.
- **C. Hybrid ROI**: CameraX → ROI → change detector on the phone → a PNG/JPEG of the subtitle strip (5–30 KB) → OCR on the PC → TTS.

Time is counted from the moment the subtitle appeared on the TV screen. The TV's own latency is not counted: it is the same for all variants. Camera 30 fps unless stated otherwise.

| # | Stage | A: video → PC | B: OCR on the phone | C: hybrid ROI | Source |
|---|---|---|---|---|---|
| 1 | Waiting for the exposure start + exposure | 0–33 ms | 0–33 ms | 0–33 ms | inovex, Pixel 2 ✅ |
| 2 | Sensor readout + ISP → frame in the application | ~24 ms | ~24 ms | ~24 ms | inovex: "24 ms sensor to application" ✅ (Pixel 2; not measured on the S24) |
| 3 | Hardware H.264 encoding | 5–20 ms (estimate) | — | — | — |
| 4 | Transfer | USB: 1–5 ms; Wi-Fi: 3–30 ms, I-frames of 50–150 KB give peaks (estimate) | — (later, stage 10) | — (later, stage 10) | — |
| 5 | Decoding on the PC | 3–15 ms (estimate) | — | — | — |
| 6 | Display in the scrcpy window + window capture (if window capture is used) | 0–33 ms (1–2 vsync, estimate) | — | — | — |
| 7 | Warp + ROI + mask | 2–10 ms (PC) | 1–5 ms (Y plane only, a small ROI, estimate) | 1–5 ms (estimate) | — |
| 8 | Change detector + waiting for "settled" (1–2 frames) | 33–67 ms | 33–67 ms | 33–67 ms | the same; at 60 fps 17–33 ms |
| 9 | OCR of 1–2 lines | 10–40 ms PC CPU (estimate from the catalog: 20–80) | 5–30 ms S24 CPU (estimate; the reference is 66 ms for 5 lines on the SD855 ✅) | PNG/JPEG encoding 1–5 ms + OCR on the PC 10–40 ms (estimate) | — |
| 10 | Result transfer | — | JSON ~300 B: USB ~1 ms, Wi-Fi 2–10 ms (estimate) | 5–30 KB: USB 1–2 ms, Wi-Fi 3–15 ms (estimate) | — |
| 11 | Parsing, voice | <5 ms | <5 ms | <5 ms | — |
| 12 | TTS to first sound | 150–180 ms | 150–180 ms | 150–180 ms | **the user's measurement** (Silero v5_6_ru, a ~4.4 s phrase) ✅ |
| 13 | WASAPI audio buffer | 10–30 ms | 10–30 ms | 10–30 ms | estimate from the catalog |
| | **Total (USB)** | **≈ 240–460 ms** | **≈ 225–375 ms** | **≈ 230–390 ms** | all sums are estimates |
| | **Total (Wi-Fi)** | **≈ 245–490 ms + spikes** | **≈ 225–385 ms** | **≈ 235–405 ms** | |

**Conclusions from the table:**

1. **B and C beat A by about 20–80 ms** (estimate): no encoding, decoding, display and window capture, and over Wi-Fi no peaks from large I-frames. This is noticeable but not radical: **TTS (150–180 ms) and waiting for stabilization (33–67 ms) together make more than half of the budget** in all three variants.
2. **B and C are almost equal.** C spends a few ms on encoding and sending the picture, but OCR on the PC may turn out a bit faster. The difference is within error until there are measurements.
3. The biggest reserves are **not in OCR**:
   - TTS: split into the first sentence or even the first words, try Piper / sherpa-onnx and compare the time to the first chunk;
   - 60 fps on the camera: saves ~17–33 ms on stabilization and ~8–16 ms on exposure;
   - relax the "settled" criterion to 1 frame with a check by OCR confidence.
4. **Where B is really stronger than A, besides ms:**
   - the frame is analyzed at **full resolution and without compression**: H.264 blurs letter edges, and on thin white text with an outline this hits OCR accuracy (estimate, to be checked);
   - no dependence on scrcpy, window capture and a decoder;
   - hundreds of bytes go over Wi-Fi instead of megabits, so the air hardly affects latency.
5. **Where B loses:** the OCR speed on the phone is unknown until measured (although by estimate it is enough with margin). Debugging the model and post-processing on the phone is less convenient than in Python. A separate Android application is needed (Kotlin, Gradle, NDK/ORT). Phone heating.

---

## 4. Pros and cons, risks

| | A: video → PC | B: OCR on the phone | C: hybrid ROI |
|---|---|---|---|
| Latency | baseline | better by ~20–80 ms (estimate) | almost like B |
| Wi-Fi jitter | high (a video stream) | minimal | low |
| Input quality for OCR | after H.264 | a raw frame | a raw frame, ROI compression is under our control (lossless PNG) |
| Development on the phone | zero (scrcpy) | the most: CameraX + ORT/ncnn + network | medium: CameraX + OpenCV/Kotlin + network |
| Development on the PC | the whole pipeline | only the parser, voice, TTS | OCR + parser + TTS (already planned) |
| Debugging | convenient, the whole frame is visible | harder | convenient: the PC sees the ROI, it can be saved for a dataset |
| Phone heating | camera + encoder | camera + OCR (rare) | camera (the least) |
| Dependence on third-party programs | scrcpy/DroidCam | none | none |

**Risks:**

1. **The eslav model in the PaddleOCR Android SDK** may not start without edits (the `inference.yml` format, normalization, CTC with a space in the dictionary) ⚠️. If so, plan B: the MistAsh ncnn fork with the cyrillic model already built in.
2. **Calibration on the phone:** the 4 TV corners and the ROI must be set on the phone screen or a frame must be sent to the PC, marked up there and the homography returned to the phone. The second way is simpler and lets us keep the calibration UI on the PC (OpenCV).
3. **Auto exposure and focus:** when the scene in the film changes, the frame brightness jumps, and the "white text" mask may flicker. On the phone one can **fix exposure, focus and white balance** (CameraX `Camera2Interop` / `CaptureRequestOptions`: `CONTROL_AE_LOCK`, `CONTROL_AF_MODE_OFF` + `LENS_FOCUS_DISTANCE`). This is a plus of B and C: through scrcpy there is no such control ⚠️ (scrcpy has only basic camera parameters).
4. **Heating over 2 hours**, especially on the Exynos version ⚠️. To be checked in advance (see section 7).
5. **Moiré and rolling shutter** when filming a TV hinder equally in all architectures. A shutter speed that is a multiple of the TV refresh rate and a light blur help.
6. Samsung may "put the application to sleep" if the screen goes out. This is why an Activity with `keepScreenOn` and an exclusion from battery optimization are needed.

---

## 5. Development approach

### 5.1 Application stack

| Option | Assessment |
|---|---|
| **Kotlin + CameraX + ONNX Runtime Android (or ncnn via JNI)** | **Recommended.** Google's official path for the camera. There is a Kotlin PaddleOCR SDK on ORT. OkHttp for WebSocket. Direct access to Camera2 parameters (fixing exposure and focus), `ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST` ✅ ([CameraX analyze](https://developer.android.com/media/camera/camerax/analyze)). |
| Flutter (`camera` + `flutter_paddle_ocr` etc.) | The frame stream goes through a platform channel. There is no fine Camera2 tuning, or it is through plugins. There is no point for one screen without UI. |
| React Native (VisionCamera + frame processors) | Frame processors are fast (JSI), but OCR still has to be written natively. An extra layer. |
| Python on Android (Chaquopy, Kivy, BeeWare) | Chaquopy 17.2 (10.2026) gives `numpy` and `opencv-python`, but **there is no `onnxruntime` in its repository** ✅ (checked against the chaquo.com index). The camera would still have to be taken from Kotlin. Suitable only for porting the Python logic of the change detector, which is a few dozen lines. Not recommended. |

### 5.2 What can be taken as a basis

- [PaddleOCR `deploy/ppocr-android`](https://github.com/PaddlePaddle/PaddleOCR/tree/main/deploy/ppocr-android): the SDK module `ppocr-sdk` (ORT + OpenCV, Kotlin, Apache-2.0) and the benchmark `run_benchmark.sh`. **Take the SDK and connect it to our own CameraX code.**
- [nihui/ncnn-android-ppocrv5](https://github.com/nihui/ncnn-android-ppocrv5) and [MistAsh/ncnn-android-ppocrv5-ru-fuzzy](https://github.com/MistAsh/ncnn-android-ppocrv5-ru-fuzzy): live camera + PP-OCRv5 + cyrillic. To quickly check "does it work at all" on your TV: install nihui's APK, and for Cyrillic build the MistAsh fork.
- [iFleey/PPOCRv5-Android](https://github.com/iFleey/PPOCRv5-Android): a sample of "CameraX `ImageAnalysis` → JNI → OCR" on Compose.
- [android/camera-samples](https://github.com/android/camera-samples): the official CameraX samples.

### 5.3 Amount of work (estimate)

- Hybrid C (CameraX + ROI + change detector + WebSocket, without OCR): 1–2 evenings for a person familiar with Android, or 3–5 evenings on a first acquaintance with Kotlin and CameraX (estimate).
- Adding OCR (B) on top of C: another 1–3 evenings. The main risk is substituting eslav into the SDK.

---

## 6. Recommendation and a PoC plan for the phone part

**Recommendation:** move capture, the ROI and the change detector to the phone and **make the hybrid C first**. It gives almost the whole gain in latency and stability, while OCR stays in the already planned Python pipeline. **Then add OCR (B) on the phone as a mode** and decide by metrics what to keep. The protocol supports both message types (`roi` and `line`) from the start, so the PC can even compare the phone's text with its own.

### PoC steps

0. **Quick reconnaissance (half an hour):** install the APK from [nihui/ncnn-android-ppocrv5](https://github.com/nihui/ncnn-android-ppocrv5/releases/latest), point it at a TV with subtitles and look at the fps and time per frame. Build the MistAsh fork and check Cyrillic on a real subtitle. Find out the SoC: `adb shell getprop ro.soc.model`.
1. **Application skeleton:** Kotlin, minSdk 29, one Activity: `keepScreenOn`, a preview, CameraX `Preview` + `ImageAnalysis` (1920×1080 or 1280×720, `STRATEGY_KEEP_ONLY_LATEST`, YUV_420_888). Try 60 fps via `Camera2Interop` (`CONTROL_AE_TARGET_FPS_RANGE`).
2. **Camera locking:** a "Lock" button. It sets the AE/AF lock (or manual focus by distance) and the AWB lock so that the text brightness does not drift.
3. **Channel:** an OkHttp WebSocket client. Address `ws://127.0.0.1:8765` (after `adb reverse tcp:8765 tcp:8765`) or `ws://<PC IP>:8765`. Auto-reconnect, `ping/pong` and clock offset estimation. On the PC — a `websockets` server that for now just prints messages and latencies.
4. **Calibration:** on a command from the PC the phone sends one full frame (JPEG). The PC already has a calibration window (OpenCV): 4 corners + ROI. The PC returns the homography and the ROI, the phone saves them in `SharedPreferences`.
5. **ROI + mask + change detector on the phone:** take the Y plane, do `warpPerspective` only for the ROI (OpenCV Android or opencv-mobile), a brightness threshold, an XOR fraction and a dHash. The states EMPTY → CHANGING → SETTLED are a direct port of `change_detector` from architecture.md. Log the time of each stage.
6. **Mode C:** on SETTLED send a PNG of the ROI (grayscale, ~5–30 KB) with timestamps. On the PC — RapidOCR eslav → parser → Silero. **Glass-to-glass measurement** with a stopwatch on the TV (as in `tools/glass_to_glass`) and comparison with scrcpy.
7. **Mode B:** connect `ppocr-sdk` (or only its rec part) with the model `eslav_PP-OCRv5_mobile_rec_onnx`. The detector is off, lines are cut by the horizontal projection of the mask. Compare the CPU EP (4 threads) and the XNNPACK EP. Send `type: "line"` with `ocr_ms` and `conf`.
8. **A two-hour run:** a whole film. Log `ThermalStatus`/`getThermalHeadroom`, battery temperature (`BatteryManager.EXTRA_TEMPERATURE`), charge level, p50/p95 of latencies and the number of missed or repeated utterances.
9. **Decision:** if in B the `ocr_ms` p95 ≤ OCR on the PC and the accuracy is no worse, B becomes the main mode, and C stays for debugging and dataset collection. If not, C will be the main one.

---

## 7. What to check by hand

1. **Which SoC your S24 has** (`getprop ro.soc.model`): Exynos 2400 or SM8650. GPU experiments and heating depend on it.
2. **The speed of PP-OCRv5 eslav rec on the S24** (ORT CPU, ORT XNNPACK, ncnn CPU/Vulkan) on real subtitle lines. There are no public measurements for the S24. The only reference is 66 ms for 5 lines on the SD855 from the PaddleOCR documentation.
3. **Does eslav work in the official `ppocr-sdk`** without edits (reading the dictionary from `inference.yml`, the space in the dictionary, normalization).
4. **Accuracy:** OCR of a raw frame on the phone versus a frame after H.264 on the PC, on the same subtitles. This is the main argument for B and C besides ms.
5. **Glass-to-glass for the three architectures**, one methodology (a stopwatch on the TV + a mark in the PC log at the first sound or on receiving the text).
6. **60 fps in CameraX** for the S24 in `ImageAnalysis` at 1080p: is it supported together with `Preview`.
7. **Fixing exposure, focus and white balance** via `Camera2Interop` on Samsung: does it work and is it not reset.
8. **LOW_LATENCY WifiLock on the S24:** ping from the PC to the phone with and without the lock, as in the AOSP methodology (`adb shell cmd wifi force-low-latency-mode enabled`). Does Samsung support it in the driver (it may be turned off by the `SET_LATENCY_MODE` flag).
9. **`adb reverse` for 2 hours in a row:** connection stability, does Samsung not turn off USB debugging and is the power from the port or hub enough.
10. **Heating over 2 hours** at 30 and 60 fps, with and without charging, Exynos or Snapdragon. Does "Pause USB PD" work for our own application if it is added to Game Launcher.
11. **The eslav accuracy discrepancy** (81.6% on the multilingual models page versus 85.8% in the release notes): which figure to consider correct. It does not affect the choice, but the catalog should be clarified.
12. **The "not checked" flag** on Exynos AI LiteCore, Xclipse 940 + LiteRT GPU / ncnn Vulkan and the Galaxy AI API: not needed for the PoC, but if the CPU is not enough, we would have to check them first.

---

## Sources

- ML Kit Text Recognition v2, languages: https://developers.google.com/ml-kit/vision/text-recognition/v2/languages
- ML Kit GenAI (devices, limitations): https://developers.google.com/ml-kit/genai ; Prompt API: https://developers.google.com/ml-kit/genai/prompt/android ; Image Description: https://developers.google.com/ml-kit/genai/image-description/android ; Gemini Nano speed: https://android-developers.googleblog.com/2025/08/the-latest-gemini-nano-with-on-device-ml-kit-genai-apis.html
- PaddleOCR Android (ORT): https://www.paddleocr.ai/v3.7.0/en/version3.x/inference_deployment/cross_platform/android_deployment.html , https://github.com/PaddlePaddle/PaddleOCR/tree/main/deploy/ppocr-android
- PaddleOCR Paddle Lite on-device: https://www.paddleocr.ai/v3.3.1/en/version3.x/deployment/on_device_deployment.html
- PP-OCRv5 multilingual models: https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html ; ONNX eslav: https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx
- ncnn demos: https://github.com/nihui/ncnn-android-ppocrv5 , https://github.com/MistAsh/ncnn-android-ppocrv5-ru-fuzzy ; LiteRT demo: https://github.com/iFleey/PPOCRv5-Android
- RapidOcrAndroidOnnx: https://github.com/RapidAI/RapidOcrAndroidOnnx ; Tesseract4Android: https://github.com/adaptech-cz/Tesseract4Android ; paddleocr4android: https://github.com/equationl/paddleocr4android
- ONNX Runtime: XNNPACK EP https://onnxruntime.ai/docs/execution-providers/Xnnpack-ExecutionProvider.html , QNN EP https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html , NNAPI EP https://onnxruntime.ai/docs/execution-providers/NNAPI-ExecutionProvider.html ; NNAPI deprecated: https://developer.android.com/ndk/guides/neuralnetworks/migration-guide
- LiteRT NPU: https://developers.google.com/edge/litert/next/npu ; https://developers.googleblog.com/litert-the-universal-framework-for-on-device-ai/
- S24 SoC by region: https://www.androidauthority.com/samsung-galaxy-s24-snapdragon-vs-exynos-countries-3402659/ , https://www.gsmarena.com/samsung_galaxy_s24_and_s24_exynos_snapdragon_split_confirmed-news-61246.php ; Xclipse 940: https://wccftech.com/exynos-xclipse-940-slower-than-the-snapdragon-8-gen-3-adreno-750-in-opencl-vulkan-tests/
- CameraX ImageAnalysis: https://developer.android.com/media/camera/camerax/analyze
- Foreground service types: https://developer.android.com/develop/background-work/services/fgs/service-types
- WifiLock low latency: https://developer.android.com/reference/android/net/wifi/WifiManager#WIFI_MODE_FULL_LOW_LATENCY , https://source.android.com/docs/core/connect/wifi-low-latency
- Android camera latency (glass-to-glass): https://www.inovex.de/de/?p=49907
- Samsung Pause USB PD: https://www.samsung.com/uk/support/apps-services/pause-usb-pd-power-delivery-charging-when-gaming-feature-on-your-galaxy-device ; heating complaints: https://eu.community.samsung.com/t5/galaxy-s24-series/samsung-s24-ultra-overheating-and-draining-battery-while-using/td-p/9278852
- Chaquopy: https://chaquo.com/chaquopy/ (package index https://chaquo.com/pypi-13.1/)
