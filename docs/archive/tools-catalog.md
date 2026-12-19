> **Archive:** this document is kept for history and does not reflect the current state of the project (research as of December 2026, the current stack is in CLAUDE.md and docs/architecture.md).

# Tools for "sub-reader": phone camera → OCR of Russian subtitles → speech on the PC

*Research as of December 2026. Links checked on 13.12.2026: HTTP 200 via curl, exceptions are marked. Package versions are taken from the PyPI JSON API on the same date.*

**Legend**
- ✅ **checked**: confirmed by official documentation, a repository or PyPI.
- ⚠️ **not checked / second-hand**: a blog, an aggregator or my estimate.
- **Estimate**: a number I did not measure and did not find in a primary source. It is an order of magnitude and must be measured.

---

## 1. Sending video from an Android phone to the PC

**General conclusion.** Latency here is determined almost entirely by three things: buffering at the receiver, the codec and bitrate, and Wi-Fi or USB. The best open-source tool for latency is scrcpy, which has "no video buffering by default". Its drawback: it shows the video in its own window instead of handing the stream to Python directly. There is no `--v4l2-sink` on Windows, it is a Linux-only feature. The simplest "out of the box into OpenCV" path is a virtual webcam (DroidCam, Iriun) or an RTSP app. In any case, the "glass-to-glass" latency must be measured by yourself: film a stopwatch on the TV screen and compare it with what the PC shows.

### scrcpy (camera mode)
- **Name:** scrcpy 5.1 (Genymobile), the `--video-source=camera` mode.
- **What problem it solves:** sends video from the Android camera to the PC over ADB (USB or ADB over Wi-Fi), codecs H.264/H.265/AV1, since 4.1 also VP8/VP9.
- **Why it is useful for us:**
  - It is the "lowest-latency" option by design. There is no buffering by default ✅.
  - In 4.0 the minimal KEY_PRIORITY and KEY_LATENCY are set for MediaCodec ✅.
  - 5.0 brought hardware decoding (D3D11VA on Windows) ✅. The documentation advises H.264 for lower latency, H.265 gives better quality ✅.
  - The camera resolution and fps can be set (`--camera-size`, `--camera-fps`), audio turned off (`--no-audio`), the camera chosen (`--camera-facing=back`).
  - Works both over USB and over Wi-Fi (`adb tcpip` or wireless debugging in Android 11+).
  - **Limitations:**
    - The frames have to be taken into Python somehow. Options: (a) capturing the scrcpy window through Windows Graphics Capture (`windows-capture`, `dxcam`, `mss`) — adds about 1 frame (estimate); (b) our own client of the scrcpy protocol (raw H.264 from a socket) decoded in PyAV. There are old projects like `py-scrcpy-client`; their compatibility with the current 5.x protocol is not checked ⚠️.
    - Camera mode requires Android 12+ ✅ (per doc/camera.md).
    - I found no numeric latency measurements for the camera mode specifically.
- **Requirements:** Windows, Linux, macOS; Android 12+ for the camera; USB debugging enabled. License Apache-2.0. Actively maintained: 5.0 came out on 05.10, 5.1 on 11.12.2026.
- **Documentation link:** https://github.com/Genymobile/scrcpy , on the camera: https://github.com/Genymobile/scrcpy/blob/master/doc/camera.md , on v4l2 (Linux only): https://github.com/Genymobile/scrcpy/blob/master/doc/v4l2.md

### DroidCam (Dev47Apps)
- **Name:** DroidCam / DroidCam OBS.
- **What problem it solves:** turns the phone into a PC webcam over Wi-Fi or USB. There is a Windows client that creates a virtual webcam, and an OBS plugin.
- **Why it is useful for us:**
  - On the PC it is an ordinary camera: `cv2.VideoCapture(idx, cv2.CAP_DSHOW)`, minimal code.
  - DroidCam OBS has the "unbuffered" mode on by default for near-zero latency ✅ (the plugin's release notes). HEVC is supported.
  - A third-party guide gives these numbers: Wi-Fi ≈100–200 ms, USB ≈30–60 ms, a virtual camera over Wi-Fi ≈150–300 ms ⚠️ (obs-versions.com, unofficial).
  - **Limitations:** HD and some settings are available only in the paid version (from memory, ⚠️ to be checked). The "virtual camera → DirectShow" chain may add a frame of buffer.
- **Requirements:** Android, a Windows client. Proprietary, maintained.
- **Documentation link:** https://droidcam.app/ , OBS setup: https://droidcam.app/obs/usage

### Iriun Webcam
- **Name:** Iriun Webcam.
- **What problem it solves:** the phone as a webcam over Wi-Fi or USB, a virtual camera on the PC.
- **Why it is useful for us:** works like DroidCam: read in OpenCV as an ordinary camera, free up to 1080p (⚠️ from memory). I found no independent latency measurements.
- **Requirements:** Android/iOS, Windows/macOS/Linux. Proprietary.
- **Documentation link:** https://iriun.com/

### IP Webcam (Pavel Khlebovich)
- **Name:** IP Webcam (Android).
- **What problem it solves:** an HTTP and RTSP camera server on the phone: MJPEG, H.264 over RTSP (⚠️ check H.264/RTSP support in the current version).
- **Why it is useful for us:**
  - The stream URL opens in `cv2.VideoCapture("rtsp://...")` or in PyAV. Exposure and focus can be fixed, which is important when filming a TV.
  - MJPEG is decoded without inter-frame delay, but gives a large bitrate.
  - **Limitation:** I found no latency measurements ⚠️.
- **Requirements:** Android, free with ads. Proprietary.
- **Documentation link:** https://play.google.com/store/apps/details?id=com.pas.webcam

### An RTSP/WebRTC server on the PC: MediaMTX / go2rtc (+ RootEncoder on the phone)
- **Name:** MediaMTX (bluenviron), go2rtc (AlexxIT), RootEncoder (a library and demo app for Android, pedroSG94).
- **What problem it solves:** the phone publishes a stream (RTSP, SRT, RTMP, WebRTC) to a server on the PC. Python takes it locally with minimal buffering.
- **Why it is useful for us:** a fallback path with open components. WebRTC gives under 500 ms in general, RTSP after tuning — 1–2 s (⚠️ an estimate from the commercial forasoft blog; in a LAN with buffering turned off it is usually noticeably less, this has to be measured). MediaMTX can repackage WebRTC into RTSP, from where PyAV reads it.
- **Requirements:** Windows/Linux, a single binary. MediaMTX — MIT, go2rtc — MIT, RootEncoder — Apache-2.0. All active.
- **Documentation link:** https://github.com/bluenviron/mediamtx , https://github.com/AlexxIT/go2rtc , https://github.com/pedroSG94/RootEncoder

---

## 2. Low-latency video capture and decoding in Python

**The main rule.** Frames must be read in a separate thread that continuously does `grab()`/`read()` and keeps only the last frame (a variable or `queue.Queue(maxsize=1)` dropping the old one). The processor takes the "freshest" frame. This way the decoder queue does not accumulate lag.

### OpenCV (`opencv-python`)
- **Name:** OpenCV 5.x (`opencv-python` 5.1.0.95 on PyPI, November 2026) ✅.
- **What problem it solves:** capturing from a camera or a stream (`VideoCapture`), image processing.
- **Why it is useful for us:**
  - Reads virtual webcams (DirectShow/MSMF) and RTSP (through the built-in FFmpeg).
  - For RTSP the latency is reduced by the environment variable `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"`. `CAP_PROP_BUFFERSIZE=1` does not work with every backend ⚠️.
  - **Limitations:** little control over the decoder. The PyPI wheel is built without GStreamer.
- **Requirements:** Windows/Linux, Python ≥3.6 (per PyPI), CPU. Apache-2.0, active.
- **Documentation link:** https://github.com/opencv/opencv-python , https://docs.opencv.org/4.x/ (curl gets 403 from the site's protection, it opens in a browser)

### PyAV
- **Name:** PyAV 19.1.0 (`av`, December 2026, Python ≥3.12) ✅.
- **What problem it solves:** a wrapper over the FFmpeg libraries, gives full control over the demuxer and decoder.
- **Why it is useful for us:**
  - `av.open(url, options={"fflags":"nobuffer","flags":"low_delay","rtsp_transport":"tcp","probesize":"32","analyzeduration":"0"})`.
  - `thread_type` and hardware decoding can be enabled, stale frames dropped and numpy obtained through `frame.to_ndarray(format="bgr24")`.
  - The best option if the stream arrives as RTSP or raw H.264 (for example, our own scrcpy client).
  - **Limitation:** new versions require Python 3.12+.
- **Requirements:** Windows/Linux, the wheel already contains FFmpeg. BSD-3-Clause, active.
- **Documentation link:** https://pyav.basswood-io.com/docs/stable/ , https://github.com/PyAV-Org/PyAV

### FFmpeg (low-latency flags)
- **Name:** FFmpeg (CLI and libraries).
- **What problem it solves:** receiving and decoding a stream. You can run `ffmpeg ... -f rawvideo -pix_fmt bgr24 -` and read stdout in Python.
- **Why it is useful for us:** the key flags are `-fflags nobuffer -flags low_delay -probesize 32 -analyzeduration 0 -rtsp_transport tcp` (or udp), and also `-vsync 0`/`-fps_mode passthrough`. Through PyAV the same options are passed as a dict.
- **Requirements:** any OS. LGPL/GPL, active.
- **Documentation link:** https://ffmpeg.org/ffmpeg-formats.html

### GStreamer
- **Name:** GStreamer 1.x.
- **What problem it solves:** capture and decoding pipelines, including hardware ones (`nvh264dec`, `d3d11h264dec`), `rtspsrc latency=0`, `appsink drop=true max-buffers=1`.
- **Why it is useful for us:** gives the finest control over latency (`appsink drop=true` keeps the last frame out of the box). **Limitations:** on Windows it is hard to install and tie to Python (PyGObject) or OpenCV. For our task PyAV is simpler.
- **Requirements:** Windows/Linux. LGPL, active.
- **Documentation link:** https://gstreamer.freedesktop.org/documentation/

### Window capture (if the scrcpy window is used)
- **Name:** `windows-capture` (Windows Graphics Capture, Rust + Python), DXcam (Desktop Duplication), `mss`.
- **What problem it solves:** quickly grabs the pixels of a window or screen into numpy.
- **Why it is useful for us:** gives scrcpy frames without our own protocol client. **Limitation:** the window must be visible and not overlapped (for DXcam); about a frame of latency is added (estimate). DXcam has not been updated for a long time ⚠️.
- **Requirements:** Windows 10/11. windows-capture — MIT, DXcam — MIT, mss — MIT.
- **Documentation link:** https://github.com/NiiightmareXD/windows-capture , https://github.com/ra1nty/DXcam , https://github.com/BoboTiG/python-mss

---

## 3. Preprocessing, perspective correction, text change detection

**The recommended scheme.**
1. At startup the user clicks the 4 corners of the TV screen once, and a homography is built (the tripod is stationary). Auto-detection can be added later.
2. `warpPerspective` straightens only the subtitle strip (ROI).
3. We get a text mask: conversion to gray and a brightness threshold (subtitles are usually white with an outline) or an adaptive threshold plus morphology.
4. We compare the mask with the previous one: the fraction of changed pixels or dHash/pHash.
5. We wait until the text "settles" (1–2 frames without changes) and only then run OCR. An empty mask means the subtitle has disappeared.

### OpenCV: homography and preprocessing
- **Name:** OpenCV (`findHomography`, `getPerspectiveTransform`, `warpPerspective`, `threshold`, `adaptiveThreshold`, `morphologyEx`, `absdiff`, `findContours`).
- **What problem it solves:** straightens a screen filmed at an angle, selects the subtitle strip, binarizes, finds changes.
- **Why it is useful for us:**
  - All operations on a 1280×200 frame take units of milliseconds on the CPU (estimate, typical for OpenCV).
  - Auto-finding the subtitle region: accumulate a mask of "bright horizontal text blocks" over N seconds and take the bounding rectangle. Another option is the PP-OCR text detector (DB) in calibration mode.
  - **Limitations:** glare and moiré from filming a screen. A slight defocus or blur, fixed camera exposure and a resolution higher than needed help.
- **Requirements:** see section 2.
- **Documentation link:** https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html (403 for curl, it opens in a browser), https://github.com/opencv/opencv

### ImageHash
- **Name:** ImageHash 5.0.2 (PyPI, 13.12.2026) ✅.
- **What problem it solves:** perceptual hashes (aHash, pHash, dHash, wHash) and the Hamming distance between them.
- **Why it is useful for us:** a cheap "did the text change" check on the binarized ROI mask. A dHash of 16×16 and above catches a line change well. **Limitation:** with a small font and similar lines of the same length the hash may not notice the difference. It is more reliable to compare the masks themselves via the fraction of XOR pixels and use the hash as a quick filter.
- **Requirements:** Python ≥3.8, Pillow, CPU. BSD-2, active.
- **Documentation link:** https://github.com/JohannesBuchner/imagehash

### scikit-image (SSIM)
- **Name:** scikit-image 0.26.0, `skimage.metrics.structural_similarity` ✅.
- **What problem it solves:** structural similarity of two images.
- **Why it is useful for us:** more robust to camera noise than a per-pixel difference. Suitable as a second-level check before OCR. **Limitation:** slower than absdiff/hash, but on a small ROI it is milliseconds (estimate).
- **Requirements:** Python ≥3.11. BSD-3, active.
- **Documentation link:** https://scikit-image.org/docs/stable/api/skimage.metrics.html

---

## 4. OCR with Russian language support

**Important.** Subtitles are 1–2 lines of large contrasty text. If the ROI is already cut out and straightened, a text detector is not needed or only a very light one is: recognition (rec) by lines is enough. The lines can be split by the horizontal projection of the mask. This saves a lot of time.

### Windows.Media.Ocr (the built-in Windows OCR) through PyWinRT
- **Name:** Windows.Media.Ocr. The Python package `winrt-Windows.Media.Ocr` (the PyWinRT project, version 10.0.28000.x of 12.12.2026, Python ≥3.11) ✅. The old `winsdk` is no longer developed, it was replaced by the `winrt-*` packages ⚠️ (from memory).
- **What problem it solves:** local OCR built into Windows 10/11, on the CPU.
- **Why it is useful for us:**
  - Nothing needs to be downloaded except the OCR language pack ru-RU. It is installed through "Languages" in Windows or `Add-WindowsCapability -Online -Name "Language.OCR~~~ru-RU~0.0.1.0"`; check the exact name with `Get-WindowsCapability -Online | ? Name -like '*OCR*'` ⚠️.
  - Usually very fast on short lines (tens of ms, this is an estimate and needs a measurement) and copes well with clean printed text.
  - **Limitations:** a closed engine, no fine tuning. The quality on a camera shot of a screen (moiré, blur) has to be checked. The image has to be passed as a `SoftwareBitmap`, this is a bit of boilerplate.
- **Requirements:** Windows 10/11 only (does not work under WSL). Python 3.11+. Free. PyWinRT — MIT, active.
- **Documentation link:** https://learn.microsoft.com/en-us/uwp/api/windows.media.ocr , https://pypi.org/project/winrt-Windows.Media.Ocr/ , https://github.com/pywinrt/pywinrt

### PaddleOCR 3.x (PP-OCRv5, the `eslav` / `cyrillic` models)
- **Name:** PaddleOCR 3.8.0 (03.12.2026) ✅.
- **What problem it solves:** text detection and recognition; multilingual PP-OCRv5 models.
- **Why it is useful for us:**
  - For Russian there is `eslav_PP-OCRv5_mobile_rec` (Russian, Belarusian, Ukrainian; 85.8% accuracy on the internal set per the PaddleOCR documentation ✅) and `cyrillic_PP-OCRv5_mobile_rec` (broad Cyrillic, 80.27% per the HF card ✅). They were added in 3.3.0, about 2M parameters ✅.
  - The mobile models are light and should run fast on the CPU and fit easily in 4 GB (estimate).
  - **An important limitation:** the new PP-OCRv6 (3.7.0) covers only Chinese, English, Japanese and 46 Latin languages, **there is no Cyrillic there** ✅ (release notes). For Russian we take PP-OCRv5 eslav.
  - A GPU build of PaddlePaddle exists on Windows, but the installation is finicky ⚠️. For us ONNX via RapidOCR is simpler.
- **Requirements:** Python ≥3.9, PaddlePaddle 3.x (CPU or CUDA). Apache-2.0, very active.
- **Documentation link:** https://github.com/PaddlePaddle/PaddleOCR , https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html

### RapidOCR (ONNX Runtime / OpenVINO)
- **Name:** RapidOCR 3.10.1 (the `rapidocr` package, Python 3.8–3.x) ✅.
- **What problem it solves:** runs PaddleOCR models without PaddlePaddle: through ONNX Runtime, OpenVINO, MNN, TensorRT, Paddle or PyTorch ✅.
- **Why it is useful for us:**
  - Since 3.3.0 it supports PP-OCRv5 eslav: `params={"Rec.lang_type": LangRec.ESLAV, "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.engine_type": EngineType.ONNXRUNTIME}`. The detection and the classifier can be turned off (`use_det=False, use_cls=False`) and ready lines fed in ✅ (release notes 3.3.0).
  - Installed with a single `pip` on Windows. GPU via `onnxruntime-gpu` (CUDA) or DirectML.
  - **Limitation:** the PyTorch backend supports PP-OCRv5 only for Chinese ⚠️ (per the Docling documentation). Use onnxruntime or openvino.
- **Requirements:** Windows/Linux, CPU or GPU. Apache-2.0 (code and weights), active.
- **Documentation link:** https://github.com/RapidAI/RapidOCR , https://rapidai.github.io/RapidOCRDocs/main/install_usage/rapidocr/how_to_use_ppocrv5/

### ONNX Runtime: CUDA EP / DirectML EP / TensorRT EP
- **Name:** `onnxruntime-gpu` 1.32.0 (11.2026), `onnxruntime-directml` 1.24.4 (the last release 03.2026) ✅.
- **What problem it solves:** hardware acceleration of ONNX models (OCR, part of TTS).
- **Why it is useful for us:**
  - CUDA EP is supported on the GTX 1650 Ti (Turing, CC 7.5). FP16 works on Turing, but without a tensor core gain (the 1650 Ti has none).
  - DirectML does not require installing CUDA/cuDNN. Judging by `onnxruntime-directml` releases lagging behind the main branch, DirectML seems to be in maintenance mode ⚠️ (Microsoft promotes Windows ML).
  - TensorRT EP is possible in 4 GB, but building the engines is long, and for tiny rec models the gain is small (estimate).
  - **In practice:** for single-line rec on a mobile model the CPU may turn out no worse than the GPU because of copy overhead. It needs measuring.
- **Requirements:** Python ≥3.11. CUDA 12.x and cuDNN for `-gpu`. MIT.
- **Documentation link:** https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html , https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html

### Tesseract 5 (rus)
- **Name:** Tesseract OCR 5.x + `rus.traineddata` (tessdata_best or fast).
- **What problem it solves:** classic OCR (LSTM) on the CPU.
- **Why it is useful for us:** a proven offline fallback, good Russian support, the `--psm 7` mode (one line). **Limitations:** sensitive to binarization quality, to moiré and to the subtitle outline. As a rule, the neural PP-OCR is more accurate (estimate). For Python — `pytesseract` or `tesserocr`. I did not check the number of the latest 5.5.x version ⚠️.
- **Requirements:** Windows (UB Mannheim builds), Linux. CPU. Apache-2.0, maintained.
- **Documentation link:** https://github.com/tesseract-ocr/tesseract , https://github.com/tesseract-ocr/tessdata_best

### EasyOCR
- **Name:** EasyOCR 1.7.2 (the last release 24.09.2024) ✅.
- **What problem it solves:** OCR on PyTorch (CRAFT + CRNN), there is `ru`.
- **Why it is useful for us:** a simple API, but the project is effectively abandoned: no new releases for over two years. It is slower and heavier than PP-OCR (about 1 GB of RAM per a third-party review ⚠️). **I do not recommend it for a new project.**
- **Requirements:** PyTorch, CPU or CUDA. Apache-2.0, **not developed**.
- **Documentation link:** https://github.com/JaidedAI/EasyOCR

### Surya OCR
- **Name:** Surya (`surya-ocr` 0.24.1, 04.12.2026) ✅. Datalab also announced a Surya OCR 2.5 model with 689M parameters ⚠️ (a news aggregator).
- **What problem it solves:** OCR of documents, layout, tables and reading order based on a VLM. In Surya 2 it works through vLLM on the GPU or llama.cpp on the CPU ⚠️.
- **Why it is useful for us:** high quality on documents, but for a subtitle stream it is **too heavy and slow**: hundreds of millions of parameters, token generation. It will be tight in 4 GB of VRAM. Suitable only for offline quality comparison.
- **Requirements:** Python ≥3.10, a GPU is desirable. The code license is GPL-3.0, the weights — a modified OpenRAIL with commercial restrictions (⚠️ check on the page).
- **Documentation link:** https://github.com/datalab-to/surya

### docTR
- **Name:** docTR 1.2.0 (`python-doctr`, 24.11.2026) ✅.
- **What problem it solves:** document OCR (detection and recognition), PyTorch.
- **Why it is useful for us:** there are multilingual dictionaries, but I did not confirm ready Russian weights out of the box ⚠️. For subtitles it loses to PP-OCRv5 eslav in simplicity. Suitable as a reserve for experiments.
- **Requirements:** Python ≥3.11, PyTorch. Apache-2.0, active.
- **Documentation link:** https://github.com/mindee/doctr

**OCR speed summary.** I found no reliable public measurements of "one line of Russian text on a GTX 1650 Ti". For PP-OCR mobile rec models on the CPU tens of milliseconds per line are typical (estimate). This must be measured on your own frames.

---

## 5. OCR post-correction, deduplication, template parsing

### RapidFuzz
- **Name:** RapidFuzz 3.14.7 (01.12.2026, Python ≥3.11) ✅.
- **What problem it solves:** fast fuzzy string comparison (Levenshtein, `ratio`, `partial_ratio`, `token_set_ratio`, `process.extractOne`).
- **Why it is useful for us:**
  - (1) **Deduplication:** if a new line matches the previous one by ≥90%, it is the same subtitle (OCR jitter), and we do not speak it again.
  - (2) **Speaker name normalization:** we match the recognized "Анн4" against a list of known characters → "Анна".
  - (3) We detect that the text was "added to" (a subtitle that appears word by word).
- **Requirements:** CPU, a C++ core. MIT, active.
- **Documentation link:** https://github.com/rapidfuzz/RapidFuzz

### pymorphy3
- **Name:** pymorphy3 2.0.6 (10.2025) ✅, a maintained fork of pymorphy2.
- **What problem it solves:** morphological analysis of Russian: checking that a word is in the dictionary (OpenCorpora), grammemes.
- **Why it is useful for us:**
  - Checks the "dictionary-ness" of words after OCR, and this is a candidate for correction.
  - **Determines gender by name:** names have the `Name` tag and the gender `masc`/`femn`.
  - Puts a word into its normal form.
  - **Limitation:** it corrects nothing by itself. Correction has to be done together with RapidFuzz against a dictionary or with SymSpell.
- **Requirements:** pure Python. MIT, maintained (updates are rare).
- **Documentation link:** https://github.com/no-plagiarism/pymorphy3 , https://pypi.org/project/pymorphy3/ (the pymorphy2 original: https://github.com/pymorphy2/pymorphy2 — abandoned)

### pyspellchecker / Hunspell (ru_RU)
- **Name:** pyspellchecker (there is a `ru` dictionary), pyhunspell plus ru_RU dictionaries (for example, from `wooorm/dictionaries`).
- **What problem it solves:** finds and corrects spelling errors.
- **Why it is useful for us:** corrects typical OCR confusions (3↔З, 0↔О, б↔6, Latin↔Cyrillic). **Limitations:**
  - The approach is dangerous for proper names and slang. It should be applied only to words that were not found in the dictionary and are at distance 1.
  - pyhunspell is hard to build on Windows ⚠️.
  - The most useful and cheapest correction is our own table of replacements of similar Latin and Cyrillic characters (A→А, P→Р, C→С, etc.) plus digits→letters inside words.
- **Requirements:** Python, CPU. pyspellchecker — MIT. The dictionary licenses vary.
- **Documentation link:** https://github.com/barrust/pyspellchecker , https://github.com/pyhunspell/pyhunspell , https://github.com/wooorm/dictionaries

### `re` / `regex` (speaker template parsing)
- **Name:** the built-in `re` module and the `regex` package.
- **What problem it solves:** parses a line by a configurable template.
- **Why it is useful for us:**
  - The default template: `^\s*(?P<speaker>[А-ЯЁ][А-Яа-яЁё\- ]{0,30}?)\s*[:：]\s*(?P<text>.+)$`. The user sets their own regex with named groups `speaker`/`text` in the config (TOML/YAML).
  - For users who do not know regex, a simple template like `{speaker}: {text}` can be supported and compiled into a regex.
  - `regex` has `\p{Cyrillic}` and fuzzy matching `(?:...){e<=1}`. It is useful when OCR confuses a colon with a period or ";".
  - **Limitation:** a line without a name should be spoken with the "last speaker's" voice or the default voice. This rule has to be thought through.
- **Requirements:** `regex` — Apache-2.0, active.
- **Documentation link:** https://pypi.org/project/regex/ , https://docs.python.org/3/library/re.html

### Stress placement (for TTS quality)
- **Name:** RUAccent (Den4ikAI), silero-stress.
- **What problem it solves:** automatically places stresses and handles homographs in Russian text before TTS.
- **Why it is useful for us:** Piper and F5-TTS often make stress mistakes, and preliminary markup noticeably improves speech (⚠️ subjective). Silero v5 can place stresses itself ✅. **Limitation:** adds latency. I did not measure the time for a short phrase, by estimate units to tens of ms.
- **Requirements:** Python, CPU, ONNX/PyTorch. Check the licenses ⚠️.
- **Documentation link:** https://github.com/Den4ikAI/ruaccent , https://github.com/snakers4/silero-stress

---

## 6. Local TTS for Russian

**Criteria:** time to first sound (TTFA), the presence of male and female voices, running on the CPU or in 4 GB VRAM, Windows. Subtitles are short phrases, so "streaming" matters less than a low fixed latency of a short phrase. The best solution for us is fast small models (Silero, Piper, Vosk-TTS). Large LLM-TTS (Qwen3-TTS, XTTS, F5, Fish, CosyVoice) sound more natural but are slower, and on 4 GB and a GPU without FlashAttention 2 support they work at the limit.

### Silero TTS (v5)
- **Name:** Silero Models TTS, the latest Russian model is `v5_6_ru` ✅. The `silero` package 0.5.5 (02.2026).
- **What problem it solves:** fast Russian TTS on PyTorch.
- **Why it is useful for us:**
  - Voices `aidar`, `eugene` (male), `baya`, `kseniya`, `xenia` (female) ✅. I named the gender from the names and known demos, it is not stated in the v5 table ⚠️.
  - Automatically places stresses and handles homographs, supports SSML, sample rates 8/24/48 kHz ✅.
  - There are CIS models (`v5_cis_base` with `ru_*` voices). According to the README these base models have the MIT license ✅, and the main ones — CC BY-NC.
  - The authors write "impressively fast on CPU and GPU", but there are no RTF figures in the README. They were moved to the wiki ⚠️.
  - There is no streaming: a phrase is synthesized whole. For subtitles this is fine.
  - On a CPU with 4 threads a short phrase takes hundreds of ms (estimate).
- **Requirements:** PyTorch ≥1.12 (examples with 2.0+), x86-64 with AVX2, CPU or GPU (VRAM — hundreds of MB, estimate). Works on Windows. The license is **CC BY-NC 4.0** (non-commercial use, fine for home), CIS base — MIT. Active.
- **Documentation link:** https://github.com/snakers4/silero-models

### Piper (OHF-Voice/piper1-gpl)
- **Name:** Piper, the `piper-tts` package 1.9.1 (11.12.2026) ✅. The original `rhasspy/piper` was moved to the archive. Development goes on in **OHF-Voice/piper1-gpl** (Open Home Foundation), the project is looking for maintainers ✅.
- **What problem it solves:** a very fast offline TTS (VITS, ONNX).
- **Why it is useful for us:**
  - Russian voices: `ru_RU-denis`, `-dmitri`, `-ruslan` (male), `-irina` (female), all medium ✅ (HF rhasspy/piper-voices). That is, only one female voice.
  - Runs faster than real time on the CPU even on weak machines (widely known, I did not measure exact figures for the 1650 Ti).
  - It can be sped up through `length_scale`.
  - Returns audio by sentences; a streaming server exists in third-party projects.
  - **Limitations:** the quality is average. By alphacephei's estimate (07.2024) Irina is the best of the Russian Piper voices (UTMOS 3.67), Denis and Dmitri are worse ⚠️. Stresses are sometimes wrong, RUAccent helps. Since version 1.3+ the license is GPL-3.0, it used to be MIT.
- **Requirements:** Python ≥3.9, Windows/Linux/macOS, CPU (a GPU via onnxruntime-gpu is not required). GPL-3.0. The voice licenses vary (Irina was trained on RHVoice data).
- **Documentation link:** https://github.com/OHF-Voice/piper1-gpl , voices: https://huggingface.co/rhasspy/piper-voices/tree/main/ru/ru_RU

### sherpa-onnx (a runtime for Piper/VITS/Kokoro)
- **Name:** sherpa-onnx 2.0.4 (09.12.2026) ✅.
- **What problem it solves:** a single ONNX runtime for TTS and ASR: a Python API, Windows, ready binaries, int8/fp16 models.
- **Why it is useful for us:** the `tts-models` release has ready `vits-piper-ru_RU-{denis,dmitri,irina,ruslan}-medium` (including int8/fp16) and `vits-mms-rus` ✅. This is a convenient alternative to `piper-tts`: without the GPL wrapper, with callback generation and predictable performance (⚠️ check callback support for VITS).
- **Requirements:** Python ≥3.7, Windows/Linux/macOS/Android, CPU/GPU. Apache-2.0, very active.
- **Documentation link:** https://github.com/k2-fsa/sherpa-onnx , https://k2-fsa.github.io/sherpa/onnx/tts/index.html , models: https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models

### Vosk-TTS (alphacep)
- **Name:** Vosk-TTS, the model `vosk-tts-ru-multi` (0.7 on the official HF; on mirrors 0.9 is found ⚠️). The `vosk-tts` package 0.3.61 (08.2025).
- **What problem it solves:** a multi-voice Russian TTS on ONNX.
- **Why it is useful for us:** **5 voices: 3 female and 2 male** ✅ (the HF card), speaker ids 0–4. A good choice for "a male and a female voice". Works on the CPU. By the authors' estimate the quality is higher than Piper (their own 2024 article, ⚠️ not independent).
- **Requirements:** Python ≥3.7, CPU (ONNX). Check the model license on HF ⚠️. Maintained, but releases are infrequent.
- **Documentation link:** https://github.com/alphacep/vosk-tts , https://huggingface.co/alphacep/vosk-tts-ru-multi

### RHVoice
- **Name:** RHVoice (1.16.5 stable, 1.18.4 in Arch's testing repositories, 04.2026 ⚠️).
- **What problem it solves:** a classic parametric TTS (HTS), very fast, there are SAPI5 voices for Windows.
- **Why it is useful for us:**
  - Many Russian voices of both genders: Aleksandr, Anna, Elena, Irina, Pavel, Tatiana, Timofey, Arina and others ✅ (Arch packages).
  - Latency is minimal, the CPU load is almost zero.
  - On Windows it installs as a SAPI voice and is called through `pyttsx3`/SAPI or the CLI.
  - **Limitations:** sounds noticeably "synthetic". I did not confirm an official Python wrapper ⚠️. The voices are under the CC BY-NC-ND 4.0 license.
- **Requirements:** Windows (SAPI5 / NVDA), Linux. CPU. The engine is LGPL/GPL, the voices — CC BY-NC-ND.
- **Documentation link:** https://github.com/RHVoice/RHVoice

### Windows SAPI5 / OneCore (Irina, Pavel)
- **Name:** the Microsoft voices Irina (female) and Pavel (male). Access through `pyttsx3` (SAPI5) or WinRT `Windows.Media.SpeechSynthesis` (`winrt-Windows.Media.SpeechSynthesis`) ✅.
- **What problem it solves:** the built-in Windows TTS.
- **Why it is useful for us:**
  - Zero installation: we install the ru-RU language pack with speech, and everything works. The start is almost instant (estimate).
  - OneCore voices are visible through WinRT, and SAPI5 sees them only after a registry edit (⚠️ a third-party guide).
  - The "natural" Narrator voices (Pavel/Irina natural) exist for ru-RU ✅, but are **officially unavailable to third-party applications**. The workaround NaturalVoiceSAPIAdapter may stop working at any moment ✅ (per its README).
  - **Limitation:** the quality of the old voices is at the 2015 level.
- **Requirements:** Windows only. Free.
- **Documentation link:** https://pypi.org/project/winrt-Windows.Media.SpeechSynthesis/ , https://github.com/nateshmbhat/pyttsx3 , https://support.microsoft.com/en-us/Accessibility/windows/narrator/appendix-a-supported-languages-and-voices

### Qwen3-TTS (Alibaba)
- **Name:** Qwen3-TTS 0.6B / 1.7B (CustomVoice, Base, VoiceDesign) ✅.
- **What problem it solves:** a multilingual LLM-TTS with streaming generation and voice cloning from 3 seconds. Russian is among the 10 languages ✅.
- **Why it is useful for us:**
  - High quality of Russian. In the community 1.7B is rated as one of the best open models: UTMOS 3.76 and CER 0.9% per the LimiNode comparison ⚠️.
  - The authors claim a first latency "from 97 ms" ✅ (this is the authors' claim). An independent measurement for 1.7B: about 180 ms on a native C++ runtime (Turing 20 GB) and 0.29–0.42 s in Python, RTX 4090 ⚠️ (LimiNode).
  - On a GTX 1080 the 0.6B model gave xRT 0.91, i.e. barely faster than real time ⚠️.
  - **Limitations for us:**
    - There are no preset Russian speakers, voices would have to be cloned from a reference.
    - The examples are designed for bf16 and FlashAttention 2, and **FA2 does not support Turing**. Only sdpa/fp16 remain, and the speed will drop ⚠️.
    - VRAM is not stated anywhere. 0.6B in fp16 is about 1.5 GB of weights, 1.7B about 3.5 GB plus cache, i.e. at the limit on 4 GB (estimate).
    - 1.7B has stress errors.
- **Requirements:** Python 3.12 (recommended), a CUDA GPU. Apache-2.0. Windows is not officially described ⚠️.
- **Documentation link:** https://github.com/QwenLM/Qwen3-TTS

### Coqui XTTS-v2 (the Idiap fork `coqui-tts`)
- **Name:** `coqui-tts` 0.28.0 (19.10.2026, Python 3.10–3.14) ✅. The original coqui-ai/TTS is not maintained, the Idiap fork is ✅.
- **What problem it solves:** a multilingual TTS, including Russian, with voice cloning from a sample and streaming.
- **Why it is useful for us:** different voices are made by cloning from short samples. The README claims streaming with a latency under 200 ms (on a powerful GPU) ✅. **Limitations:** the model is about 1.8 GB. On the 1650 Ti the first portion of sound will arrive noticeably later, this is an estimate and needs a measurement. Hallucinations and repeats occur on short phrases ⚠️. The model license is the Coqui Public Model License, non-commercial.
- **Requirements:** PyTorch (installed separately since 0.27.4 ⚠️), a CUDA GPU with 4 GB (at the limit) or a very slow CPU. The code is MPL-2.0. The fork is active.
- **Documentation link:** https://github.com/idiap/coqui-ai-TTS

### F5-TTS and Russian fine-tunes (ESpeech and others)
- **Name:** F5-TTS (SWivid), Russian fine-tunes: **ESpeech/ESpeech-TTS-1_SFT-256K** (Apache-2.0 ✅), Misha24-10/F5-TTS_RUSSIAN, hotstone228/F5-TTS-Russian (CC BY-NC-SA), attashe/F5-TTS-Ru-finetune (CC BY-NC).
- **What problem it solves:** a flow-matching TTS with voice cloning from a reference. High naturalness.
- **Why it is useful for us:** gives the best quality and any voices from a sample. ESpeech uses RUAccent for stresses ✅. **Limitations:** the model is not autoregressive, it synthesizes the whole phrase in N ODE steps, there is no real streaming. On the 1650 Ti a short phrase will take, by estimate, about 0.5–2 s. Not suitable for "minimal latency", except as a "quality" mode.
- **Requirements:** PyTorch, a CUDA GPU (about 2–3 GB, estimate). The code is MIT. The weight licenses vary.
- **Documentation link:** https://github.com/SWivid/F5-TTS , https://huggingface.co/ESpeech/ESpeech-TTS-1_SFT-256K

### Fish Speech / OpenAudio S1-mini
- **Name:** Fish Speech (fishaudio), the model OpenAudio S1-mini (0.5B) ⚠️.
- **What problem it solves:** a multilingual LLM-TTS with cloning, Russian is supported ⚠️ (per the model cards).
- **Why it is useful for us:** good quality, but the weights are under the CC BY-NC-SA 4.0 license. I found no official VRAM requirements. For a 4 GB Turing and minimal latency this is a doubtful choice (estimate). The project's latest status and the model versions have to be checked ⚠️.
- **Requirements:** a CUDA GPU, Linux/WSL preferable ⚠️. The code is Apache-2.0 (⚠️), the weights CC BY-NC-SA.
- **Documentation link:** https://github.com/fishaudio/fish-speech

### CosyVoice 3 (Fun-CosyVoice3-0.5B)
- **Name:** CosyVoice 3 (FunAudioLLM).
- **What problem it solves:** a multilingual TTS with streaming and cloning, Russian is in the language list ⚠️ (secondary sources).
- **Why it is useful for us:** there is streaming. A third-party blog writes that the 0.5B model fits in 2.5–4 GB of VRAM in FP16 ⚠️. For 4 GB this is borderline. I did not compare the Russian quality.
- **Requirements:** Python, PyTorch, CUDA. Linux preferable, difficulties are possible on Windows ⚠️. Apache-2.0 ⚠️.
- **Documentation link:** https://github.com/FunAudioLLM/CosyVoice

### Kokoro-82M
- **Name:** Kokoro-82M (hexgrad) v1.0.
- **What problem it solves:** a small and fast TTS.
- **Why it is useful for us:** **Russian is officially not supported** ✅: v1.0 has 8–9 languages without Russian. Amateur ports `da1353/kokoro-ru` and `zaakirio/kokoro-ru` exist ⚠️ with a claimed WER of 2.5% versus 4.38% for Piper, per the author. An interesting experiment for the CPU, but not the main path.
- **Requirements:** CPU/GPU, Apache-2.0 (the official model). The port's weights are listed as OpenRAIL ⚠️.
- **Documentation link:** https://github.com/hexgrad/kokoro , https://huggingface.co/hexgrad/Kokoro-82M

### MOSS-TTS (OpenMOSS), including MOSS-TTS-Nano
- **Name:** MOSS-TTS, MOSS-TTS-Nano (about 100M, aimed at the CPU and streaming) ⚠️.
- **What problem it solves:** a family of TTS models with streaming. Version 1.5 (8B) claims 30+ languages, including Russian ⚠️.
- **Why it is useful for us:** Nano is a potentially interesting CPU candidate. I **did not confirm** Russian support in Nano specifically or the quality.
- **Requirements:** see the repository ⚠️.
- **Documentation link:** https://github.com/OpenMOSS/MOSS-TTS

---

## 7. Cloud TTS (optional)

The network latency to the cloud from Russia or the EU is tens of ms plus the synthesis time. In the cloud you must take a **streaming** API: gRPC or WebSocket.

### Yandex SpeechKit
- **Name:** Yandex SpeechKit, API v3 (gRPC, streaming) ✅.
- **What problem it solves:** cloud speech synthesis, strong Russian voices of both genders (alena, filipp, ermil, jane, madirus etc., ⚠️ list from memory), roles, SSML/TTS markup.
- **Why it is useful for us:**
  - The best Russian quality among the clouds (subjectively, ⚠️). Audio is streamed.
  - **Price:** API v3 — **0.16 RUB per request** (up to 250 characters). API v1 — 1320 RUB per 1 million characters including VAT ✅ (the pricing page). For subtitles v3 is very cheap.
  - I did not find the latency to the first chunk officially ⚠️, it must be measured.
- **Requirements:** a Yandex Cloud account, the Python SDK `yandex-speechkit` or gRPC. Paid.
- **Documentation link:** https://yandex.cloud/ru/docs/speechkit/tts/ , pricing: https://yandex.cloud/ru/docs/speechkit/pricing

### Azure AI Speech (Neural TTS ru-RU)
- **Name:** Azure Neural TTS: ru-RU-SvetlanaNeural, ru-RU-DariyaNeural (female), ru-RU-DmitryNeural (male) (⚠️ list from memory, check against language-support).
- **What problem it solves:** a cloud TTS with streaming through the Speech SDK, SSML.
- **Why it is useful for us:** a stable Python SDK with streaming output. 0.5 million characters per month are free ✅. **Price:** the official page gave no figures. A third-party source names $16 per 1M characters for Neural and $22 for Neural HD ⚠️. Availability for users from Russia is limited ⚠️.
- **Requirements:** an Azure subscription, `azure-cognitiveservices-speech`. Paid.
- **Documentation link:** https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=tts , https://azure.microsoft.com/en-us/pricing/details/speech/

### Google Cloud Text-to-Speech
- **Name:** Google Cloud TTS (Standard, WaveNet, Neural2, Chirp 3 HD). Chirp 3 HD has streaming synthesis ⚠️.
- **What problem it solves:** a cloud TTS, Russian voices of both genders.
- **Why it is useful for us:** Chirp 3 HD costs **$30 per 1M characters** ✅ (localized versions of the pricing page). Standard voices have a free limit. There is no separate price for streaming. Payment from Russia is difficult ⚠️.
- **Requirements:** a GCP account, `google-cloud-texttospeech`. Paid.
- **Documentation link:** https://cloud.google.com/text-to-speech/docs , https://cloud.google.com/text-to-speech/pricing

### ElevenLabs
- **Name:** ElevenLabs Flash v2.5 (32 languages, including Russian) ✅.
- **What problem it solves:** a cloud TTS with minimal latency, WebSocket streaming.
- **Why it is useful for us:** the vendor claims about 75 ms. An independent Vapi benchmark (06.2026) showed a median of ~197 ms to first sound ⚠️. **Price:** about $0.05 per 1k characters ($50 per 1M) per the API page, as quoted by Vapi ⚠️. Text normalization in Flash is turned off: numbers must be spelled out ourselves ✅.
- **Requirements:** an API key, a Python SDK. Paid, payment from Russia is difficult ⚠️.
- **Documentation link:** https://elevenlabs.io/docs/models , https://elevenlabs.io/pricing/api

### SaluteSpeech (Sber)
- **Name:** SaluteSpeech, speech synthesis (voices Наталья, Борис, Марфа, Тарас etc. ⚠️ from memory).
- **What problem it solves:** a cloud Russian TTS, gRPC streaming.
- **Why it is useful for us:** good Russian quality. **Important:** since 15.07.2026 connecting new clients and buying packages is unavailable ✅ (developers.sber.ru). For individuals there was a Freemium of 200,000 characters. For a new project it is effectively unavailable.
- **Requirements:** a Sber ID / Studio account.
- **Documentation link:** https://developers.sber.ru/docs/ru/salutespeech/overview , https://developers.sber.ru/docs/ru/salutespeech/tariffs/individual-tariffs

---

## 8. Low-latency audio playback (Windows)

### python-sounddevice
- **Name:** sounddevice 0.5.6 (08.2026) ✅.
- **What problem it solves:** audio output and input through PortAudio (MME, DirectSound, WASAPI, ASIO), numpy arrays, callbacks.
- **Why it is useful for us:**
  - `OutputStream(latency='low', blocksize=...)` with WASAPI. In the callback we read from our own queue of PCM chunks, so a new phrase starts sounding at once, without opening the device.
  - `sd.play()` is fine for a prototype, but for minimal latency it is better to keep the stream open permanently.
  - WASAPI exclusive mode is supported (`sd.WasapiSettings(exclusive=True)`).
- **Requirements:** Python ≥3.7, PortAudio is included in the wheel. MIT, active.
- **Documentation link:** https://python-sounddevice.readthedocs.io/ , https://github.com/spatialaudio/python-sounddevice

### simpleaudio / PyAudio
- **Name:** simpleaudio, PyAudio.
- **What problem it solves:** simple playback.
- **Why it is useful for us:** simpleaudio is **abandoned** (the last release is around 2019, from memory ⚠️), I do not recommend it for new Python versions. PyAudio is alive, but its API is low-level and inconvenient. It can be used, but sounddevice has a better API.
- **Requirements:** PyAudio — MIT, PortAudio.
- **Documentation link:** https://github.com/hamiltron/py-simple-audio , https://people.csail.mit.edu/hubert/pyaudio/

### Speech speed-up (time-stretch)
- **Name:** the TTS's own speed settings (Piper `length_scale`, Silero SSML `<prosody rate>`), pyrubberband (Rubber Band), `librosa.effects.time_stretch`.
- **What problem it solves:** speeds speech up when the next subtitle is already on screen and the previous one is still sounding.
- **Why it is useful for us:**
  - **It is best to speed up at the synthesis stage:** it is free and without artifacts.
  - Post-processing: Rubber Band sounds better but needs a binary; librosa is slower and with "phase" artifacts.
  - Queue policy: (a) interrupt the current phrase with the new one; (b) speed up by queue length (for example, ×1.0 / ×1.25 / ×1.5); (c) drop the stale.
- **Requirements:** pyrubberband — ISC, plus the `rubberband` CLI (GPL). librosa — ISC.
- **Documentation link:** https://github.com/bmcfee/pyrubberband , https://breakfastquay.com/rubberband/ , https://github.com/librosa/librosa

---

## 9. Determining gender by name and template parsing

### Character config (the recommended main way)
- **Name:** our own dictionary `speakers.toml`: `name → voice`.
- **What problem it solves:** reliably matches a speaker with a voice.
- **Why it is useful for us:** a film or series has few characters. An unknown name is matched against the known ones through RapidFuzz, a new name automatically gets a gender (see below) and the next free voice of that gender. This way different characters have different voices.
- **Requirements:** —.
- **Documentation link:** —.

### pymorphy3 (the Name tag, gender)
- **Name:** pymorphy3 (see section 5).
- **What problem it solves:** `morph.parse("Анна")` → `Name,femn`.
- **Why it is useful for us:** works offline, instantly, covers ordinary Russian names well. It does not know foreign and fictional names. A fallback heuristic: an ending in -а/-я means the feminine gender, with exceptions (Никита, Илья, Кузьма…).
- **Requirements:** see above.
- **Documentation link:** https://github.com/no-plagiarism/pymorphy3

### russiannames
- **Name:** russiannames (datacoon).
- **What problem it solves:** parses Russian full names and determines gender.
- **Why it is useful for us:** gives a fuller name base. **Limitation:** needs MongoDB as a backend ✅, which is heavy for our task. The project is old ⚠️.
- **Requirements:** Python 3, MongoDB.
- **Documentation link:** https://github.com/datacoon/russiannames

### pytrovich
- **Name:** pytrovich, a port of Petrovich.
- **What problem it solves:** declines Russian names. Since 0.0.2 it determines gender by first name and patronymic ✅.
- **Why it is useful for us:** a light alternative to pymorphy3 for determining gender.
- **Requirements:** Python, MIT ⚠️.
- **Documentation link:** https://github.com/petrovich/pytrovich

### name-dataset
- **Name:** names-dataset (philipperemy).
- **What problem it solves:** gender and country by name, data from 100+ countries.
- **Why it is useful for us:** partially covers foreign names in Russian transcription (⚠️, mostly Latin script). Requires about 3.2 GB of RAM ✅. Excessive for us.
- **Requirements:** Python. The license is Apache-2.0 ⚠️.
- **Documentation link:** https://github.com/philipperemy/name-dataset

---

## 10. Windows or WSL2

| Component | Native Windows | WSL2 |
|---|---|---|
| CUDA/GPU | ✅ fully | ✅ CUDA in WSL is officially supported: the driver is installed only in Windows |
| Receiving a network stream (RTSP/WebRTC) | ✅ | ⚠️ NAT by default: incoming connections require port forwarding. The `networkingMode=mirrored` mode helps |
| USB/ADB (scrcpy over a cable) | ✅ | ⚠️ only through usbipd-win (USB device forwarding) |
| Virtual webcams (DroidCam/Iriun) | ✅ | ❌ not visible from WSL, there is no v4l2loopback in the WSL kernel by default |
| Windows OCR / SAPI / OneCore | ✅ | ❌ |
| Audio | ✅ WASAPI, minimal latency | ⚠️ WSLg: PulseAudio → an RDP channel into Windows. This is an extra buffer; complaints of crackling and delays occur (forums, ⚠️ without figures) |

**Recommendation.** **Run the whole pipeline natively in Windows** (Python 3.12, venv). This gives minimal audio latency (WASAPI), direct access to the camera, USB, Windows OCR and SAPI, and there is no need to tie two OSes together. WSL2 should be used only for experiments with heavy TTS that install badly on Windows (CosyVoice, Fish Speech, builds with triton). Such a model should be brought up in WSL as a local server (HTTP/WebSocket) and PCM passed to a Windows process, rather than playing sound from WSL. Inter-process localhost adds units of ms (estimate).

- **Documentation links:** https://learn.microsoft.com/en-us/windows/wsl/tutorials/gpu-compute , https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl , https://learn.microsoft.com/en-us/windows/wsl/networking , https://learn.microsoft.com/en-us/windows/wsl/connect-usb , https://github.com/dorssel/usbipd-win , https://github.com/microsoft/wslg

---

## 11. Similar open-source projects (ideas and code)

### owocr
- **Name:** owocr (AuroraWright).
- **What problem it solves:** continuously OCRs a screen region or the clipboard with different engines (Windows OCR, Google Lens, PaddleOCR etc.), filters duplicates.
- **Why it is useful for us:**
  - Ready wrappers of OCR engines, including WinRT OCR.
  - The "text has settled / do not duplicate" logic and the approach to the capture loop — exactly our task without TTS.
  - The project is aimed at Japanese, but works with other languages too ✅.
- **Requirements:** Python, Windows/macOS/Linux. GPL-3.0 ⚠️.
- **Documentation link:** https://github.com/AuroraWright/owocr

### GameSentenceMiner
- **Name:** GameSentenceMiner (bpwhelan).
- **What problem it solves:** a tool for learning a language from games. Uses a fork of owocr for OCR of game text.
- **Why it is useful for us:** examples of region selection, change detection and text stabilization in real-time OCR.
- **Requirements:** Windows and others. Check the license ⚠️.
- **Documentation link:** https://github.com/bpwhelan/GameSentenceMiner

### LunaTranslator
- **Name:** LunaTranslator (HIllya51).
- **What problem it solves:** a visual novel translator for Windows: a text hook, OCR (several engines), **TTS** (Windows TTS, VOICEVOX, VITS etc.) ✅.
- **Why it is useful for us:** the closest in essence ready product "OCR → TTS" on Windows. You can see how region selection, the repeat filter and binding voices to characters are done. **Limitation:** aimed at Japanese and Chinese and at screen capture, not a camera.
- **Requirements:** Windows. GPL-3.0 ✅.
- **Documentation link:** https://github.com/HIllya51/LunaTranslator

### GameOCRTTS
- **Name:** GameOCRTTS (MrFlapstaart).
- **What problem it solves:** a screenshot of a text bubble in a game, then OCR and TTS.
- **Why it is useful for us:** a minimal example of the same pipeline. A small project, I did not check the maintenance status ⚠️.
- **Requirements:** Windows ⚠️.
- **Documentation link:** https://github.com/MrFlapstaart/GameOCRTTS

### Textractor
- **Name:** Textractor (Artikash).
- **What problem it solves:** extracts text from games by hooking into the process, without OCR.
- **Why it is useful for us:** it does not suit us directly, because we have a camera and a TV. The ideas of the extensions are useful: a repeat filter, handling a stream of lines. The project has not been developed for a long time ⚠️.
- **Requirements:** Windows. GPL-3.0.
- **Documentation link:** https://github.com/Artikash/Textractor

### VideoSubFinder
- **Name:** VideoSubFinder.
- **What problem it solves:** finds frames with hard subtitles (hardsub) in a video offline and cuts them out for OCR.
- **Why it is useful for us:** the algorithms for finding the subtitle strip and detecting text change by color and contours can be carried over to real time.
- **Requirements:** Windows/Linux. GPL ⚠️.
- **Documentation link:** https://sourceforge.net/projects/videosubfinder/ (curl gets 403 from SourceForge's protection, it opens in a browser)

---

## Recommended stack

| Step | Main choice | Fallback |
|---|---|---|
| Video phone → PC | **scrcpy 5.x `--video-source=camera --video-codec=h264 --no-audio`** over USB (or ADB over Wi-Fi) + window capture (`windows-capture`) | **DroidCam** (a virtual camera, `cv2.VideoCapture` + a "last frame" thread); or an RTSP app + PyAV with `nobuffer/low_delay` |
| Decoding/reading | A separate thread, only the last frame is kept | PyAV with low-latency flags |
| Geometry | A homography from 4 corners set by a click during calibration (OpenCV) | Auto-finding the ROI from an accumulated text mask |
| Change detection | A binary mask of white text → the fraction of XOR pixels + dHash; OCR when the text has settled for 1–2 frames | SSIM (scikit-image) |
| OCR | **RapidOCR + PP-OCRv5 `eslav` rec** (onnxruntime, CPU; CUDA EP if needed), without the detector, by lines | **Windows.Media.Ocr** (ru-RU) through `winrt-Windows.Media.Ocr` |
| Post-processing | A Latin↔Cyrillic/digit table + RapidFuzz (dedup, names) + a regex template from the config | pymorphy3 / pyspellchecker for a dictionary check |
| Gender / voice | A character config → pymorphy3 (`Name`, `masc/femn`) → a heuristic by ending | pytrovich |
| TTS | **Silero `v5_6_ru`** (aidar/eugene ♂, baya/kseniya/xenia ♀), the model preloaded, CPU or GPU | **Piper / sherpa-onnx** (`ru_RU` denis/dmitri/ruslan ♂, irina ♀) or **Vosk-TTS ru-multi** (3♀/2♂). Cloud: **Yandex SpeechKit v3** (streaming, 0.16 RUB per request) |
| Audio | sounddevice, a permanently open `OutputStream` (WASAPI, `latency='low'`) + our own queue + speed-up via TTS parameters | pyrubberband for time-stretch |
| Platform | **Native Windows, Python 3.12** | WSL2 only as a server for experimental TTS |

**A rough latency budget.** All numbers are estimates, they must be measured. There are no confirmed benchmarks for this combination.

| Stage | Estimate |
|---|---|
| Camera + phone encoder + transfer + decode (scrcpy over USB / Wi-Fi) | ~50–150 ms (estimate; for DroidCam a third-party guide gives 30–60 ms over USB and 100–200 ms over Wi-Fi ⚠️) |
| Window capture / getting a frame | ~0–33 ms (about 1 frame at 30 fps) |
| Waiting for "settled" text (1–2 frames at 30 fps) | ~33–67 ms |
| Preprocessing + change detection | ~2–10 ms |
| OCR of one or two lines (PP-OCRv5 mobile rec, CPU) | ~20–80 ms (estimate) |
| Parsing, correction, voice choice | <5 ms |
| TTS to first sound (Silero/Piper, a short phrase) | ~50–300 ms (estimate; Piper is usually faster than Silero) |
| WASAPI audio buffer | ~10–30 ms |
| **Total** | **≈ 0.2–0.65 s** (estimate) |

To get closer to the lower bound: 60 fps on the camera (if it manages), H.264, USB instead of Wi-Fi, models warmed up at startup, the audio stream always open, long phrases spoken by sentences: the first sentence is synthesized and starts playing while the second is being synthesized.

---

## What to check by hand

1. **The "glass-to-glass" video latency** for scrcpy (USB and Wi-Fi), DroidCam, Iriun and an RTSP app on your own phone and router. Method: a stopwatch with ms on the TV screen next to the PC window, a photo of both screens in one shot. I found no figures for scrcpy's camera mode.
2. **How to get scrcpy frames in Python on Windows.** Window capture (`windows-capture`) or our own protocol client. The compatibility of `py-scrcpy-client` with the scrcpy 5.x protocol is not checked.
3. **The speed and accuracy of OCR** of RapidOCR eslav and Windows OCR on real TV frames shot by a camera (moiré, outline, tilt). There are no public measurements on the GTX 1650 Ti. The exact capability name for Russian OCR in Windows: `Language.OCR~~~ru-RU~0.0.1.0` (not checked).
4. **Does CUDA EP of onnxruntime-gpu 1.32 work** on the user's driver and CUDA, and is the GPU worth it for single-line rec compared with the CPU. The current status of DirectML (the last `onnxruntime-directml` came out in March 2026).
5. **The synthesis time of Silero `v5_6_ru`** on the CPU and GPU for phrases of 5–15 words. The README has no numbers. The gender of the v5 voices is not stated in the official table (aidar/eugene — male, baya/kseniya/xenia — female, by names and demos).
6. **Licenses:** Silero (CC BY-NC, except CIS base — MIT), Piper (GPL-3.0, the voices vary), Vosk-TTS ru-multi (not checked), RHVoice voices (CC BY-NC-ND). For home use this is not a problem.
7. **Qwen3-TTS on Turing without FlashAttention 2:** the real speed and VRAM for 0.6B and 1.7B on 4 GB. Not checked, no data.
8. **XTTS-v2, CosyVoice 3, Fish/OpenAudio S1-mini, MOSS-TTS-Nano:** real operation on 4 GB, quality of Russian, installation on Windows. The information is secondary.
9. **Vosk-TTS:** the current official version of the model (0.7 on HF alphacep versus 0.9 on mirrors).
10. **Cloud prices and availability from Russia:** Azure (the official price was not read, $16/1M is a third-party source), ElevenLabs ($50/1M by a quote, OpenRouter has a different price), Google Chirp 3 HD ($30/1M by localized pages), the latency to the first chunk of Yandex SpeechKit v3. The lists of Azure and Yandex voices are given from memory.
11. **The lists of Russian voices** of Yandex, Azure and SaluteSpeech (from memory). SaluteSpeech has been closed to new clients since 15.07.2026.
12. **The paid restrictions of DroidCam and Iriun** (resolution, watermark) in the December 2026 versions, H.264/RTSP support in IP Webcam.
13. **Audio from WSLg:** the real latency was not measured. The recommendation "audio only from Windows" is based on the architecture (PulseAudio → RDP) and forum complaints.
14. **Licenses and status** of owocr, GameSentenceMiner, GameOCRTTS, VideoSubFinder and Surya (the weights).
