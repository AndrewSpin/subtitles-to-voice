> **Архив:** документ сохранён для истории и не отражает текущее состояние проекта (исследование отклонено: телефон остаётся только камерой).

# OCR прямо на телефоне: исследование для sub-reader

Дата: 13.12.2026. Контекст: [architecture.md](../architecture.md) («концепция 2»: видео с телефона идёт на ПК, OCR делается на ПК) и [tools-catalog.md](tools-catalog.md).

Обозначения: ✅ — проверено по официальной документации или исходному коду (ссылка рядом); ⚠️ — не проверено или вторичный источник; **(оценка)** — моё число без замера. Бенчмарков для связки «S24 + PP-OCRv5 eslav» я не нашёл, поэтому все цифры скорости для S24 — оценки.

---

## Краткий ответ

**Да, русский OCR можно целиком делать на Galaxy S24**, но не через Google ML Kit: в ML Kit Text Recognition v2 русского языка по-прежнему нет. Рабочий путь — та же модель, что и на ПК, **PP-OCRv5 `eslav_mobile_rec`**. Её можно запустить через ONNX Runtime Android (у PaddleOCR есть официальный Android-SDK на ORT) или через ncnn (есть открытый демо-проект с кириллической моделью и живой камерой). Выигрыш по задержке по сравнению с передачей видео на ПК есть, но **умеренный: примерно 30–80 мс (оценка) из общих ~300–400 мс**. Главную часть бюджета по-прежнему занимают TTS и ожидание, пока субтитр устоится. Сильнее выигрываем в стабильности: нет дрожания видео по Wi-Fi, нет артефактов H.264 на буквах, кадр анализируется в полном разрешении. **Рекомендация:** сделать на телефоне Kotlin-приложение на CameraX. Оно вырезает полосу субтитров и определяет смену текста. Первый шаг — гибрид: на ПК уходит маленькая картинка ROI. Второй шаг — OCR на телефоне, на ПК уходит JSON с текстом. Канал: WebSocket через USB (`adb reverse`), запасной вариант — Wi-Fi с `WIFI_MODE_FULL_LOW_LATENCY`.

---

## 0. Какой процессор в S24 и что это значит

| Модель | SoC | Где продаётся |
|---|---|---|
| Galaxy S24 / S24+ (SM-S921B, SM-S926B и т.п., индекс **B**) | **Exynos 2400** (CPU 10 ядер, GPU Xclipse 940 на RDNA3, NPU Samsung) | Европа, Великобритания, Индия, ОАЭ и большинство других рынков. В РФ ввозят в основном эти версии ⚠️ |
| Galaxy S24 / S24+ (индексы U/U1/0/N) | **Snapdragon 8 Gen 3 for Galaxy** (Adreno 750, Hexagon NPU v75) | США, Канада, Китай, Тайвань, Гонконг, Корея |
| Galaxy S24 Ultra | Snapdragon 8 Gen 3 for Galaxy | везде |

Источники: [Android Authority](https://www.androidauthority.com/samsung-galaxy-s24-snapdragon-vs-exynos-countries-3402659/), [GSMArena](https://www.gsmarena.com/samsung_galaxy_s24_and_s24_exynos_snapdragon_split_confirmed-news-61246.php), [SamMobile](https://sammobile.com/news/galaxy-s24-series-exynos-snapdragon-countries). Свой вариант можно узнать так: `adb shell getprop ro.soc.model` (или `ro.hardware`, `ro.product.model`).

**Что это значит для ускорения:**

- **CPU (ARM64, NEON/XNNPACK)** одинаково доступен на обоих вариантах. Для крошечной rec-модели (~2M параметров) это основной и самый предсказуемый путь. Автор ncnn прямо пишет в своём демо: *«Most small models run slower on GPU than on CPU, this is common»* ✅ ([nihui/ncnn-android-ppocrv5](https://github.com/nihui/ncnn-android-ppocrv5)).
- **GPU.** На Snapdragon это Adreno 750 (OpenCL, Vulkan, хорошо поддерживается LiteRT GPU и ncnn Vulkan). На Exynos это Xclipse 940: в синтетике OpenCL на уровне Adreno 750 ([Wccftech](https://wccftech.com/exynos-xclipse-940-slower-than-the-snapdragon-8-gen-3-adreno-750-in-opencl-vulkan-tests/)), но как работают с ним делегаты LiteRT GPU и ncnn Vulkan, я не проверил ⚠️.
- **NPU.** NNAPI в Android объявлен устаревшим начиная с Android 15 ✅ ([NNAPI Migration Guide](https://developer.android.com/ndk/guides/neuralnetworks/migration-guide)), полагаться на него не стоит.
  - Snapdragon: ONNX Runtime QNN EP (Maven-пакет `onnxruntime-android-qnn`, [документация](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html)) и LiteRT NPU (рантайм Qualcomm под Hexagon v75) ✅.
  - Exynos: в LiteRT заявлен «Samsung Exynos AI LiteCore», но готового рантайм-модуля нет, dispatch-библиотеку нужно собирать из исходников ✅ ([LiteRT NPU](https://developers.google.com/edge/litert/next/npu)). Для домашнего проекта это непрактично.
  - Вывод: **NPU для нашей задачи не нужен.** Rec-модель с динамической шириной входа плохо ложится на NPU: обычно нужны фиксированные формы и квантование. Выигрыш на модели такого размера сомнителен (оценка).
- **ОС:** S24 вышел на Android 14 и получает обновления. В декабре 2026 на нём, вероятно, Android 16 / One UI 8.x ⚠️. Нам подходит любая из этих версий: CameraX, foreground service и WifiLock low-latency доступны с Android 10–14.

---

## 1. OCR на телефоне: варианты

### 1.1 Google ML Kit Text Recognition v2 — **русского нет** ❌

- **Что это:** бесплатный on-device OCR от Google (`com.google.mlkit:text-recognition`), отлично интегрирован с CameraX (`MlKitAnalyzer`).
- **Русский:** **не поддерживается** ✅. На официальной странице языков ([v2/languages](https://developers.google.com/ml-kit/vision/text-recognition/v2/languages)) поддержаны только письменности Latin, Chinese, Devanagari, Japanese и Korean. Среди 37 «supported» языков русского нет. «Cyrillic script model» упомянута только в таблице «mapped languages» (для осетинского и туркменского), и выбрать её через публичный API нельзя: класса `TextRecognizerOptions` для кириллицы нет.
- **Вывод:** для субтитров «Имя: текст» на кириллице не подходит.

### 1.2 PP-OCRv5 `eslav` / `cyrillic` через ONNX Runtime Android — **основной кандидат** ✅

- **Что это:** те же модели PaddleOCR, что и в плане для ПК. `eslav_PP-OCRv5_mobile_rec` покрывает русский, белорусский, украинский и английский. Точность на внутреннем наборе 81.6% по [странице мультиязычных моделей](https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html) (в tools-catalog записано 85.8% из release notes; источники расходятся ⚠️). `cyrillic_PP-OCRv5_mobile_rec` даёт 80.27%.
- **Готовая ONNX-модель:** [PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx) (`inference.onnx` + `inference.yml`, обновлено 05.2026) ✅. Словарь символов лежит прямо в `inference.yml` (`PostProcess.character_dict`) ✅.
- **Официальный Android-SDK PaddleOCR:** [`deploy/ppocr-android`](https://github.com/PaddlePaddle/PaddleOCR/tree/main/deploy/ppocr-android) ✅. Это Kotlin, ONNX Runtime 1.21.1, OpenCV, minSdk 26, Apache-2.0. API: `PaddleOCR.create(context, config, engineConfig, detModelAssetPath, recModelAssetPath, recConfigAssetPath)`, затем `recognize(bitmap)`. Результат содержит тайминги по этапам ([документация](https://www.paddleocr.ai/v3.7.0/en/version3.x/inference_deployment/cross_platform/android_deployment.html)).
  - Официально проверены PP-OCRv5_mobile и PP-OCRv6. Мультиязычные rec-модели в документации не упомянуты, но rec-конфиг подаётся как `inference.yml`, поэтому подстановка eslav, скорее всего, заработает без правок кода ⚠️ (не проверено).
  - По коду (`ORTSessionManager.kt`) используется только CPU EP ORT с `numThreads=4` по умолчанию. XNNPACK, NNAPI и QNN не подключены ✅. XNNPACK EP входит в стандартный `onnxruntime-android` ✅ ([документация XNNPACK EP](https://onnxruntime.ai/docs/execution-providers/Xnnpack-ExecutionProvider.html)), его можно добавить и сравнить.
  - Живой камеры в демо нет, только выбор картинки из галереи. Камеру придётся добавить самому через CameraX.
  - Rec-препроцессор: высота 48, ширина пропорциональна, максимум 3200 ✅ (`RecPreprocessor.kt`).
- **Замер скорости, который удалось найти:** в документации есть пример вывода бенчмарка: устройство GM1900 (OnePlus 7, Snapdragon 855, 2019 г.), Android 9, 5 строк, **распознавание 66.2 мс на все 5 строк**, детекция 348.7 мс, холодная загрузка 158 мс ✅. Это один прогон старой модели (v5 mobile, китайский словарь, он больше eslav), а не официальный бенчмарк.
- **Оценка для S24:** CPU S24 в однопотоке примерно в 1.5–2.5 раза быстрее SD855 (оценка). Значит, **rec одной-двух строк займёт ~5–30 мс** (оценка), детектор (если он нужен) ~80–200 мс (оценка). Детектор нам не нужен: строки режем сами, по проекции маски.

### 1.3 PP-OCRv5 через ncnn — **готовый демо с кириллицей и живой камерой** ✅

- [nihui/ncnn-android-ppocrv5](https://github.com/nihui/ncnn-android-ppocrv5): автор ncnn, активно обновляется (10.2026), есть готовый APK. NDK-камера, живое распознавание, выбор CPU или GPU (Vulkan). Модели переведены на динамическую форму входа.
- [MistAsh/ncnn-android-ppocrv5-ru-fuzzy](https://github.com/MistAsh/ncnn-android-ppocrv5-ru-fuzzy): форк, где китайская rec-модель **заменена на `cyrillic_PP-OCRv5_mobile_rec`** (сконвертирована в ncnn) ✅ по README. Распознаёт по кнопке, а не потоком.
- Готовые ncnn-веса eslav и cyrillic: [HF qefro/pp-OCRv5-6-ncnn](https://huggingface.co/developerabu/pp-OCRv5-6-ncnn) ⚠️ (сторонний репозиторий).
- **Плюсы:** нативный C++, очень быстро на ARM, демо уже умеет камеру. **Минусы:** код на C++/JNI, сборка с NDK, opencv-mobile, ncnn. Цифр скорости в README нет.

### 1.4 PP-OCRv5 через LiteRT (TFLite)

- [iFleey/PPOCRv5-Android](https://github.com/iFleey/PPOCRv5-Android): CameraX, живой OCR, LiteRT с GPU (OpenCL) и запасным CPU XNNPACK, FP16 .tflite. Модели только основные (CJK + латиница, `keys_v5.txt`), кириллицы нет. eslav пришлось бы конвертировать в .tflite самому ⚠️. Автор пишет о «2-4x speedup» на GPU без цифр по устройствам. Для нас интересен как образец кода «CameraX → JNI → OCR».

### 1.5 Paddle Lite / FastDeploy

- Paddle Lite: официальный shell-демо в `Paddle-Lite-Demo` (ветка `feature/paddle-x`), Paddle Lite 2.14rc, только CPU (`valid_targets=arm`), проверены PP-OCRv3/v4/v5 mobile ✅ ([документация](https://www.paddleocr.ai/v3.3.1/en/version3.x/deployment/on_device_deployment.html)). Сам PaddleOCR в 3.7 перешёл для Android на ONNX Runtime (см. 1.2). Paddle Lite можно считать устаревающим путём ⚠️.
- [equationl/paddleocr4android](https://github.com/equationl/paddleocr4android): удобная обёртка над Paddle Lite (v1.3.0, 02.2026). Мультиязычные модели нужно конвертировать в `.nb` самому ⚠️.
- FastDeploy для Android новых релизов не получал. Не рекомендую ⚠️ (не перепроверял).

### 1.6 MNN

- [alibaba/MNN](https://github.com/alibaba/MNN) 3.6.2 (10.2026) активно развивается. RapidOCR умеет MNN как бэкенд на ПК. Готового Android-демо с eslav я не нашёл. Смысла выбирать его вместо ORT или ncnn нет.

### 1.7 RapidOCR на Android

- [RapidAI/RapidOcrAndroidOnnx](https://github.com/RapidAI/RapidOcrAndroidOnnx): последний релиз 1.3.0 от 02.2023, модели PP-OCRv3, кириллицы нет ✅ (по GitHub API). Фактически заброшен. Его заменил официальный `ppocr-android` из PaddleOCR.

### 1.8 Tesseract4Android (rus)

- [adaptech-cz/Tesseract4Android](https://github.com/adaptech-cz/Tesseract4Android) 4.9.0 (06.2025), Apache-2.0, Tesseract 5. Нужен `rus.traineddata` (tessdata_fast или best).
- Русский поддерживается ✅. Скорость на строку — десятки–сотни мс (оценка). На снимке экрана камерой (муар, обводка субтитров) LSTM Tesseract обычно хуже PP-OCR (оценка). Подходит как простой запасной вариант, но не как основной.

### 1.9 Gemini Nano / ML Kit GenAI, Galaxy AI, встроенные API — **не подходят**

- **ML Kit GenAI Prompt API** (`com.google.mlkit:genai-prompt`, GA) принимает картинку и текст ✅ ([документация](https://developers.google.com/ml-kit/genai/prompt/android)). Но **Galaxy S24 нет в списках поддерживаемых устройств**: у Samsung начиная с S25 ✅ ([обзор GenAI](https://developers.google.com/ml-kit/genai)). Кроме того, API работает только в foreground, есть квота по батарее (`PER_APP_BATTERY_USE_QUOTA_EXCEEDED`), а одно кодирование картинки занимает ~0.6–0.8 с даже на Pixel 10 Pro ✅ ([блог Android Developers, 08.2025](https://android-developers.googleblog.com/2025/08/the-latest-gemini-nano-with-on-device-ml-kit-genai-apis.html)). Для субтитров с задержкой в десятки мс это не годится.
- **ML Kit GenAI Image Description** описывает сцену, а не распознаёт текст, и только на английском ✅ ([документация](https://developers.google.com/ml-kit/genai/image-description/android)).
- **Galaxy AI** (AI Select, извлечение текста в Галерее и т.п.) — функции для пользователя. Публичного API для сторонних приложений я не нашёл ⚠️. Exynos AI Studio (бывший ENN SDK) — инструментарий для NPU, а не OCR-сервис.
- **Встроенного OCR-API в Android нет.** Google Lens работает только через UI, без программного интерфейса.

### 1.10 Сводка по OCR на телефоне

| Вариант | Русский | Скорость rec 1–2 строк на S24 | Готовность | Вердикт |
|---|---|---|---|---|
| ML Kit Text Recognition v2 | ❌ нет | — | высокая | не подходит |
| PP-OCRv5 eslav + ONNX Runtime (PaddleOCR `ppocr-android`) | ✅ | ~5–30 мс (оценка) | официальный SDK на Kotlin, камеры нет | **основной** |
| PP-OCRv5 eslav/cyrillic + ncnn (nihui / MistAsh) | ✅ (cyrillic уже в форке) | ~5–30 мс (оценка) | демо с камерой, C++ | **альтернатива** |
| PP-OCRv5 + LiteRT (iFleey) | нужна конвертация | GPU/CPU, нет цифр | демо с CameraX | образец кода |
| Paddle Lite | нужна конвертация `.nb` | CPU | устаревает | нет |
| Tesseract4Android rus | ✅ | десятки–сотни мс (оценка) | высокая | запасной |
| Gemini Nano / GenAI | S24 не поддержан | ≥0.6 с только на кодирование | — | нет |

### 1.11 Нагрев и батарея за 2 часа

- Камера на флагманах Samsung сильно греет телефон. На форумах Samsung пишут о нагреве уже через минуты работы камеры и о том, что при перегреве камера гаснет или ограничивает работу ⚠️ (это отзывы пользователей, а не замеры: [Samsung Community](https://eu.community.samsung.com/t5/galaxy-s24-series/samsung-s24-ultra-overheating-and-draining-battery-while-using/td-p/9278852)). Отдельно жалуются на Exynos-версию ⚠️.
- **Как снизить нагрев (оценки и практика):**
  - Разрешение анализа: не 4K, а 1280×720 или 1920×1080 (у CameraX `ImageAnalysis` по умолчанию 640×480 ✅). Для крупного текста субтитров обычно хватает 1080p (оценка).
  - 30 fps вместо 60, если по замерам 30 достаточно.
  - **Не кодировать видео** (это главный плюс OCR на телефоне) и не держать `Preview` на полную яркость. Экран нужен включённым (см. раздел 2), но яркость можно поставить на минимум.
  - OCR запускать только при смене текста (это уже заложено в change detector), а не на каждом кадре.
  - Следить за `PowerManager.getThermalHeadroom()` и `addThermalStatusListener()` и при росте температуры снижать fps.
  - Зарядка: зарядка греет сильнее, чем работа от сети. У Samsung есть «Pause USB PD charging when gaming» (питание в обход батареи), но он работает **только для игр в Game Booster** и требует зарядки PPS ≥25 Вт ✅ ([Samsung](https://www.samsung.com/uk/support/apps-services/pause-usb-pd-power-delivery-charging-when-gaming-feature-on-your-galaxy-device)). Сработает ли он, если добавить своё приложение в Game Launcher как игру, не проверено ⚠️. Ещё вариант — «Защита батареи» (заряд до 80%): когда батарея заполнена, она меньше греется ⚠️.
  - Снять чехол, поставить телефон так, чтобы спина обдувалась, держать подальше от тёплого телевизора.
- **Батарея:** при подключённой зарядке на 15–25 Вт разряда за 2 часа быть не должно. Камера + CPU + экран потребляют, по оценке, 3–6 Вт (оценка). При питании от USB-порта ПК (USB 2.0/3.0, 2.5–4.5 Вт) **телефон может медленно разряжаться** (оценка). Для USB-варианта связи нужен хаб с отдельным питанием или порт ПК с PD.

---

## 2. Канал связи телефон ↔ ПК

Трафик крошечный: несколько сообщений в секунду по ~200–500 байт JSON (или 5–30 КБ при гибриде с ROI-картинкой). Значит, всё решают **задержка и дрожание (jitter) одного маленького пакета**, а не пропускная способность.

### 2.1 Сравнение протоколов

| Вариант | Задержка маленького сообщения (оценка) | Сложность на Android | Сложность на ПК (Python) | Комментарий |
|---|---|---|---|---|
| **Простой TCP** (строки JSON, `\n`) + `TCP_NODELAY` | ≈ RTT/2 сети, +0 | `java.net.Socket`, просто | `asyncio.start_server`, просто | минимум накладных расходов; переподключение пишется вручную |
| **WebSocket** (OkHttp на телефоне, `websockets` на ПК) | ≈ как TCP (+2–14 байт кадра) | OkHttp, просто | `websockets`, просто | ping/pong, понятные кадры, легко отлаживать; **рекомендую** |
| UDP | ≈ RTT/2, без задержек на ретрансмиссию | просто | просто | потеря пакета означает потерю реплики; придётся делать подтверждения и повторы. Выигрыш перед TCP на LAN — единицы мс (оценка) |
| HTTP POST / long-poll | +1–5 мс на запрос (оценка) | просто | FastAPI/aiohttp | лишние заголовки, а long-poll на ровном месте добавляет ещё одну задержку |
| MQTT | +брокер (Mosquitto), +1–5 мс (оценка) | Paho/HiveMQ | paho-mqtt | лишний процесс; полезен, только если потребителей много |
| gRPC (streaming) | ≈ TCP + HTTP/2 | grpc-kotlin + protobuf, тяжелее | grpcio | строгая схема, но это избыточно для одного типа сообщения |
| WebRTC DataChannel | ≈ UDP/SCTP, но ICE, DTLS, сигналинг | тяжело | aiortc | имеет смысл, только если одновременно гнать видео |
| **ADB по USB** (`adb reverse tcp:8765 tcp:8765`) | ~1 мс и стабильно (оценка) | приложение подключается к `127.0.0.1:8765` | сервер слушает localhost | нет Wi-Fi, нет jitter; телефон заодно заряжается; нужна отладка по USB (она уже нужна для scrcpy) |

### 2.2 Wi-Fi: на что обратить внимание

- **Режим энергосбережения Wi-Fi** (802.11 power save, «doze») заставляет телефон просыпаться только на маяки и DTIM. Поэтому пакеты к телефону и от него могут ждать до ~100–300 мс (оценка, зависит от DTIM роутера). На передачу от телефона влияет меньше, чем на приём, но тоже влияет.
- **Решение:** `WifiManager.createWifiLock(WIFI_MODE_FULL_LOW_LATENCY, tag).acquire()` (с Android 10) ✅ ([WifiManager](https://developer.android.com/reference/android/net/wifi/WifiManager#WIFI_MODE_FULL_LOW_LATENCY), [AOSP Wi-Fi low latency](https://source.android.com/docs/core/connect/wifi-low-latency)):
  - фреймворк явно отключает power save, а драйвер может уменьшить сканирование и роуминг;
  - **лок действует, только если** телефон подключён к точке доступа, **экран включён и приложение на переднем плане** ✅;
  - `WIFI_MODE_FULL_HIGH_PERF` устарел (API 34) и автоматически заменяется на LOW_LATENCY ✅;
  - проверить, что режим реально включился: `adb shell cmd wifi force-low-latency-mode enabled` для теста и `ping` с ПК на телефон с режимом и без, как в методике AOSP ✅.
- Типичный RTT по LAN на 5 ГГц без нагрузки — 2–10 мс, с редкими выбросами в десятки мс (оценка; зависит от роутера и эфира). 2.4 ГГц и загруженный эфир дают больше выбросов. Лучше держать телефон и ПК в одной сети 5/6 ГГц, а ПК подключить к роутеру кабелем.
- **Обнаружение ПК:** проще всего фиксированный IP ПК (резервация DHCP на роутере) в настройках приложения. NSD/mDNS (`NsdManager` на Android, `zeroconf` на Python) удобнее, но добавляет код и иногда глючит на Windows (брандмауэр, несколько сетевых адаптеров) ⚠️. Для USB-варианта обнаружение не нужно, всегда `127.0.0.1`.

### 2.3 Как держать камеру и экран включёнными 2 часа

- **Лучше всего — Activity на переднем плане** с `FLAG_KEEP_SCREEN_ON` (или `android:keepScreenOn`), минимальной яркостью и превью камеры (можно маленьким). Это заодно выполняет условия LOW_LATENCY WifiLock (экран включён, приложение на переднем плане).
- Дополнительно foreground service типа `camera` (`FOREGROUND_SERVICE_CAMERA`, Android 14+). Камера подпадает под ограничение while-in-use: **запустить такой сервис из фона нельзя**, только пока приложение видимо ✅ ([FGS types](https://developer.android.com/develop/background-work/services/fgs/service-types#camera)). Сервис страхует от того, что система убьёт процесс, если случайно свернуть приложение.
- Отключить оптимизацию батареи для приложения (Настройки → Приложения → Батарея → «Без ограничений») и убрать его из «спящих приложений» Samsung ⚠️ (меню у Samsung зависит от версии One UI).
- `PARTIAL_WAKE_LOCK` при включённом экране не нужен. Но если однажды захочется работать с выключенным экраном, учтите: LOW_LATENCY-лок тогда не действует.

### 2.4 Формат сообщения

Одна строка JSON на событие (NDJSON поверх TCP или текстовый кадр WebSocket):

```json
{
  "v": 1,
  "type": "line",            // line | clear | roi | hello | ping
  "seq": 1842,
  "t_frame_ns": 123456789000,   // SensorTimestamp кадра (elapsedRealtimeNanos)
  "t_settled_ns": 123456840000, // текст устоялся
  "t_sent_ns": 123456861000,    // отправка
  "text": "Иван: Где ты был всю ночь?",
  "speaker": "Иван",            // можно парсить и на ПК, тут — для отладки
  "lines": [{"text": "Иван: Где ты был всю ночь?", "conf": 0.97}],
  "ocr_ms": 14.2,
  "engine": "ppocrv5-eslav-ort"
}
```

- Разбор говорящего и выбор голоса лучше **оставить на ПК**: там уже есть pymorphy3, RapidFuzz и конфиг. С телефона приходит сырой текст и confidence.
- Для замера задержки нужны общие часы: при подключении сделать обмен `ping/pong` и оценить смещение часов телефона относительно ПК (как в NTP, по минимальному RTT). Тогда в метриках ПК видна задержка этапа «кадр → ПК».
- Для гибрида: `type: "roi"` с полем `img` (base64 PNG/JPEG) или бинарный кадр WebSocket с маленьким заголовком.

### 2.5 Рекомендация по каналу

**WebSocket. Основной транспорт — USB через `adb reverse`, запасной — Wi-Fi с LOW_LATENCY WifiLock и фиксированным IP.**

Почему так: телефону всё равно нужно питание 2 часа, а scrcpy уже требует ADB. Один USB-кабель к ПК (через хаб с питанием) даёт и зарядку, и задержку около 1 мс без выбросов. Код приложения одинаковый для обоих путей, меняется только адрес (`127.0.0.1` или IP ПК). Если ADB по каким-то причинам не подходит, TCP проще WebSocket лишь чуть-чуть, поэтому выбор между ними — дело вкуса. WebSocket удобнее из-за встроенного keepalive и кадров.

---

## 3. Сравнение задержек: три архитектуры

**Архитектуры:**
- **A. Видео → ПК → OCR** (текущий план): scrcpy/DroidCam, H.264, OCR на ПК.
- **B. OCR на телефоне → текст**: CameraX `ImageAnalysis` → ROI → детектор смены → PP-OCRv5 eslav на телефоне → JSON на ПК → TTS.
- **C. Гибрид ROI**: CameraX → ROI → детектор смены на телефоне → PNG/JPEG полосы субтитров (5–30 КБ) → OCR на ПК → TTS.

Время отсчитывается от момента, когда субтитр появился на экране ТВ. Задержку самого ТВ не учитываем: она одинакова для всех вариантов. Камера 30 fps, если не сказано иное.

| # | Этап | A: видео → ПК | B: OCR на телефоне | C: гибрид ROI | Источник |
|---|---|---|---|---|---|
| 1 | Ожидание начала экспозиции + экспозиция | 0–33 мс | 0–33 мс | 0–33 мс | inovex, Pixel 2 ✅ |
| 2 | Считывание сенсора + ISP → кадр в приложении | ~24 мс | ~24 мс | ~24 мс | inovex: «24 ms sensor to application» ✅ (Pixel 2; на S24 не мерили) |
| 3 | Аппаратное кодирование H.264 | 5–20 мс (оценка) | — | — | — |
| 4 | Передача | USB: 1–5 мс; Wi-Fi: 3–30 мс, I-кадры 50–150 КБ дают пики (оценка) | — (позже, этап 10) | — (позже, этап 10) | — |
| 5 | Декодирование на ПК | 3–15 мс (оценка) | — | — | — |
| 6 | Показ в окне scrcpy + захват окна (если используется захват окна) | 0–33 мс (1–2 vsync, оценка) | — | — | — |
| 7 | Warp + ROI + маска | 2–10 мс (ПК) | 1–5 мс (только Y-плоскость, маленький ROI, оценка) | 1–5 мс (оценка) | — |
| 8 | Детектор смены + ожидание «устоялось» (1–2 кадра) | 33–67 мс | 33–67 мс | 33–67 мс | одинаково; при 60 fps 17–33 мс |
| 9 | OCR 1–2 строк | 10–40 мс ПК CPU (оценка из каталога: 20–80) | 5–30 мс S24 CPU (оценка; ориентир — 66 мс на 5 строк на SD855 ✅) | кодирование PNG/JPEG 1–5 мс + OCR на ПК 10–40 мс (оценка) | — |
| 10 | Передача результата | — | JSON ~300 Б: USB ~1 мс, Wi-Fi 2–10 мс (оценка) | 5–30 КБ: USB 1–2 мс, Wi-Fi 3–15 мс (оценка) | — |
| 11 | Разбор, голос | <5 мс | <5 мс | <5 мс | — |
| 12 | TTS до первого звука | 150–180 мс | 150–180 мс | 150–180 мс | **замер пользователя** (Silero v5_6_ru, фраза ~4.4 с) ✅ |
| 13 | Аудиобуфер WASAPI | 10–30 мс | 10–30 мс | 10–30 мс | оценка из каталога |
| | **Итого (USB)** | **≈ 240–460 мс** | **≈ 225–375 мс** | **≈ 230–390 мс** | все суммы — оценки |
| | **Итого (Wi-Fi)** | **≈ 245–490 мс + выбросы** | **≈ 225–385 мс** | **≈ 235–405 мс** | |

**Выводы из таблицы:**

1. **B и C выигрывают у A примерно 20–80 мс** (оценка): нет кодирования, декодирования, показа и захвата окна, а по Wi-Fi нет пиков от больших I-кадров. Это заметно, но не радикально: **TTS (150–180 мс) и ожидание стабилизации (33–67 мс) вместе дают больше половины бюджета** во всех трёх вариантах.
2. **B и C почти равны.** C тратит несколько мс на кодирование и передачу картинки, зато OCR на ПК может оказаться чуть быстрее. Разница в пределах погрешности, пока нет замеров.
3. Самые большие резервы — **не в OCR**:
   - TTS: разбивать на первое предложение или даже на первые слова, попробовать Piper / sherpa-onnx и сравнить время до первого чанка;
   - 60 fps на камере: экономит ~17–33 мс на стабилизации и ~8–16 мс на экспозиции;
   - ослабить критерий «устоялось» до 1 кадра с проверкой по confidence OCR.
4. **Где B действительно сильнее A, помимо мс:**
   - кадр анализируется в **полном разрешении и без сжатия**: H.264 размывает края букв, а на тонком белом тексте с обводкой это бьёт по точности OCR (оценка, проверить);
   - нет зависимости от scrcpy, захвата окна и декодера;
   - по Wi-Fi уходят сотни байт вместо мегабит, поэтому эфир почти не влияет на задержку.
5. **Где B проигрывает:** скорость OCR на телефоне неизвестна до замера (хотя по оценке её хватает с запасом). Отлаживать модель и постобработку на телефоне неудобнее, чем в Python. Нужно отдельное Android-приложение (Kotlin, Gradle, NDK/ORT). Нагрев телефона.

---

## 4. Плюсы и минусы, риски

| | A: видео → ПК | B: OCR на телефоне | C: гибрид ROI |
|---|---|---|---|
| Задержка | базовая | лучше на ~20–80 мс (оценка) | почти как B |
| Jitter по Wi-Fi | высокий (поток видео) | минимальный | низкий |
| Качество входа для OCR | после H.264 | сырой кадр | сырой кадр, сжатие ROI контролируем (PNG без потерь) |
| Разработка на телефоне | ноль (scrcpy) | больше всего: CameraX + ORT/ncnn + сеть | средне: CameraX + OpenCV/Kotlin + сеть |
| Разработка на ПК | весь конвейер | только парсер, голос, TTS | OCR + парсер + TTS (уже спланировано) |
| Отладка | удобно, видно весь кадр | сложнее | удобно: ПК видит ROI, можно сохранять для датасета |
| Нагрев телефона | камера + кодер | камера + OCR (редко) | камера (меньше всего) |
| Зависимость от сторонних программ | scrcpy/DroidCam | нет | нет |

**Риски:**

1. **Модель eslav в Android-SDK PaddleOCR** может не завестись без правок (формат `inference.yml`, нормализация, CTC с пробелом в словаре) ⚠️. Если так, есть план Б: ncnn-форк MistAsh с уже встроенной cyrillic-моделью.
2. **Калибровка на телефоне:** 4 угла ТВ и ROI нужно задать на экране телефона или прислать кадр на ПК, разметить там и вернуть гомографию в телефон. Второй способ проще и позволяет оставить UI калибровки на ПК (OpenCV).
3. **Автоэкспозиция и фокус:** при смене сцены в фильме яркость кадра скачет, и маска «белого текста» может мигать. На телефоне можно **зафиксировать экспозицию, фокус и баланс белого** (CameraX `Camera2Interop` / `CaptureRequestOptions`: `CONTROL_AE_LOCK`, `CONTROL_AF_MODE_OFF` + `LENS_FOCUS_DISTANCE`). Это плюс B и C: через scrcpy такого контроля нет ⚠️ (в scrcpy есть только базовые параметры камеры).
4. **Нагрев за 2 часа**, особенно у Exynos-версии ⚠️. Нужно проверить заранее (см. раздел 7).
5. **Muар и rolling shutter** при съёмке ТВ одинаково мешают во всех архитектурах. Помогают выдержка, кратная частоте обновления ТВ, и лёгкое размытие.
6. Samsung может «усыпить» приложение, если экран погаснет. Для этого и нужны Activity с `keepScreenOn` и исключение из оптимизации батареи.

---

## 5. Подход к разработке

### 5.1 Стек приложения

| Вариант | Оценка |
|---|---|
| **Kotlin + CameraX + ONNX Runtime Android (или ncnn через JNI)** | **Рекомендую.** Официальный путь Google для камеры. Есть Kotlin-SDK PaddleOCR на ORT. OkHttp для WebSocket. Прямой доступ к Camera2-параметрам (фиксация экспозиции и фокуса), `ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST` ✅ ([CameraX analyze](https://developer.android.com/media/camera/camerax/analyze)). |
| Flutter (`camera` + `flutter_paddle_ocr` и т.п.) | Поток кадров идёт через platform channel. Тонкой настройки Camera2 нет, или она через плагины. Ради одного экрана без UI смысла нет. |
| React Native (VisionCamera + frame processors) | Frame processors быстрые (JSI), но OCR всё равно нужно писать нативно. Лишний слой. |
| Python на Android (Chaquopy, Kivy, BeeWare) | Chaquopy 17.2 (10.2026) даёт `numpy` и `opencv-python`, но **`onnxruntime` в его репозитории нет** ✅ (проверено по индексу chaquo.com). Камеру всё равно придётся брать из Kotlin. Годится только для порта Python-логики детектора смены, а это несколько десятков строк. Не рекомендую. |

### 5.2 Что можно взять за основу

- [PaddleOCR `deploy/ppocr-android`](https://github.com/PaddlePaddle/PaddleOCR/tree/main/deploy/ppocr-android): SDK-модуль `ppocr-sdk` (ORT + OpenCV, Kotlin, Apache-2.0) и бенчмарк `run_benchmark.sh`. **Брать SDK и подключать к своему CameraX-коду.**
- [nihui/ncnn-android-ppocrv5](https://github.com/nihui/ncnn-android-ppocrv5) и [MistAsh/ncnn-android-ppocrv5-ru-fuzzy](https://github.com/MistAsh/ncnn-android-ppocrv5-ru-fuzzy): живая камера + PP-OCRv5 + cyrillic. Быстро проверить «вообще работает ли» на своём ТВ: поставить APK nihui, а для кириллицы собрать форк MistAsh.
- [iFleey/PPOCRv5-Android](https://github.com/iFleey/PPOCRv5-Android): образец «CameraX `ImageAnalysis` → JNI → OCR» на Compose.
- [android/camera-samples](https://github.com/android/camera-samples): официальные примеры CameraX.

### 5.3 Объём работы (оценка)

- Гибрид C (CameraX + ROI + детектор смены + WebSocket, без OCR): 1–2 вечера для человека, знакомого с Android, или 3–5 вечеров при первом знакомстве с Kotlin и CameraX (оценка).
- Добавить OCR (B) поверх C: ещё 1–3 вечера. Основной риск — подстановка eslav в SDK.

---

## 6. Рекомендация и план PoC для телефонной части

**Рекомендация:** перенести на телефон захват, ROI и детектор смены и **сначала сделать гибрид C**. Он даёт почти весь выигрыш по задержке и стабильности, а OCR остаётся в уже спланированном Python-конвейере. **Затем добавить на телефоне OCR (B) как режим** и по метрикам решить, что оставить. Протокол с самого начала поддерживает оба типа сообщений (`roi` и `line`), поэтому ПК может даже сравнивать текст телефона со своим.

### Шаги PoC

0. **Быстрая разведка (полчаса):** поставить APK [nihui/ncnn-android-ppocrv5](https://github.com/nihui/ncnn-android-ppocrv5/releases/latest), навести на ТВ с субтитрами и посмотреть fps и время на кадр. Собрать форк MistAsh и проверить кириллицу на реальном субтитре. Выяснить SoC: `adb shell getprop ro.soc.model`.
1. **Каркас приложения:** Kotlin, minSdk 29, одна Activity: `keepScreenOn`, превью, CameraX `Preview` + `ImageAnalysis` (1920×1080 или 1280×720, `STRATEGY_KEEP_ONLY_LATEST`, YUV_420_888). Попробовать 60 fps через `Camera2Interop` (`CONTROL_AE_TARGET_FPS_RANGE`).
2. **Фиксация камеры:** кнопка «Lock». Она выставляет AE/AF lock (или ручной фокус по расстоянию) и AWB lock, чтобы яркость текста не плавала.
3. **Канал:** OkHttp WebSocket-клиент. Адрес `ws://127.0.0.1:8765` (после `adb reverse tcp:8765 tcp:8765`) или `ws://<IP ПК>:8765`. Автопереподключение, `ping/pong` и оценка смещения часов. На ПК — `websockets`-сервер, который пока просто печатает сообщения и задержки.
4. **Калибровка:** по команде с ПК телефон шлёт один полный кадр (JPEG). На ПК уже есть окно калибровки (OpenCV): 4 угла + ROI. ПК возвращает гомографию и ROI, телефон сохраняет их в `SharedPreferences`.
5. **ROI + маска + детектор смены на телефоне:** взять Y-плоскость, сделать `warpPerspective` только для ROI (OpenCV Android или opencv-mobile), порог по яркости, XOR-доля и dHash. Состояния EMPTY → CHANGING → SETTLED — это прямой порт `change_detector` из architecture.md. Время каждого этапа писать в лог.
6. **Режим C:** при SETTLED отправлять PNG ROI (в градациях серого, ~5–30 КБ) с метками времени. На ПК — RapidOCR eslav → парсер → Silero. **Замер glass-to-glass** секундомером на ТВ (как в `tools/glass_to_glass`) и сравнение с scrcpy.
7. **Режим B:** подключить `ppocr-sdk` (или только его rec-часть) с моделью `eslav_PP-OCRv5_mobile_rec_onnx`. Детектор выключен, строки режутся по горизонтальной проекции маски. Сравнить CPU EP (4 потока) и XNNPACK EP. Отправлять `type: "line"` с `ocr_ms` и `conf`.
8. **Двухчасовой прогон:** фильм целиком. Логировать `ThermalStatus`/`getThermalHeadroom`, температуру батареи (`BatteryManager.EXTRA_TEMPERATURE`), уровень заряда, p50/p95 задержек и число пропущенных или повторённых реплик.
9. **Решение:** если в B время `ocr_ms` p95 ≤ OCR на ПК и точность не хуже, основным режимом станет B, а C останется для отладки и сбора датасета. Если нет, основным будет C.

---

## 7. Что нужно проверить вручную

1. **Какой SoC в вашем S24** (`getprop ro.soc.model`): Exynos 2400 или SM8650. От этого зависят GPU-эксперименты и нагрев.
2. **Скорость PP-OCRv5 eslav rec на S24** (ORT CPU, ORT XNNPACK, ncnn CPU/Vulkan) на реальных строках субтитров. Публичных замеров для S24 нет. Единственный ориентир — 66 мс на 5 строк на SD855 из документации PaddleOCR.
3. **Работает ли eslav в официальном `ppocr-sdk`** без правок (чтение словаря из `inference.yml`, пробел в словаре, нормализация).
4. **Точность:** OCR сырого кадра на телефоне против кадра после H.264 на ПК, на одних и тех же субтитрах. Это главный, кроме мс, аргумент за B и C.
5. **Glass-to-glass по трём архитектурам**, одной методикой (секундомер на ТВ + метка в логе ПК при первом звуке или при получении текста).
6. **60 fps на CameraX** для S24 в `ImageAnalysis` при 1080p: поддерживается ли вместе с `Preview`.
7. **Фиксация экспозиции, фокуса и баланса белого** через `Camera2Interop` на Samsung: работает ли и не сбрасывается ли.
8. **WifiLock LOW_LATENCY на S24:** ping с ПК на телефон с локом и без, как в методике AOSP (`adb shell cmd wifi force-low-latency-mode enabled`). Есть ли у Samsung поддержка в драйвере (может быть выключена флагом `SET_LATENCY_MODE`).
9. **`adb reverse` 2 часа подряд:** стабильность соединения, не отключает ли Samsung отладку по USB и хватает ли питания от порта или хаба.
10. **Нагрев за 2 часа** при 30 и 60 fps, с зарядкой и без, Exynos или Snapdragon. Работает ли «Pause USB PD» для своего приложения, если добавить его в Game Launcher.
11. **Расхождение точности eslav** (81.6% на странице мультиязычных моделей против 85.8% в release notes): какую цифру считать верной. На выбор это не влияет, но в каталоге стоит уточнить.
12. **Галочка «не проверено»** у Exynos AI LiteCore, Xclipse 940 + LiteRT GPU / ncnn Vulkan и Galaxy AI API: для PoC не нужны, но если CPU не хватит, проверять придётся с них.

---

## Источники

- ML Kit Text Recognition v2, языки: https://developers.google.com/ml-kit/vision/text-recognition/v2/languages
- ML Kit GenAI (устройства, ограничения): https://developers.google.com/ml-kit/genai ; Prompt API: https://developers.google.com/ml-kit/genai/prompt/android ; Image Description: https://developers.google.com/ml-kit/genai/image-description/android ; скорость Gemini Nano: https://android-developers.googleblog.com/2025/08/the-latest-gemini-nano-with-on-device-ml-kit-genai-apis.html
- PaddleOCR Android (ORT): https://www.paddleocr.ai/v3.7.0/en/version3.x/inference_deployment/cross_platform/android_deployment.html , https://github.com/PaddlePaddle/PaddleOCR/tree/main/deploy/ppocr-android
- PaddleOCR Paddle Lite on-device: https://www.paddleocr.ai/v3.3.1/en/version3.x/deployment/on_device_deployment.html
- PP-OCRv5 мультиязычные модели: https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html ; ONNX eslav: https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx
- ncnn-демо: https://github.com/nihui/ncnn-android-ppocrv5 , https://github.com/MistAsh/ncnn-android-ppocrv5-ru-fuzzy ; LiteRT-демо: https://github.com/iFleey/PPOCRv5-Android
- RapidOcrAndroidOnnx: https://github.com/RapidAI/RapidOcrAndroidOnnx ; Tesseract4Android: https://github.com/adaptech-cz/Tesseract4Android ; paddleocr4android: https://github.com/equationl/paddleocr4android
- ONNX Runtime: XNNPACK EP https://onnxruntime.ai/docs/execution-providers/Xnnpack-ExecutionProvider.html , QNN EP https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html , NNAPI EP https://onnxruntime.ai/docs/execution-providers/NNAPI-ExecutionProvider.html ; NNAPI deprecated: https://developer.android.com/ndk/guides/neuralnetworks/migration-guide
- LiteRT NPU: https://developers.google.com/edge/litert/next/npu ; https://developers.googleblog.com/litert-the-universal-framework-for-on-device-ai/
- S24 SoC по регионам: https://www.androidauthority.com/samsung-galaxy-s24-snapdragon-vs-exynos-countries-3402659/ , https://www.gsmarena.com/samsung_galaxy_s24_and_s24_exynos_snapdragon_split_confirmed-news-61246.php ; Xclipse 940: https://wccftech.com/exynos-xclipse-940-slower-than-the-snapdragon-8-gen-3-adreno-750-in-opencl-vulkan-tests/
- CameraX ImageAnalysis: https://developer.android.com/media/camera/camerax/analyze
- Foreground service types: https://developer.android.com/develop/background-work/services/fgs/service-types
- WifiLock low latency: https://developer.android.com/reference/android/net/wifi/WifiManager#WIFI_MODE_FULL_LOW_LATENCY , https://source.android.com/docs/core/connect/wifi-low-latency
- Задержка камеры Android (glass-to-glass): https://www.inovex.de/de/?p=49907
- Samsung Pause USB PD: https://www.samsung.com/uk/support/apps-services/pause-usb-pd-power-delivery-charging-when-gaming-feature-on-your-galaxy-device ; жалобы на нагрев: https://eu.community.samsung.com/t5/galaxy-s24-series/samsung-s24-ultra-overheating-and-draining-battery-while-using/td-p/9278852
- Chaquopy: https://chaquo.com/chaquopy/ (индекс пакетов https://chaquo.com/pypi-13.1/)
