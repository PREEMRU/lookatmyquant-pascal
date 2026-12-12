# Qwen4-35B-A3B на GTX 1070

10 декабря 2026 года. Проверен LookAtMyQuant 0.6.2, исходный коммит `0abf32d8cfdf5a4c414297c353867d416ef0cd96`. [Репозиторий на проверенном коммите](https://github.com/ShinMegamiBoson/lookatmyquant/tree/0abf32d8cfdf5a4c414297c353867d416ef0cd96)

## Вывод

**Полная Qwen4-35B-A3B 5.3-13.5GB Compact работает на GTX 1070 в режиме `stock` после адаптации тайлов QSA под Pascal.** В первом тесте модель правильно ответила `391` на вопрос о произведении 17 × 23. В следующем запросе скорость продолжения составила **1,32 токена/с**. Pascal остаётся вне официальной матрицы поддержки Triton. [Документация Triton](https://github.com/triton-lang/triton#compatibility)

Издание сделано из весов 14.7GB. Для обоих автор приводит 88,59% на одном наборе из 263 задач и 0,0495 ната на токен по своему тесту расхождения. Полный локальный пакет проверен по SHA-256 всех 88 LFS-файлов на ревизии `3683acc6ca30273e7b4d240f5998d0dc89250ba3`. [Карточка 5.3-13.5GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-13.5GB)

## Патч Pascal

В одноэтапном и split QSA Attention на SM 6.x используется `BLOCK_N=16` и четыре warp. При `D=256` проверены плотный split, разреженный одноэтапный и разреженный split. Строки K/V распределяются по неперекрывающимся программам, а финальное ядро объединяет частичные суммы online softmax в FP32. Разбиение меняется, маски и формулы сохраняются.

| BLOCK_N | BF16 | Q8 |
|---|---:|---:|
| 32 | 48 KiB, запустился | 80 KiB, превышает лимит |
| 16 | 32 KiB, запустился | 48 KiB, запустился |
| 8 | Triton требует размер редукции dot от 16 | Та же ошибка компиляции |

При тайле 16 максимальная абсолютная ошибка по FP32-выходу против эталона float64 составила до 1,7×10⁻⁷ на BF16 и до 8,3×10⁻⁷ на Q8. Два warp также проверены при тайле 16. На проверенных сценариях четыре warp быстрее. Для отдельного ядра ранжирования QSA размер группы на Pascal уменьшен со 128 до 16. На более новых архитектурах сохранены прежние тайлы 32/64 для внимания и 128 для ранжирования. Современная видеокарта в этом прогоне недоступна.

Коммит патча — `8e0fca7aebb189be18eaca2f453b0078320bc047`. Совместный запуск `runtime_cuda/tests/test_qwen4_triton.py` и `tests/test_qwen4_runtime.py` на GTX 1070 дал **56 passed, 16 skipped, 210 subtests passed**. В набор вошли dense/sparse QSA с BF16, Q8 и Q4, индексация, CUDA Graph replay, staging/UVA, DeltaNet и проверки длинного контекста на тестовом чекпойнте. Полная модель проверена на коротких запросах. Штатный CLI с `--global-kv q8_0` также выдал `391` и завершился с кодом 0. Полный текстовый прогон с контекстом свыше 2 048 токенов не проводился.

## Совместимость окружения

| Компонент | Проверка |
|---|---|
| Ubuntu и оборудование | Ubuntu 26.04.1 LTS, Ryzen 5 2600 с AVX2/FMA, GTX 1070 `(6,1)`, 8 192 MiB VRAM, около 7,7 GiB свободной VRAM при запуске эксперимента. Доступно около 10 GiB RAM. Swap 4 GiB. Свободно 224 GiB на NVMe до эксперимента. |
| Python | Проект объявляет `>=3.10`. Проверен системный CPython 3.14.4 в `work/.venv`. |
| Зависимости проекта | CUDA-extra фиксирует `torch==2.14.0`, `transformers==5.16.1`, `safetensors==0.8.0`. Для этого PyTorch на Linux x86-64 с CUDA подтягивается Triton 3.8.0. |
| PyTorch | Для Pascal выбран официальный wheel `2.14.0+cu126`. Сборка `cu126` последнего подходящего релиза важна, поскольку новые официальные сборки CUDA 13.x не содержат Pascal. |
| CUDA | Драйвер 580.196.07 сообщает API CUDA 13.0 и запускает проверенные бинарники CUDA 12. Драйвер, версия CUDA в wheel и системный Toolkit — три разных компонента. Wheel содержит необходимые runtime-библиотеки. Локальный `nvcc 12.4.131` использован только для собственного ядра с `-arch=sm_61 -ccbin /usr/bin/g++-13`. |
| Triton | Официальная граница для NVIDIA — SM 8.0. Triton 3.8.0 запускал ядра Qwen4 на Pascal. Патч уменьшает тайлы QSA, которые при исходных настройках превышали лимит shared memory. |
| Другие пути | Native PTX из CUDA README предназначен для Inkling. Turbo4 CUDA обслуживает другой формат и модель. CPU-ветка Qwen4 реализована через PyTorch и NumPy. |

[Точные зависимости проекта](https://github.com/ShinMegamiBoson/lookatmyquant/blob/0abf32d8cfdf5a4c414297c353867d416ef0cd96/pyproject.toml) · [Политика сборок PyTorch для Pascal](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432) · [CUDA 13 и старые GPU](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers) · [CUDA README проекта](https://github.com/ShinMegamiBoson/lookatmyquant/blob/0abf32d8cfdf5a4c414297c353867d416ef0cd96/runtime_cuda/README.md)

## Реальные тесты

| Тест на этом ПК | Результат |
|---|---|
| PyTorch 2.14.0+cu126 | GPU найден, фактическое исполнение на GTX 1070. Wheel содержит SM 6.0, совместимый с 6.1. |
| FP32, FP16, BF16 | Сложение совпало с CPU-эталоном в соответствующем dtype. GEMM 1 024 × 1 024 прошла проверки допусков для всех трёх форматов. Среднее время в одном коротком прогоне — 0,601 / 0,508 / 0,940 мс. PyTorch сообщает `BF16 native=False`, `including_emulation=True`. BF16 SDPA и depthwise conv1d также прошли. |
| Копирование RAM → VRAM | 12,84 GB/s для 2 MiB и 13,13 GB/s для 128 MiB из закреплённой памяти. |
| Triton и штатный CUDA Qwen4 | Сложение, прямой запуск тестовых `tl.dot` для FP32, FP16 и BF16, штатный BF16 RMSNorm на ширине до 2 048, DeltaNet prefill в размере модели. |
| Реальные веса 3.5-10.6GB | Все десять упакованных линейных проекций слоя 0 проверены на CUDA при T=1 и T=8. Штатная QKV 8 192 × 2 048 прошла сравнение с CPU, 1,11 мс при T=1 и 10,94 мс при T=8. |
| Штатная генерация CLI | CPU и GTX 1070 дали одинаковые восемь greedy-токенов на синтетической split-модели. Это проверка маршрута CLI, стриминга экспертов и генерации. CPU-набор проекта дал 22 passed, 17 skipped и 61 прошедший subtest. |
| Длинный контекст QSA до патча | Три варианта штатного теста индексации упали с `OutOfResources`. Требуется 65 536–73 728 байт shared memory, GTX 1070 даёт 49 152 байта на блок. Отдельная проверка native PTX для Inkling провалилась с `CUDA_ERROR_INVALID_PTX`. Этот PTX объявляет `.target sm_80`. |
| Штатный альтернативный FWHT | С локальными Ninja, GCC 13 и Toolkit 12.4 скомпилировался и прошёл сравнение с CPU на ширинах 2 048, 4 096 и 8 192. Работает и Triton-вариант. |
| Пробное CUDA C++ ядро Pascal | Для реального выходного слоя 248 320 × 2 048 максимальное расхождение с CPU по квантованным бакетам около 6,4×10⁻⁸. 27,76 мс на проекцию с резидентными весами и предварительной ротацией. CPU с порциями по 1 024 строки занял 8,54 с. Гибридный тест с CPU-декодером и GPU-выходным слоем воспроизвёл те же 12 токенов, что CPU. |

## Какие издания помещаются

Размеры на SSD посчитаны по файлам Hugging Face на закреплённых ревизиях. GB в карточках — десятичные. Пиковое потребление Python на этом ПК может быть выше опубликованного бюджета, в особенности из-за временной распаковки весов в CPU-ветке.

| Издание | На SSD | Применимость на этом ПК |
|---|---:|---|
| [3.5-10.6GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB) | 18,56 GB | Примерно 2,90 GB резидентных упакованных весов по манифесту. Первый кандидат для CPU и порта Pascal с коротким контекстом. |
| [5.3-13.5GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-13.5GB) | 21,88 GB | Примерно 4,78 GB резидентных упакованных весов. Запаса VRAM должно хватить для адаптированных ядер и короткого контекста, а CPU-ветке с 10 GiB доступной RAM понадобится ограничить временную распаковку. |
| [11.4GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.4GB) | 18,45 GB | Полный pack, около 11,35 GB резидентных весов. Превышает доступную память отдельно на GPU и отдельно в RAM. Практичный путь — split 3.5-10.6GB со `stock` или собственное размещение тензоров. |
| [14.7GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB) | 21,69 GB | Полный pack, около 14,60 GB резидентных весов. Практичный путь — 5.3-13.5GB со `stock`. |

В актуальном README также указаны более свежие Compact-издания [3.5-17.1GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB) за 19,93 GB на SSD и [5.3-17.5GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB) за 22,09 GB. У них иные веса, форматы и режимы роутера. Результаты для 3.5-10.6GB относятся только к этой ревизии. FullTable увеличивает объём таблицы PLE с 6,88 до 40,96 GB. [Таблица изданий и режимов](https://github.com/ShinMegamiBoson/lookatmyquant/blob/0abf32d8cfdf5a4c414297c353867d416ef0cd96/README.md#published-models)

## RAM, VRAM, SSD и скорость

- В split-пакете CUDA загружает горячие веса на один `device`. CPU держит метаданные, часть весов и LRU холодных экспертов на 256 MiB по умолчанию. При выборе холодного эксперта движок читает его через `os.pread` и передаёт нужные тензоры на GPU. Обычный файловый кэш Linux может обслужить повторное чтение из RAM. Таблица PLE тоже читается по запросу. `--ple-ram-mb` выделяет RAM под её горячие области. `host_q8` выносит KV-кэш, произвольного распределения резидентных весов по CPU и GPU в Qwen4 нет. [Загрузчик модели](https://github.com/ShinMegamiBoson/lookatmyquant/blob/0abf32d8cfdf5a4c414297c353867d416ef0cd96/runtime_cuda/qwen4/model.py) · [Чтение с диска](https://github.com/ShinMegamiBoson/lookatmyquant/blob/0abf32d8cfdf5a4c414297c353867d416ef0cd96/runtime_cuda/qwen4/codec.py)
- При 1 024 токенах сам BF16 KV с индексом занимает около 21 MiB по формуле проекта, при 4 096 — около 82,5 MiB. Состояние DeltaNet, рабочие тензоры, CUDA-аллокатор и графы расходуют дополнительную память. Пиковые 3,5/5,3 GB в карточках задают ориентир для рабочего набора, полный пик RAM/VRAM на этом ПК не измерен. CPU-реализация разворачивает выходные бакеты в FP32. Один бакет 117 215 × 2 048 содержит 240 млн значений. Один промежуточный буфер `int64` такого размера занимает около 1,79 GiB, а одновременно могут жить несколько буферов. Порционное декодирование снижает этот риск. [Политика KV](https://github.com/ShinMegamiBoson/lookatmyquant/blob/0abf32d8cfdf5a4c414297c353867d416ef0cd96/runtime_cuda/README.md#qwen4-35b-a3b-long-context) · [Декодирование форматов](https://github.com/ShinMegamiBoson/lookatmyquant/blob/0abf32d8cfdf5a4c414297c353867d416ef0cd96/runtime_cuda/inkling/formats.py)
- В тесте чтения файла выходной проекции с NVMe `O_DIRECT` дал около 1,56 GB/s последовательно, 1,75 GB/s случайными запросами по 1 MiB с глубиной очереди 1 и 0,049 GB/s запросами по 4 KiB (83 мкс на запрос). Из тёплого файлового кэша чтение блоками 1 MiB дало 13,26 GB/s. Это короткий тест на одном файле, а не трасса генерации.
- Для 3.5-10.6GB авторы приводят 59,3 MB холодных чтений на токен в `fast`. Их коэффициент 2,4× даёт примерно 142 MB/токен в `stock`. При измеренном локальном чтении 1,75 GB/s одна только доставка 142 MB заняла бы около 81 мс на токен при холодном кэше и запросах по 1 MiB. Частые мелкие запросы, вычисления и синхронизации меняют результат. После загрузки весов обычная генерация создаёт в основном чтение. Swap при нехватке RAM добавит запись и задержки. [Измерения автора для 3.5-10.6GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB)

Полная 5.3-13.5GB Compact, `stock`, BF16 KV, размер чанка prefill 16:

| Показатель | Измерение |
|---|---:|
| Загрузка модели | 7,27 с |
| Первый токен первого запроса / следующего запроса | 24,63 / 15,85 с |
| Генерация после первого токена | 1,32 токена/с во втором запросе, 23 интервала между 24 токенами |
| Пик RAM процесса по RSS | 6 213 MiB (6,07 GiB) |
| Пик VRAM по PyTorch | 5 021 MiB выделено (4,90 GiB), 5 318 MiB зарезервировано (5,19 GiB) |
| Использование VRAM всей системой в конце замера | 5 838 MiB, включая другие процессы |
| Чтение второго запроса | 12,37 GB прочитано приложением из файлов холодных экспертов, 3,11 GB фактического чтения накопителя по `/proc/self/io` за prefill и decode |
| Swap процесса в конце второго запроса | 653 MiB |

Значения зависят от файлового кэша, длины запроса и нагрузки компьютера. Тест использовал имеющиеся веса в режиме `stock`. [Карточка модели и результаты автора](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-13.5GB)

## Путь адаптации Pascal

1. Патч QSA оставляет данные в BF16 или выбранном формате KV. Полный запуск зафиксирован с BF16 KV. Размеры тайлов ограничены только для Pascal.
2. Для ускорения сохранить кодовые слова, LUT, масштабы и ротации исходных весов, роутер `stock` и BF16 на границах операций. Декодировать блоки непосредственно в CUDA GEMV с накоплением FP32. Пробное ядро сохраняет квантование, а порядок суммирования меняет округление в пределах измеренной погрешности.
3. Хранить горячую часть выбранного split в VRAM, кешировать востребованных холодных экспертов в пределах свободной RAM и держать хвост и PLE на SSD. В перспективе проверить VRAM-кэш холодных экспертов, закреплённые буферы для передачи и пакетную обработку экспертов.
4. У llama.cpp есть поддержка `qwen4_moe` с собственными GGUF. Это отдельные кванты, требующие отдельной проверки памяти и поддержки Pascal выбранной сборкой. [Изменение в llama.cpp](https://github.com/ggml-org/llama.cpp/pull/33626) · [GGUF от ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)

## Воспроизведение

Команды выполняются из папки этого чата. Окружение и его кэш уже находятся в `work`.

```bash
export UV_CACHE_DIR="$PWD/work/uv-cache"
export TRITON_CACHE_DIR="$PWD/work/triton-cache"
export HF_HOME="$PWD/work/hf-cache"
export PYTHONPATH="$PWD/work/lookatmyquant"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export PATH="$PWD/work/ninja-tools/bin:$PATH"
export PYTHONPATH="$PWD/work/ninja-tools:$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$PWD/work/torch-extensions"
export CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 TORCH_CUDA_ARCH_LIST=6.1 MAX_JOBS=1

# Для нового окружения с тем же checkout
uv venv --python /usr/bin/python3.14 work/.venv
uv pip install --python work/.venv/bin/python \
  --index https://download.pytorch.org/whl/cu126 'torch==2.14.0+cu126'
uv pip install --python work/.venv/bin/python -e './work/lookatmyquant[cuda]' pytest
uv pip check --python work/.venv/bin/python

work/.venv/bin/python work/probe_gpu.py
work/.venv/bin/python work/probe_gpu.py triton
work/.venv/bin/python work/probe_gpu.py lamq
nvcc -ccbin /usr/bin/g++-13 -arch=sm_61 -O3 -Xcompiler=-fPIC -shared \
  --cudart static -o work/pascal_rtr.so work/pascal_rtr.cu
work/.venv/bin/python work/probe_slice.py
work/.venv/bin/python work/probe_hybrid.py
CUDA_VISIBLE_DEVICES='' work/.venv/bin/python work/probe_cli.py
```

Первая проверка после полной загрузки:

```bash
HF_HUB_OFFLINE=1 /usr/bin/time -v work/.venv/bin/lamq generate \
  work/models/qwen4-5.3-13.5gb --device cuda --router-mode stock \
  --global-kv bf16 --prefill-chunk 16 --max-tokens 8 --stats \
  -p 'Сколько будет 17 × 23? Ответь одним числом.'
```

Для CPU-доступа можно добавить `CUDA_VISIBLE_DEVICES=''` перед той же командой. Этот fallback проверен на мини-модели. Пиковое потребление памяти и запуск полного пакета на CPU остаются непроверенными. Для проверки полной генерации и съёма метрик подготовлен `work/bench_qwen4.py`.

Все зависимости установлены в `work/.venv`. Драйвер, Toolkit и модели Ollama не изменялись. `sudo` не использовался. При адаптации использованы уже имевшиеся файлы модели. Скачивание и установка зависимостей не запускались.
