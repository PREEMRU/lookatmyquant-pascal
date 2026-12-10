# Базовые замеры Qwen4 Compact на Pascal

10 декабря 2026 года. Runtime `8e0fca7`; локальный pack `5.3-13.5GB Compact`, ревизия `3683acc6ca30273e7b4d240f5998d0dc89250ba3`. Ubuntu 26.04.1 LTS, Ryzen 5 2600 (6C/12T), GTX 1070 (SM 6.1, 15 SM, 8 GiB), драйвер 580.196.07, Toolkit 12.4, Python 3.14.4, PyTorch 2.14.0+cu126, Triton 3.8.0. Существующий native FWHT через Ninja и g++-13. Паскаль использует профиль RTX A4500 как cross-architecture guess по `python -m runtime_cuda.inkling.tuning`. Новый профиль для Pascal в этой работе не устанавливался.

## Повторяемый прогон

Из корня репозитория, после проверки наличия локальных файлов.

```bash
export HF_HUB_OFFLINE=1 HF_HOME="$(realpath ../hf-cache)"
export TRITON_CACHE_DIR="$(realpath ../triton-cache)" TORCH_EXTENSIONS_DIR="$(realpath ../torch-extensions)"
export PATH="$(realpath ../ninja-tools/bin):$PATH"
export PYTHONPATH="$(realpath ../ninja-tools):$PWD:$PYTHONPATH"
export CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 TORCH_CUDA_ARCH_LIST=6.1 MAX_JOBS=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
MODEL=../models/qwen4-5.3-13.5gb
test -r "$MODEL/manifest.json" && test -r "$MODEL/ple_ngram.bin" || exit 1
../.venv/bin/python -c 'import torch,triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_capability())'
../.venv/bin/python /tmp/lamq-profile-full.py "$MODEL" --tokens 24
```

Сохранить скрипт из приложения под именем `/tmp/lamq-profile-full.py`. Быстрый CLI smoke может использовать `../.venv/bin/lamq generate "$MODEL" --device cuda --router-mode stock --global-kv bf16 --temp 0 --prefill-chunk 16 --max-tokens 24 --stats -p 'Перечисли десять крупнейших планет и спутников Солнечной системы. Напиши пронумерованный список на русском.'`. Новый процесс даёт иное состояние кешей и файловой системы, поэтому для сравнения использовать прогрев и повторы из скрипта. Загрузки отключены.

Метод: batch=1, без drafter, без prefix cache, чат-шаблон с `thinking=False`, max 24 токена, prefill chunk=16. Один прогрев вопросом 17×23 (получено 391), затем три одинаковых запроса в одном устройстве/процессе. Wall TTFT считается после tokenization и загрузки модели, до первого выданного токена. Decode — 23 межтокенных интервала без TTFT. P95 ниже использует порядковую статистику с индексом floor(.95×(n−1)); не сравнивать со статистикой иной интерполяции. Ручной drop page cache не проводился. `read_bytes` учитывает фактическое чтение всего процесса за запрос, `pread_mb` только logical bytes запрошенных cold expert records, miss в CPU-кеше может попасть в page cache. VM/VRAM статистика снималась фазами; `VmHWM` — high water mark по `/proc`, torch peak — allocator данного процесса, `nvidia-smi` включает рабочий стол. MB/GB десятичные; MiB/GiB двоичные.

| Повтор | TTFT, с | Decode, токены/с | P50/P95, мс | Host peak RSS, MiB | Torch peak alloc/reserved, MiB | Expert pread / storage read, GB |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 16,33 | 1,366 | 728 / 776 | 6 346 | 5 021 / 5 318 | 12,37 / 4,01 |
| 2 | 15,82 | 1,349 | 737 / 772 | 6 346 | 5 021 / 5 318 | 12,37 / 3,79 |
| 3 | 16,06 | 1,357 | 745 / 771 | 6 344 | 5 021 / 5 318 | 12,37 / 3,82 |

Медиана повторов 1,357 токена/с и TTFT 16,06 с. Загрузка 6,02 с, RSS после загрузки ~5 581 MiB; swap процесса 0 MiB в повторениях. Все три SHA-256 по Python `json.dumps(token_ids)` совпали: `1da288ba83a4e4aae6b11bac25a6aac5dc478e368de5ff8414e8f990352abd50`. Первоначальный отдельный замер после Pascal-патча был 1,324 токена/с и TTFT 15,85 с; его не смешивали с повторениями.

## Профилирование полного рабочего пути

8 интервалов decode, Nsight CLI захватил CUDA/NVTX/OSRT и создал `nsys.qdstrm`, но локальная версия 2023.4 не смогла преобразовать QDSTRM в report, поэтому этот файл не используется для GPU метрик. CPU sampling через perf запрещён текущими правами. Получен настоящий отдельный cProfile на этих восьми интервалах, с трассой обращения к экспертам. Используется диагностика Kineto ниже. Профилируемый wall (8,12 с, 0,985 токена/с) из-за overhead не входит в итоговый baseline.

| Срез Python-профиля | За 8 токенов | На токен | Значение |
|---|---:|---:|---|
| `PackedQwen4MoE.__call__` | 6,575 с | 822 мс | Включает dispatch, вложенные вычисления GPU и блокировки. |
| `_run_one_expert` | 5,150 с, 2 560 вызовов | 644 мс, 320 вызовов | Вложено в строку выше. |
| `Tensor.to` | 1,441 с, 32 113 | 180 мс, 4 014 | Включает ожидание ранее запущенного GPU; часть вызовов меняет dtype или no-op. |
| `ColdExpertBlobStore.get_expert_raw` | 1,155 с, 1 915 | 144 мс, 239 | Содержит чтение, разбивку и копирование. |
| `posix.pread` | 0,78 с | 97 мс | Включает PLE и источники кроме store; вложено в CPU путь. |
| `packed_gemv` / `rht` | 5 120 / 9 328 вызовов | 640 / 1 166 | Это host-учёт вызовов, измеренное kernel time ниже. |
| QSA + full attention wrapper | 0,270 с | 34 мс | 80 слоёв на 8 токенов. Оптимизация QSA на этом контексте вторична относительно MoE. |

Не суммировать эти строки: они вложены и включают ожидания. Оценивать оптимизацию DMA только по сравнительным трассам memcpy/replay. `Tensor.to` нельзя целиком считать PCIe bandwidth.

**Kineto/CUPTI GPU trace**, следующий отдельный полный прогон, 3 интервала после первого токена. По событиям `kernel`, `gpu_memcpy`, `gpu_memset` объединение интервалов занятости GPU — 850,56 мс, окно от первого до последнего GPU события — 2 553,97 мс. Это ~284 мс GPU busy/токен и ~33% заполнения GPU в инструментированном окне. Общий wall этих 3 межтокенных интервалов 2,577 с (с overhead Kineto). На чистые результаты эти цифры не масштабировались автоматически.

| Активность | За 3 токена | На токен |
|---|---:|---:|
| DenseStage GEMV | 477,50 мс, 498 запусков | 159,17 мс, 166 |
| Packed GEMV | 218,84 мс, 1 920 запусков | 72,95 мс, 640 |
| Прочие GPU kernels | 83,45 мс | 27,82 мс |
| H2D pageable | 70,61 мс, 6 899 передач, 885,42 MB | 23,54 мс, 2 300 передач, 295,14 MB |
| GPU D2H pageable | 0,13 мс, 123 передачи, 7 704 B | ≈41 передача/токен; на host существенно ожидание, не DMA |
| CUDA API stream synchronize / launch | 199,24 / 183,88 мс суммарно | 66,41 / 61,29 мс host API; с GPU временем не складывать |

Крупнейшая DenseStage геометрия по времени — grid (1,768,1), 78 вызовов, 183,05 мс за 3 токена, 108 регистров на thread. Grid (1,128,1), 213 вызовов, 95,39 мс. Самая широкая (1,13470,1), 3 вызова, 73,28 мс. Группировка по grid используется для выбора форм тюнинга, атрибуцию к модулю подтверждать отдельной NVTX разметкой. По измеренному kernel mix даже идеальное устранение всех пауз даёт около 3,5 токена/с в этом инструментированном срезе. Чтобы приблизиться к 5, нужно уменьшить и само GPU busy. CPU времена CUDA API частично перекрываются между собой и с GPU и не измеряют «чистое ожидание SSD».

## Изолированные эксперименты

### Эксперты и кеш

A/B/A 256 → 1024 → 256 MiB на полном экземпляре. Между прогонами очищался только CPU LRU данного процесса, Linux page cache сохранялся. Изменён лимит существующего `ColdExpertBlobStore` в harness. Результат ограничен одним anchor prompt; token hash `ecbce7a54f0b01624a436d4110c49778402ee7b091d7e80a1db07cbb59fa9428` совпал.

| Host LRU | Decode tok/s | TTFT, с | Decode bytes/cold step, MB | Физические чтения за запрос, GB |
|---|---:|---:|---:|---:|
| 256 MiB | 1,433 | 14,51 | 293,3 | 1,83 |
| 1024 MiB | 1,592 | 15,11 | 65,0 | 1,95 |
| 256 MiB | 1,441 | 14,78 | 293,3 | 1,92 |

Около 11% relative decode, около 785 MiB дополнительного peak RSS, без заметного сокращения физических reads за весь запрос в этой серии. Хиты CPU всё равно переносятся в VRAM. Decode на anchor — 241,7 cold экспертов/токен, 298,6 MB доступов из примеров. Код и сезоны — 318,2 / 325,4 MB и 255,8 / 261,9 cold access на токен. Хеши для 20 токенов соответственно `36e9f188b3e9b710798e312c03bff892769b3a1c45cb218c27f4f38a3f6701dc` и `895556b77e240ea922d3ea52c8f23a50cfd4897056d7b2520f406d3b43906e0d`. Среднее time in store 108, 182, 171 мс/токен на трёх prompt traces при 256 MiB. Внутренние метрики Python слегка возмущают wall.

Trace replay учитывает bytes записей, прогрев prefill и только decode в знаменателе. Global byte-LRU hit 58,9–61,6% при 512 MiB, 72,7–78,2% при 1024 MiB, 82,7–84,0% при 1536 MiB; 256 MiB даёт 0–2,7%. Second-reference при 512 MiB даёт 59,8–65,0%, при 1024 MiB 74,4–78,0%; per-layer равный бюджет при 512 MiB даёт 58–61%. Статическая таблица 512 MiB, обученная на двух других запросах, даёт лишь 39,4–51,2%. Replay не запускал GPU cache и не учитывал allocator overhead, I/O overlap и рост KV. Максимум raw слоя 11,72 MB среди этих трасс, отсюда стартовые 16 MiB slots и проверка переполнения. При grouping соседних истинных токенов объединение `(layer, expert)` снижало суммарный payload на 25–27% для 2, на 37–38% для 3, на 42–46% для 4. Это нижняя граница повторного чтения для k верно предложенных токенов, не измерение acceptance.

### Staging, I/O и GPU projections

- Шесть независимых реальных записей в слое 0, 7 379 584 bytes, 42 части. Median 50 измерений. Pageable transfer по частям 1,931 мс против одного pinned upload 0,591 мс. Полный page-cache путь `pread + parse/copy + blocking H2D` 2,882 мс против `preadv → pinned + copy stream + fence` 1,442 мс. Проверка всех GPU bytes с исходным файлом. Масштаб порядка 58 мс на 40 аналогичных пакетов, только этап транспорта; полная модель не менялась.
- O_DIRECT на 200 действительных expert extents (251,2 MB, детерминированное перемешивание, выравнивание размера), median trios: QD1 1,594, QD2 2,097, QD4 2,110, QD8 2,111 GB/s. QD2 — начальный кандидат для реального чтения. Тест bypass page cache верхнеуровнево, storage path в модели пока buffered.
- Восемь реальных expert projections GU: eager 1,148 / grouped 0,944 / graph eager 1,136 мс, максимум ошибки 1,43e−6. DN mixed RTR4/RTR3: 0,731 / 0,437 / 0,735 мс, ошибка 3,58e−7. Статические веса и activations уже в VRAM, в прямом тесте не включены RHT, topology routing или SwiGLU. Группировка улучшает локальный GPU test на 18–40%; один graph поверх старой последовательности практически ничего не дал. Отличать экономию группового GEMV порядка 20 мс на 40 аналогичных слоях от общей цели снизить 640 launches, RHT, dispatch и ожидания.
- Отдельный sweep настоящего vocabulary head 5.3GB, T=1, случайный BF16 вход, полные logits. Default (M16,C32,W2,S3) 27,273 мс. M8/C16/W4/S1 35,569 мс; M16/C16/W4/S1 29,662; M16/C32/W4/S1 28,958; M32/C16/W4/S1 25,766 мс. Argmax совпал, максимум абсолютного отклонения 1,43e−6. Лучший локальный выигрыш 5,5%. Это скрининг головы, аргумент тюнить геометрии по типу и форме, а не глобально переключать все DenseStage на M32.
- Пропускная способность micro: resident CUDA copy read+write 187,29 GB/s (128 MiB source и destination), CPU 3-array scaled add 13,13 GB/s с 6 threads в данном PyTorch тесте. Это эффективные цифры узких операций, не пиковая DRAM на всех инструкциях.

## Тесты реализации и правила сравнения

1. Reproduce `391` на том же checkpoint. Для скорости три вышеуказанных prompt-прогона, меняя только один флаг, три повтора каждого, один прогрев. На shortlist использовать не меньше 24 output tokens, затем минимум 64 на расширенном корпусе. Учитывать ранний EOS. Перемешивать A/B, по возможности fresh process и отдельно steady reuse. Не перезаписывать первичные логи.
2. Требовать одинаковые top-k indices/weights и все greedy IDs для точных преобразований. Численную диагностику делать на фиксированных входах для отладки: сохранить порядок сложения, FP32 accumulator, BF16 rounding; при малой разнице сравнивать реальные margins вокруг top-1/top-k, rollback и дальнейший decode. Смена хотя бы одного контрольного токена запрещает включение по умолчанию до анализа.
3. `../.venv/bin/python -m pytest -q runtime_cuda/tests/test_qwen4_triton.py tests/test_qwen4_runtime.py`. На `8e0fca7` 56 passed, 16 skipped, 210 subtests passed. Long-context oracle и CUDA-graph tests сохранены. Добавить реальный checkpoint B1/T1 и вариант fallback с T>1 для каждой новой ветки. Современная GPU в локальном стенде отсутствует.
4. Ограничения на merge: PyTorch allocator peak измерять вместе с NVML headroom и swap; ≥1 GiB VRAM свободно после worst prefill и graph allocations, в A/B не возникает постоянный swap экспертов, TTFT и p95 не регрессируют вне отдельных оговорённых ворот. Speedup на одном тестовом prompt не означает остальные.

В рабочей папке вне Git сохранены исходные результаты и отдельные probes в `../optimization-profile/`: `baseline.log`, `cache.log`, `*.trace.json`, `decode.pstats`, `profile.log`, `staging.log`, `expert-graph.log`, `io.log`, `tuning.log`, `torchprof.log`, `cuda-decode.json`, `head-tuning.log` и скрипты. Из внешней папки чата полное окружение поднимается через `source work/optimization-profile/env.sh`, затем `work/.venv/bin/python work/optimization-profile/<script>.py work/models/qwen4-5.3-13.5gb`. `analyze_routes.py` принимает trace-файлы рядом с собой. Для cProfile `python -m pstats ../optimization-profile/decode.pstats` и `sort cumulative`. Не импортировать тяжёлые профили в Git. Запуск Python из приложения ниже воспроизводит базу даже при переносе docs, если установлен подходящий runtime.

## Приложение. Минимальный harness полного прогона

```python
from argparse import ArgumentParser
from collections import Counter
import cProfile
import hashlib
import json
from pathlib import Path
import pstats
import statistics
import subprocess
import time

import torch
from runtime_cuda import eos_ids, open_model, stream_tokens
from runtime_mlx.runtime import encode_prompt

def process_io():
    with open("/proc/self/io") as status:
        return {key: int(value) for key, value in (line.split(":") for line in status)}


def gpu_mib():
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(info.splitlines()[0])


def process_memory():
    with open("/proc/self/status") as status:
        rows = (line.split(":") for line in status if line.startswith(("VmRSS:", "VmHWM:", "VmSwap:")))
        host = {key + "_mib": int(value.strip().split()[0]) / 1024 for key, value in rows}
    return host | {
        "torch_gpu_allocated_mib": torch.cuda.memory_allocated() / 2**20,
        "torch_gpu_reserved_mib": torch.cuda.memory_reserved() / 2**20,
        "torch_gpu_max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "torch_gpu_max_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "gpu_total_system_used_mib": gpu_mib(),
    }


PROMPTS = [
 "Перечисли десять крупнейших планет и спутников Солнечной системы. Напиши пронумерованный список на русском.",
 "Напиши на Python функцию, которая объединяет пересекающиеся интервалы. Дай код и два примера.",
 "Объясни по-русски небольшими абзацами, почему сменяются времена года и почему расстояние до Солнца не является основной причиной.",
]

def emit(data):
    print(json.dumps(data, ensure_ascii=False), flush=True)

def main():
    parser = ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--variant", choices=("baseline","profile","cache","torchprof"), default="baseline")
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--trace-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    args.trace_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    t0 = time.perf_counter()
    with open_model(args.checkpoint, device="cuda", router_mode="stock", global_kv="bf16") as (loaded, tokenizer):
        torch.cuda.synchronize()
        emit({"phase":"load","s":time.perf_counter()-t0,**process_memory()})
        store = loaded.target.cold_store
        eos = eos_ids(loaded, tokenizer)
        def run(label, prompt, n, instrument=False):
            ids = encode_prompt(tokenizer, prompt, thinking=False)
            proc0 = process_io()
            cold0 = (store.hits, store.misses, store.bytes_read)
            expert_events = []
            clocks, tokens = [], []
            original = store.get_expert_raw
            def wrapped(li,e):
                entry = store._index[li][e]
                had = (li,e) in store._cache
                start = time.perf_counter_ns()
                result = original(li,e)
                expert_events.append((len(tokens),li,e,entry["nbytes"],sum(p["nbytes"] for p in entry["parts"]),had,time.perf_counter_ns()-start))
                return result
            if instrument:
                store.get_expert_raw = wrapped
            stats = {}
            torch.cuda.reset_peak_memory_stats()
            trace = args.variant == "profile" and instrument
            if trace:
                torch.cuda.cudart().cudaProfilerStart()
            prof = cProfile.Profile() if trace else None
            device_profiler = None
            try:
                iterator = stream_tokens(loaded, ids, max_tokens=n, eos_ids=eos, temperature=0., prefill_chunk=16, stats_out=stats)
                start = time.perf_counter()
                for step in range(n):
                    if args.variant == "torchprof" and instrument and step == 1:
                        device_profiler = torch.profiler.profile(
                            activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
                        device_profiler.start()
                    if trace:
                        torch.cuda.nvtx.range_push("prefill" if step==0 else f"decode-{step}")
                    try:
                        if prof and step:
                            prof.enable()
                        token = next(iterator)
                    except StopIteration:
                        break
                    finally:
                        if prof:
                            prof.disable()
                        if trace:
                            torch.cuda.nvtx.range_pop()
                    clocks.append(time.perf_counter())
                    tokens.append(token)
                iterator.close()
            finally:
                if device_profiler is not None:
                    device_profiler.stop()
                    device_profiler.export_chrome_trace(str(args.trace_dir/"cuda-decode.json"))
                    print(device_profiler.key_averages().table(sort_by="self_cuda_time_total",row_limit=30),flush=True)
                if instrument:
                    store.get_expert_raw = original
                if trace:
                    torch.cuda.cudart().cudaProfilerStop()
            if prof:
                pstats.Stats(prof).sort_stats("cumulative").dump_stats(str(args.trace_dir/"decode.pstats"))
            if instrument:
                (args.trace_dir/f"{label}.trace.json").write_text(json.dumps(expert_events))
            proc1 = process_io()
            dt = [b-a for a,b in zip(clocks,clocks[1:])]
            emit(dict(phase=label, prompt_tokens=len(ids), tokens=tokens, token_hash=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                ttft_s=clocks[0]-start, decode_s=sum(dt), decode_tps=len(dt)/sum(dt) if dt else None,
                p50_ms=1000*statistics.median(dt) if dt else None,p95_ms=1000*sorted(dt)[int(.95*(len(dt)-1))] if dt else None,
                cache_mib=store.max_cache_bytes/2**20, hits=store.hits-cold0[0],misses=store.misses-cold0[1],
                pread_mb=(store.bytes_read-cold0[2])/1e6,read_mb=(proc1["read_bytes"]-proc0["read_bytes"])/1e6,
                **process_memory()))
        run("warmup", "Сколько будет 17 × 23? Ответь одним числом.", 8)
        if args.variant == "baseline":
            for i in range(3):
                run(f"baseline-{i}", PROMPTS[0], args.tokens)
        elif args.variant in ("profile","torchprof"):
            run(args.variant, PROMPTS[0], min(args.tokens,9 if args.variant=="profile" else 4), True)
        else:
            for i, size in enumerate((256,1024,256)):
                with store._lock:
                    store._cache.clear()
                    store.cur_bytes = 0
                    store.max_cache_bytes = size*2**20
                run(f"cache-{i}-{size}", PROMPTS[0], min(args.tokens,16), True)
            for i,prompt in enumerate(PROMPTS[1:]):
                run(f"corpus-{i}",prompt,min(args.tokens,20),True)

if __name__=="__main__":
    main()
```
