# Атомарные задачи реализации

Указанный выигрыш — порядок величины или порог решения, мс на токен от замера на ближайшем этапе. Эффекты пересекаются. Работать по ID и зависимостям. Один небольшой коммит на задачу. Общие команды, контрольные промпты, пороги качества и возврат к `8e0fca7` описаны в [BENCHMARK_BASELINE.md](BENCHMARK_BASELINE.md) и [AGENTS.md](AGENTS.md).

| ID | Приоритет | Ожидаемая выгода и область | Сложность / риск | Зависит от |
|---|---|---|---|---|
| T0 | Сейчас | Дешёвые счётчики и критерий измерения, прямого прироста нет | Низкая / низкий | — |
| T1 | Завершён | Глобальные профили Pascal отклонены по итогам T1 | Средняя / низкий | T0 |
| T1b | Проверен | Адресный подбор QKV+Z сохранил точность и дал менее 2% full decode | Низкая / низкий | T1, замер после T4c |
| T2 | Высокий | Убрать мелкие индексные H2D и CPU ATen из T=1, десятки мс/токен | Низкая / средний | T0 |
| T3 | Высокий | Одна передача packed cold records на слой, целевой выигрыш 30–80 мс/токен | Средняя / средний | T0; интеграция после T2 |
| T4 | Сейчас T4c | Групповые GU/DN готовы, далее батчевые RHT, SwiGLU и проверка редукции | Высокая / высокий | T2, T3; микротесты T1 |
| T5 | Средний | Параллельное чтение и overlap, определяется реальным cold path | Средняя / средний | T3 |
| T5a | Следующий | Сравнить прямой staging и кеш целых записей в RAM перед worker-пулом | Средняя / низкий | T3, T4b |
| T5b | Высокий | Отправить router IDs на CPU до независимых shared/RHT вычислений | Средняя / средний | T3, T4b |
| T6 | Средний | 512–1 024 MiB packed GPU cache, срез значительной части 300 MB cold traffic/токен на исследованных трассах | Высокая / средний | T3, T4 |
| T7 | Средний | TTFT, prefill chunk sweep и bounded dispatch. LRU tweak — диагностический контроль | Низкая / низкий | T0 |
| T8 | Условный | Частичный CUDA Graph или точный argmax, после уменьшения dispatch | Средняя / высокий | T2, T4; для head возможен независимый пилот |
| T9 | Условный | Lossless speculation, зависит от acceptance и verify batching | Высокая / высокий | T4, стабильное T≤4 |
| T9a | Условный | Проверка T=2/3 и draft из истории без дополнительных весов | Средняя / средний | T4c; тест паритета verifier |
| T10 | Финал | Сводный 3–5 токенов/с gate, проверка регрессий | Средняя / низкий | Победившие задачи |

## T0. Счётчики без изменения пути

- **Код.** `runtime_cuda/qwen4/codec.py` (`ColdExpertBlobStore`), `qwen4/model.py` (`stream_qwen4_cuda`, `PackedQwen4MoE.__call__`), `runtime_cuda/cli.py` (benchmark). Сделать opt-in JSON для отдельно prefill/decode, per-token intervals, requests/misses/logical bytes, NVTX вокруг фаз по флагу, peak memory и фактическую настройку устройства. У print/metrics никакой синхронизации внутри слоя в обычном режиме. Trace уровня (step, layer, expert, bytes) ограничен числом шагов.
- **Тесты и приёмка.** Получить те же token IDs с флагом и без него. На фиксированном run ручная сверка суммы layer counters с `ColdExpertBlobStore.bytes_read`; логические/физические байты раздельно. Медленный режим диагностический, обычный режим ≤2% overhead. Бенчмарк без интернета.
- **Откат.** Выключить флаг; откат коммита затрагивает только диагностику.

## T1. Таблица Pascal для реально дорогих packed проекций

- **Код.** `runtime_cuda/inkling/gemv.py` (`packed_gemv`, `DenseStageGEMV._run_chunk`, `MoESideGEMV.__call__`), `inkling/tuning.py` (`resolve`, `tuning_for`), `runtime_cuda/tune.py`. Снять event time на DenseStage (сначала наиболее дорогие группы grid 768 и 128, отдельно полный head), затем GU 1024×2048, DN 2048×512 и T=1/T=4 отдельно. Поставить узкие NVTX labels, чтобы подтвердить атрибуцию grid к слою. Сетка вокруг текущих значений: BLOCK_M 4/8/16/32, BLOCK_C 8/16/32, warps 2/4/8, stages 1/2, split-K 1/2/4/8 у dense. Не использовать все комбинации сразу: по одной оси, затем повторить лучшие 4 сочетания на отдельных экспертах. Ловить compile/launch limits только в тюнере. Не изменять Pascal QSA. Сначала файл через `LAMQ_TUNING`, при успехе совпадение полного key SM6.1.
- **Тесты и приёмка.** Packed fixtures проекта и реальные образцы. FP32 с прежними допусками, одинаковые BF16 результаты там, где число операций и порядок сохранены, контрольные logits/greedy. Медиана основных measured shapes ≥15% быстрее и steadystate full decode ≥8%; при отрицательном макрорезультате сохранить данные, таблицу не включать. Данные разогрева и компиляции исключать.
- **Откат.** Убрать настройку или одну таблицу, остальной resolver прежний.

## T1b. Адресная геометрия DenseStage QKV+Z

- **Код.** `runtime_cuda/qwen4/model.py::FusedPackedStage` и сборка `qkvz_fused` в `Qwen4DecoderLayer`, `runtime_cuda/inkling/gemv.py::DenseStageGEMV._run_chunk`. Передавать opt-in настройку только для SM 6.1 и T=1 на QKV+Z. Сначала сравнить исходную `(16, 32, 2, 3)` с `(8, 32, 2, 3)` и `(16, 32, 2, 1)`. Сохранять `BLOCK_C`, split-K и порядок редукции. В T1 эти кандидаты дали точные FP32 выходы на слоях 0, 12 и 25, с различным эффектом по слоям. Общую таблицу tuning не заменять.
- **Приёмка.** Замерить все 30 DeltaNet QKV+Z, тёплые повторения двух наборов входов и контроль с тем же суммарным grid. Требовать побитовый FP32/BF16, прежние stock токены, ≥10% экономии суммарного event time QKV+Z и ≥2% full decode в повторённом A/B. Проверить T>1 и обычный выбор на современном GPU. 10–15% от 65 мс даёт ориентир 6,5–9,8 мс GPU времени на токен, без гарантии экономии wall time.
- **Откат.** Флаг T1b off возвращает исходную геометрию QKV+Z.

## T2. Специализировать split B=1,T=1

- **Код.** `runtime_cuda/qwen4/model.py` (`PackedQwen4MoE.__call__`, `_run_one_expert`). После исходного top-k один D2H числа слотов. Сортировать пары ID/route slot, использовать `x[0:1]`, `xr_all[0:1]`, `topk_w[0, slot]` как device view, фиксированный поток. Не переносить `tok_t/k_t`. Векторный multiply/cast и BF16 add по возрастанию ID должны повторять `index_add_` при одном токене. Общий код для T>1 остаётся доступен. Опционально отдельным коммитом передавать CPU IDs в `Qwen4CUDAModel.forward` для embedding/PLE без круговой копии.
- **Тесты и приёмка.** Мини-фикстуры `tests/test_qwen4_runtime.py::PeriodicModelParityTest`, добавленные T1 cases горячий/холодный/смешанный, NVFP4R и masked rotations. Проверить route tensors, исходные назначения коэффициентов и слои bf16 с `torch.equal`; затем полный контроль greedy. Убрать две H2D index arrays на expert из трассы; выигрыш ≥3% decode без увеличения RSS/VRAM >64 MiB.
- **Откат.** Флаг специализации off.

## T3. Pooled cold staging с точными байтами

- **Код.** Новый `runtime_cuda/qwen4/expert_staging.py`, узкие адаптеры в `codec.py` и `model.py::_run_one_expert`. Descriptor из `cold_index`, bounds/size check, `preadv` loop с явным обработчиком EOF и EINTR, выровненные срезы pinned+GPU byte slab. Сначала serial fill известных misses, один upload на слой, GPU views правильного dtype/shape через checked offsets. Отдельно поля scale/rotation не менять. События DMA/compute защищают reuse двойных буферов.
- **Тесты и приёмка.** Равенство сырых bytes и typed tensors всем форматам из метаданных выбранного pack, включая последний record. Моделировать short read, cancelled future, ошибочный offset, reuse и повторную загрузку после close. Реальный GPU parity для mixed hot/cold и ≥4× меньше memcpy вызовов для cold. Полная генерация ≥5% быстрее либо фактически освобождённый бюджет времени ≥30 мс/токен без swap роста. Scratch ≤32 MiB на host и GPU в T=1 (или fallback).
- **Откат.** Флаг staging off, исходный ColdExpertBlobStore загружает отдельные тензоры.

## T4. Группировать GU/DN для hot и staged/cached

Разбить на T4a hot-only группировку при сохранении cold reference, T4b подключение staged cold к grouped GPU projections и T4c batched RHT/SwiGLU. Для каждого отдельный флаг или обратимый коммит, контроль logits/tokens, launches и wall. T4a запускается без T3, T4b после T3, T4c после обеих. Если этап не ускоряет модель, следующие этапы не должны зависеть от его включения по умолчанию.

- **Код.** `model.py::PackedQwen4MoE` и `inkling/gemv.py`. Сначала расширить группу resident hot по совместимым slabs и LUT. Затем использовать проверенные packed views staged cold, сгруппировать по формату и slab, адресовать slot посредством небольших device tables. Следующим коммитом группировать batched RHT и SwiGLU. Для NVFP4R использовать отдельную группу с точным per-expert scale и block rotation; редкие неподдержанные форматы маршрутизировать в непрефиксный reference evaluator до редукции. Редукция восстанавливает точный order, без изменения промежуточного округления. Не перепаковывать горячий slab на каждый слой.
- **Тесты и приёмка.** Сравнить независимую per-expert проекцию, итоговые MoE, полное forward и токены. `PeriodicModelParityTest`, `MaskedRotation`-сценарии из `tests/test_qwen4_runtime.py`, все фактические форматы из 40 слоёв в микротестах. Во втором проходе NVTX launch counts на hot/cold mixed. ≥2× меньше GEMV launch calls в T=1, ≥15% full decode speedup против последнего рабочего этапа и отсутствие увеличения TTFT >5% на исходной prefill-ветке.
- **Откат.** Узкий флаг grouped decode. Сохранить staging при его отдельном выигрыше.

### T4c. Батчевые вращения, SwiGLU и проверка редукции

- Сначала батчировать `_run_hot_group` и `_run_staged_group` по совместимым фазам, задействуя `inkling/rht.py::rht` с несколькими строками и маской выхода. Сохранить отдельные NVFP4R и fallback. Сравнить batched `F.silu(gate) * up` с исходным построчным вызовом. GPU trace после T4b показывает всего 3,02 мс FWHT на 1 166 запусков, поэтому сравнивать число запусков, CPU launch API и полное время.
- Исходный split-путь округляет GU до BF16, отдельно округляет результат `F.silu`, затем выполняет BF16 multiply. Существующий `fused_swiglu_split` в `qwen4/triton_kernels.py` округляет после вычисления всего выражения. Подключать отдельный fused вариант только после проверки промежуточного округления, включая исчерпывающий тест конечных BF16 значений gate и выборку up возле границ округления.
- Вторым экспериментом проверить один kernel взвешенной редукции на слой. Каждая дорожка независимо обходит до K=8 сохранённых слотов в порядке expert ID. Явно воспроизвести BF16 округление произведения и каждого сложения, затем операцию с shared. Сверить endpoint слоя бит-в-бит для mixed hot/cold/NVFP4R и редких форматов, затем stock greedy на основных и дополнительных запросах. Мерить два эксперимента раздельно, сохранить opt-in и суммарный порог T4.

## T5a. Целые cold records в RAM и прямой staging

- **Код.** `codec.py::ColdExpertBlobStore._get`, `expert_staging.py::ColdExpertStaging.batch`. Выделить интерфейс чтения точных байтов с сохранением observer и счётчиков. В staged-ветке извлекать упакованные знаки напрямую из pinned span, используя проверенные дескрипторы. На промахе в режиме без кеша избегать NumPy-копий проекций. При включённом raw LRU хранить запись одним immutable буфером и переносить попадание одним копированием. Для существующих вызовов, которым нужен parsed результат, разбирать его через прежний интерфейс по требованию. При eviction сохранять время жизни выданных представлений. Модельный файл и численные операции прежние.
- **Проверка.** Сравнить parsed и raw при одинаковых 256 МиБ, отдельно измерить 0 МиБ как контроль без CPU LRU. После этого проверить 512/1024 МиБ только при наличии RAM. Делить результаты на первый проход и прогретый, измерять долю hits по байтам, число копирований host, RSS, VmSwap и физические чтения. Побайтовый тест на каждом формате включит последний record, переполнение бюджета и повторный доступ после eviction. В полном stock A/B требовать точные токены и ≥3% decode либо ≥20 мс на токен на двух запросах. Не включать режим, стабильно увеличивающий физическое чтение более чем на 10% или вызывающий swap.
- **Откат.** Флаг T5a off возвращает parsed LRU. Прямой staging без CPU-кеша — отдельный диагностический режим, включая fallback.

## T5. Bounded buffered I/O и overlap одного слоя

- **Код.** `qwen4/expert_staging.py` и `codec.py::ColdExpertBlobStore`. Single-flight per key, release lock перед чтением, default 2 workers с измеренным выбором 1/2/4. Пусть основной поток инициирует GPU hot/shared и copy stream, ждёт только нужных exact misses. При merge соседних spans считать лишние bytes и отключать merge без выигрыша. Перед закрытием закрыть admissions, отменить очередь, join workers и дождаться последнего fence. Внутренние ошибки направлять вызывающему. Исторический prefetch только отдельный opt-in и только успешный эксперимент на held-out (лимит wasted bytes ≤10%).
- **Тесты и приёмка.** Два клиента одного ключа = одно чтение, eviction while in-flight, exception propagation и close race. CUDA wait event interleaving с небольшим пулом. Сравнить QD1/2/4 warm и natural first run, profiler показывает перекрытие при доступном hot work; улучшение p95 либо TTFT >=10%, decode не хуже 3%, физические bytes не растут >10%.
- **Откат.** Serial fill в том же staging с флагом; никакой системной настройки.

### T5b. Ранняя передача router IDs и перекрытие shared expert

- **Код.** `model.py::PackedQwen4MoE.__call__` для split SM 6.1, B=1/T=1. Вычислить прежние router logits, softmax, top-k и нормализацию на исходном `x`. После записи ID выставить event на compute stream. На отдельном D2H stream дождаться event и скопировать только ID в заранее выделенный pinned slot модели. Поставить shared expert и входной RHT на compute stream, затем ждать на CPU только event копирования ID. Удерживать source до завершения D2H, выделять слот до начала шага или применять fallback и синхронизировать при закрытии. Использовать текущую staging-схему и сохранить порядок аккумуляции. Форматы с иным маршрутом, CPU и T>1 используют исходный путь.
- **Проверка.** Сначала отдельно замерить перенос router на начало и затем вариант с отдельным потоком, чтобы учесть цену событий. Сверить ID, веса top-k, выходы слоёв, токены и EOS. В NVTX видеть overlap D2H/подготовки CPU со shared/RHT. Сравнить минимум два запроса при естественном SSD-кеше, требовать устойчивые ≥3% decode либо ≥15 мс экономии wall time на токен без ухудшения p95 более чем на 3%. При отсутствии выигрыша оставить исходный bulk D2H.
- **Откат.** Выключить T5b. Раздельные cache и worker-флаги продолжают работать через существующий маршрут.

## T6. Packed VRAM cache холодных экспертов

- **Код.** Новый `expert_cache.py` и lookup в `expert_staging.py`. Вначале byte-bounded LRU, сравнить варианты из replay. Кешировать точный packed payload, не плотный FP16 тензор. Ключ layer/id/device/identity, alignment/accounting/free list, проверка budget после prefill, fences readers-before-reuse, reconfigure/close. Сначала 512 MiB, 768/1024 только если остаётся ≥1 GiB margin во время worst supported context. Cache lease immutable, отсутствие слота безопасно, eviction вне capture. Не сохранять cache для другой модели.
- **Тесты и приёмка.** Переполнение одного слоя, eviction/reload byte-equality, multi-request/fence/shape changes, exact same stock token hashes. Run без cache и с 512/1024 MiB на трёх промптах с разной разогретостью, 2–3 повторения. Цель ≥50% меньше cold H2D по bytes на steady decode как минимум двух промптов и ≥8% скорости с запасом VRAM и без new VmSwap. При выбросах сравнить layer quotas и second-reference admission.
- Логировать отдельно частичные байтовые попадания и шаги слоя, у которых весь top-k уже в VRAM. Учитывать сырые веса, выравнивание и метаданные. Решение о fast path для полностью резидентного слоя принимать по измеренной доле таких слоёв. Исходный replay 512 МиБ даёт лишь 10–14% при 59–62% попаданий по байтам.
- **Откат.** Cache bytes=0, staging fallback.

## T7. Prefill knobs и повторяющиеся префиксы

- **Код.** Сначала только бенчмарк `runtime_cuda/cli.py` и существующий `--prefill-chunk`. Sweep 16/32/64/128, B=1, 53/256/1024 tokens. Если эффект подтверждён, добавить Pascal default только opt-in с прежним fallback при VRAM pressure. Если плотная распаковка растёт, локализовать `_packed_matvec_or_matmul` и замерить меньшие microbatches. Повторный префикс проверять штатным `prompt-cache` отдельно.
- **Тесты и приёмка.** Chunk equivalence logits, sequence exact и long-context QSA/PLE. ≥15% TTFT improvement median без превышения VRAM margin и без ухудшения steady decode. Фиксировать parity при потенциальных router ties. Никакой глобальной замены BF16 KV.
- **Откат.** Явный `--prefill-chunk 16`, убрать новый opt-in default.

## T8. Граф и выходная проекция

Разделить T8a partial graph и T8b exact greedy argmax. T8b допускается независимо от T8a, результаты измерять отдельно. Короткий graph-only тест уже показал малый эффект, задача остаётся условной.

- **Код.** `Qwen4CUDAModel.forward`, `_run_core_body`, `PackedQwen4LMHead._forward_fast_t14`, `argmax_t1`, `_sample_next`. Пилот 1: GPU-регионы с фиксированными addresses, сначала LM head с device argmax, затем GPU-only segment. Перед захватом warmup в отдельном stream; input descriptors обновляются между replay. Ключ (устройство, форма, формат, KV generation, capacity, phase), максимум 2 графа на применение. Никакой CPU routing/I/O внутри capture. Пилот 2: fused exact greedy head reduction по бакетам без materialize полноразмерного FP32 logits при T=1, tie-break по global token ID; sampling и verify остаются исходными.
- **Тесты и приёмка.** Несколько replay на разных входах и KV после grow/rollback, сравнение `test_dense_and_sparse_split_graphs_against_single_stage_and_cpu`; при tie выигрывает меньший canonical ID. Fallback correctness для B>1/T>1. ≥8% full decode либо ≥25% measured head-only и видимый выигрыш запроса. Учитывать capture TTFT и graph pool bytes.
- **Откат.** Выключить graph/head opt-in; существующий split eager и whole-graph сохраняются.

## T9. Greedy speculation по измерению

- **Код.** `Qwen4DrafterCUDA.step`, `stream_qwen4_cuda`, `Qwen4Cache.rollback_verify`, `runtime_cuda/__init__.py::load_drafter`. Проверить local compatible drafter только при его наличии. Разделить метрики proposer/head/verify/rollback и accepted. k=1/2/3, отдельно warm/prefill, до включения T≤4 grouped paths не менять verify. При снижении acceptance оставить greedy без drafter.
- **Тесты и приёмка.** Token parity при full acceptance, частичном отказе, EOS, коротком хвосте и переполнении контекста. Контрольные target logits до/после rollback. ≥15% steady gain по трём промптам при ≥1 GiB VRAM margin; измерять полезные, а не proposed токены.
- **Откат.** Опускать `--drafter`; рабочий маршрут сохраняется.

### T9a. Проверка 2–3 токенов и предложения из истории

- **T9a.1.** В `qwen4/model.py::stream_qwen4_cuda` и `Qwen4Cache.rollback_verify` проверить eager T=2/3 с заранее известных stock токенов как нижнюю границу цены корректного предложения. Измерить forward, сравнение logits, rollback и TTFT отдельно. Проверить stock routing и совпадение итоговых ID с T=1, включая те же маршруты и веса при пограничных значениях. Проверить откат от несовпадения в каждом слоте, EOS, границу QSA и историю GDN/PLE. Если текущий split verifier не даёт выигрыша даже на полностью принятых предложениях, переходить к оптимизации T≤4: объединить чтения по уникальному `(layer, expert)` для фактических маршрутов и измерить повторное использование packed проекций. Численную совместимость проверять отдельно.
- **T9a.2.** После проверки verifier добавить opt-in предложения из точного совпадения суффикса токенов с предыдущим участком промпта или уже выданной истории. Начать с k=1, k=2 проверять отдельно. Кандидат никогда не отправляется пользователю без подтверждения основной моделью. При отсутствии совпадения или недостатке места для кандидата использовать обычный T=1. Для положительного результата измерить долю раундов с предложением, долю принятых, цену verify/rollback и полезные токены/с. Сравнить повторяющийся код/разметку и обычный русский текст, чтобы результат по одному типу нагрузки не выглядел общим ускорением.
- **Порог и откат.** Требовать точное совпадение stock токенов, ≥15% прироста на подходящих удержанных запросах и отсутствие замедления >3% там, где совпадения редки, а также запас VRAM и отсутствие нового swap. Раздельный флаг истории off, обычная greedy генерация. Отдельно указать, достигнуты ли 3 т/с при выбранном профиле.

## T10. Выпуск и передача

- **Код.** Только свод docs/flags и исправления доказанных регрессий. Sweep 3×24 или 3×64, три промпта, first-load/prefill/decode отдельно, route A/B, smoke CUDA Graph, CPU и QSA tests.
- **Приёмка.** До объявленных 3–5 токенов/с довести только подтверждённое число: median по промптам не ниже целевого, p95 и TTFT отдельно. Если 3 недостижимо в текущем scope, показать remaining hot path и честный предел под профилем. Сравнить modern GPU при наличии. Prewarm no-swap-expert test (ни роста swap, ни cache-backed by swap,ни overcommit budget). Фиксированный checksum весов.
- **Откат.** Все переключатели off и при необходимости точечный revert оптимизаций; `8e0fca7` остаётся доступным.
