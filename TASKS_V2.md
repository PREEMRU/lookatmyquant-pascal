# Задачи реализации для Medium

V2.1 принята. V2.2 точна и ниже порога скорости. Следующая задача — V2.3 с выключенной V2.2. [Результаты V2.2](PROGRESS.md#v22--выходные-проекции-проверены-порог-скорости-не-пройден).

Исходная первая задача V2.1. Её проверяемый результат — отключаемый путь полной головы в runtime, побитово совпадающий с исходным, плюс собственный A/B на 512 МиБ. Исследовательский `--head` подменяет callable только в тестовом процессе. Для приёмки реализации выключить эту подмену. После каждой задачи сохранить один самостоятельный коммит, новый раздел PROGRESS и решение в DECISIONS. Следующий номер выбирать по ветке результата.

## Общий контракт каждой задачи

Относительные пути ниже — из корня Git. `model.py`, `expert_cache.py`, `expert_staging.py`, `codec.py` относятся к `runtime_cuda/qwen4/`, `gemv.py`, `pascal_gemv.py` и `.cu` к `runtime_cuda/inkling/`. Тесты расширять в `tests/test_qwen4_runtime.py`, kernel-specific — также в `runtime_cuda/tests/test_qwen4_triton.py`. Флаги с номерами задач пока проектные. Сначала добавить обработку каждого флага через явное сравнение с "1", без смены defaults. В тесте на активацию считать вызовы обоих путей, исключить мнимый выигрыш от fallback.

```bash
git log -2 --oneline
git status --short
test -s ../models/qwen4-5.3-13.5gb/head_packed.safetensors
nvidia-smi
source experiments/pascal_v2/env.sh
vpy=../.venv/bin/python
lab=experiments/pascal_v2
v2=../optimization-profile/v2
mkdir -p "$v2"
env | grep '^LAMQ_' | sort
CUDA_VISIBLE_DEVICES="" "$vpy" -m pytest -q tests/test_qwen4_runtime.py
"$vpy" -m pytest -q runtime_cuda/tests/test_qwen4_triton.py tests/test_qwen4_runtime.py
```

Повторить GPU suite с новым флагом через `env LAMQ_QWEN4_PASCAL_HEAD=1 "$vpy" -m pytest -q runtime_cuda/tests/test_qwen4_triton.py tests/test_qwen4_runtime.py` с именем текущего кандидата. Не снижать прежние tolerances. Для точных путей требовать 0 различий представлений FP32 через view(int32), BF16 через view(int16) у каждого заменённого оператора и промежуточного результата после его штатного cast. Сравнить полные ID, длины и SHA всех трёх запросов по [профилю](PROFILING_V2.md), ранний EOS фиксировать. Наличие только совпавшего argmax недостаточно. Должны проходить smoke 391, смешанные форматы, отключённый флаг, нерезидентная форма, чужая capability и второй stream. Нужен тест отказа сборки до первого launch.

**Общий A/B**. После сборки и smoke выполнить указанную в задаче команду `bash "$lab/ab.sh" ИМЯ_ФЛАГА ABBA`. Она создаёт новый каталог в `$v2`, запускает четыре процесса с флагом 0/1/1/0, пустым LRU 512 МиБ на каждый запрос, одинаковым прогревом, stock, BF16 KV, greedy, чанк 16. В каждом процессе anchor 53→128, code 49→24, context 236→24. Если ранее принятый путь должен работать в обоих плечах, явно экспортировать его до запуска, в частности `export LAMQ_QWEN4_PASCAL_HEAD=1` после V2.1. Все остальные непроверенные флаги убрать. Не применять ab.sh для размера LRU, matrix выставляет ёмкость заново. Исследовательские режимы `--head` и `--joint` используют исходные stages и требуют выключенных флагов новых backend.

`report.py` проверяет порядок, число интервалов, равенство ID и три stock-хеша. Отдельно проверять условия. Пусть `Δ=1000/tps_A−1000/tps_B` в мс по объединённым интервалам одного запроса. Для приёмки каждого переключателя требуется его порог на anchor, отсутствие регрессии throughput >1% на любом другом запросе, TTFT и p95 не хуже более чем на 5% на каждом, VmSwap процесса 0, свободно ≥1024 МиБ в худшей точке, без новых pinned буферов, если не указано иначе. Сверить мониторинг с peak allocator и mem_get_info на границах prefill/decode. Выбросы, swap или смена направления между парами требуют повторения того же блока BAAB с сохранением обоих логов. Неполные блоки не склеивать. При расхождении ID или битов немедленно выключить кандидат, записать первое отличие и не продвигать его. При одних шумных сериях оставить статус «не подтверждено». Профайлер включать отдельно. Откат каждой задачи — unset указанного флага и повтор A, при необходимости точечный revert собственного коммита.

## V2.1. Голова, 16–22 мс, средняя сложность

Зависимость — только T1c и лабораторные файлы в этом коммите. Эталон `PackedQwen4LMHead._forward_fast_t14` с исходным `DenseStageGEMV` на том же входе. Нужны две группы, а не только LM. Лимит дополнительных аллокаций после загрузки 8 МиБ VRAM.

1. Перепроверить микропробу исходной версии. В отдельном каталоге сохранить результат до изменения runtime. Нужны четыре нулевых счётчика ошибок на каждой строке и proceed=true.

```bash
nvcc -O3 -arch=sm_61 -ccbin=g++-13 -shared -Xcompiler=-fPIC "$lab/rtr_probe.cu" -o "$v2/rtr_probe.so"
"$vpy" -u "$lab/head_probe.py" ../models/qwen4-5.3-13.5gb
```

2. Перенести шаблон `rtr<Bits,Chunk>` из пробы в `pascal_gemv.cu` с отдельной точкой входа `launch_pascal_rtr`, проверками dtype/размеров, CUDAGuard, текущим CUDA stream и проверкой ошибок запуска по образцу launch_pascal_gemv. Один выход на группу, смещения в элементах, ограничить rows и n представимыми произведениями. Не встраивать ctypes или зависимость от лабораторного .so.
3. В `pascal_gemv.py::_load_extension` добавить binding и отдельный `PascalRTRStage.try_create/supports` по правилам `head_probe.stage_candidate`. Проверять SM61, split=1, 16×32×2, шаг RTR2/3/4 без hash, исходные bytes=m·n·bits/8, слово выровнено, contiguous, n кратно CH, FP16 scales[m], LUT[4096], тот же device. Эффективные уровни по `gemv_spec`, G>1 округлить к half перед float. Для LM оставить PascalFixedLUTStage без изменения T1c. Несовместимая группа целиком остаётся в Triton.
4. В `model.py:PackedQwen4LMHead.__init__._flush` сохранить штатный stage и добавить optional stage для целой группы за `LAMQ_QWEN4_PASCAL_HEAD`. В `_forward_fast_t14` передать ему только contiguous FP32 `xr[:,0,:]` при T=1 и supports. Сохранить single fp16, порядок buckets, RHT, cat и inv_perm. Не менять argmax_t1, forward других T и prefill.
5. Добавить тесты по четырём seed, нулям, последнему слову ряда, границам 31/32/33 строк и реальным 117215, T=2/3/4, strided input, FP16-roundtrip LUT, неверному размеру и отдельному stream. Сравнить полные 248320 logits на 4 BF16-входах и записях hidden от трёх запросов. Измерить именно новый runtime через Events по `head_probe.milliseconds`, не устанавливая install.

`bash "$lab/ab.sh" LAMQ_QWEN4_PASCAL_HEAD ABBA`. Принять при ≥12 мс выигрыша полной головы и Δ≥12 мс на anchor с общим контрактом. При отказе RTR оставить обе группы выключенными, локализовать первое состояние и lane относительно `gemv.py:_gemv_body_t1`. Если работает только LM, зафиксировать микрорезультат отдельно и перейти к V2.2 без зависимости от RTR. При успехе тоже V2.2.

## V2.2. Только out_proj и o_proj, 16–30 мс, низкая сложность

Зависимость — T1c. В `model.py:Qwen4DecoderLayer.__init__` после создания соответствующих двух типов проекций вызвать новый метод настройки `PackedQwen4Linear` только за `LAMQ_QWEN4_PASCAL_OUT`. Для каждой взять существующий _stage и список из одной матрицы как в `matrix.output_switch`. В `_packed_matvec_or_matmul` рядом с dense_stage передать optional stage, применить после _fast_rht_in только при T=1 и supports. Сохранить _post и все cast. Эталон _stage без специализации. Сравнить все 40 форм FP32 и BF16 на ≥4 входах, проверить LoRA/row_scale и T=4 fallback. Бюджет 8 МиБ. `bash "$lab/ab.sh" LAMQ_QWEN4_PASCAL_OUT ABBA`. Нужны 40 попаданий на полном шаге этого pack и Δ≥12 мс. При отказе убрать флаг, проверить реальные strides/выбранный split, далее V2.3 без этого пути.

## V2.3. Квалификация LRU 1024, 8–18 мс, низкая сложность

После доступных V2.1/2.2, эталон 512. Без нового kernel и перестройки allocator. Проверить `expert_cache.py:PackedExpertCache.ensure_allocated/lookup/put` и `model.py:Qwen4CUDAModel.__init__`. Вывести peak по prefill и decode отдельно в `matrix.measure`, прочитать mem_get_info перед и после фаз, снять NVML, подтвердить реальное выделение. Проверить тест `test_gpu_expert_cache_hit_survives_eviction_during_same_batch`, отказ выделения и переключение stream. Внешний мониторинг по [профилю](PROFILING_V2.md).

```bash
log=$(mktemp "$v2/cache-post-XXXXXX")
"$vpy" -u "$lab/matrix.py" --order ABCCBA > "$log"
python3 "$lab/report.py" --order ABCCBA "$log"
```

Дополнительно создать в matrix отдельный opt-in case `CONTEXT * 48 + SEASONS` с 24 выходными, логировать истинную длину и сравнить ID в `--cases long --order ACCA` через внутреннюю проверку, отдельно от report. Повышать длину только при достаточном запасе. При ≥3% на каждом контроле и длинном запросе и выполнении общего контракта разрешить отдельный профиль `LAMQ_QWEN4_GPU_EXPERT_CACHE_MB=1024` только до проверенной длины. Откат 512. При недостатке запаса не сокращать BF16 KV. Далее V2.4.

## V2.4. Shared GU, 3–6 мс, низкая сложность

Зависимость — T1c. `model.py:PackedQwen4MoE.__init__` передать `pascal_fixed_lut` в создание shared_gu_fused по `LAMQ_QWEN4_PASCAL_SHARED`. Эталон `FusedPackedStage.__call__` через self.stage. Mixed RTR оставить целиком на нём, проверить две ветки `all_same_m_rot`, порядок gate/up, выходы до и после `_shared_output` на всех слоях. Лимит 8 МиБ. `bash "$lab/ab.sh" LAMQ_QWEN4_PASCAL_SHARED ABBA`. Δ≥3 мс, иначе отключить. В отдельном повторе этой же процедуры только для `Qwen4DecoderLayer.qkv_fused` в full attention с `LAMQ_QWEN4_PASCAL_ATTN` сравнить Q/K/V до RoPE и KV после каждого шага. `bash "$lab/ab.sh" LAMQ_QWEN4_PASCAL_ATTN ABBA`, Δ≥3 мс. По одному коммиту на переключатель, отказ любого не блокирует V2.5.

## V2.5. Групповая cold GU/DN, 8–24 мс, высокая сложность

Зависимость — точный RTR из V2.1, включая SM61 guards. Сначала `"$vpy" -u "$lab/projections.py"` на исходном пути, сверить FP32 одиночного эксперта и gate 20% из профиля. Оставить `gemv.py:packed_arena_gemv` доступным как эталон. В `pascal_gemv.cu` добавить launch с grid (ceil(m/32),slots), передавать offsets[2,S] int32 и stride. Использовать обе базы со смещениями codes в 32-битных словах и scales в FP16 элементах, учитывать strides, вывод [S,m] FP32. xrow определяется slot/x_div целочисленно, у GU x_div=S, у DN 1. В Python проверить реальную геометрию single:rt (16,32,4,1) и bounds до launch по доверенному плану, без чтения CUDA tensors с CPU. Условный dispatch только в `PackedQwen4MoE._run_staged_group` под `LAMQ_QWEN4_PASCAL_ARENA`. Не менять signs, batched RHT, BF16 SwiGLU и reduce. Сохранить ≤8 МиБ новых аллокаций.

Расширить `test_pascal_grouped_staged_experts_match_individual` на ненулевые смещения, 1/2/4/8 слотов, смешанные RTR3/4, частичные попадания, все hits, перестановки expert IDs, ошибки layout и смену stream. Для GU и DN отдельно сравнить grouped FP32 с Triton перед RHT, затем целые BF16 результаты и ordered sum. Измерить минимум четыре реальных группы, ≥20% сокращения медианы событий группы. `bash "$lab/ab.sh" LAMQ_QWEN4_PASCAL_ARENA ABBA`, Δ≥8 мс. При отказе выключить, V2.8 пропустить, V2.6 по плану.

## V2.6. Дескрипторы staging, 4–12 мс, средняя сложность

Зависимость — текущий T5a, V2.5 необязательна. В `expert_staging.py:ColdExpertStaging._plan` выделить построение относительного layout при start=0, ключ layer,expert,H,I на конкретном store. Хранить неизменяемые offsets и sign widths в ограниченной таблице под _lock, до 16 МиБ CPU включая объекты. В batch вычислять align256(start) и применять базу в _Part.view и _pack_projection_offsets. Кешировать только валидный layout. Сохранять fallback для trailing padding и контроль размеров файла. Очистка в close. Не хранить view слота после lease. Эталон _plan и batch при `LAMQ_QWEN4_STAGE_LAYOUT=0`.

Сравнить все адреса и байты с эталоном при 0/1/255/256 и почти полном слоте. Прогнать `test_raw_cold_records_stage_without_parsing_and_survive_eviction` и invalid extent. Зафиксировать отдельной трассой число созданий layout и время _plan. Нужны ≥50% снижения собственного времени _plan при повторе и Δ≥3 мс в `bash "$lab/ab.sh" LAMQ_QWEN4_STAGE_LAYOUT ABBA`. Если устойчивого выигрыша нет, удалить таблицу из активного пути и перейти к V2.7.

## V2.7. Чтение известных промахов во время hot, 2–10 мс, высокая сложность

Зависимость — T5b, T6. До работы повторить trace.py, проверить, есть ли ≥5 мс потенциального перекрытия на шаг между получением routes и окончанием hot/shared. Иначе сразу V2.8. В `model.py:PackedQwen4MoE.__call__` после `RouteHandoff.launch_and_read` сформировать cold list до _run_hot_group. В `expert_staging.py:batch` выделить prepare/finish с контекстом lease. Под блокировкой владельца выбрать слот и hits, дождаться copied, затем поставить одному worker чтение всех реальных misses через `codec.py:ColdExpertBlobStore.read_expert_into`. Worker только пишет в назначенные области pinned, не обращается к CUDA или LRU. В главном потоке поставить hot, подготовить views, дождаться future перед использованием байтов, оставить штатные H2D, consumed и эвикции. В finally дождаться writer даже при исключении. В close завершить executor. Очередь ≤1 задания, новых pinned слотов 0, служебных данных до 2 МиБ.

Эталон синхронный batch. Проверить short read, медленный writer, исключение hot, все hits без submission, 100 повторов двух streams с eviction, байты и BF16. Для профиля добавить метки start/end worker и join, считать пересечение с реальной работой GPU. `bash "$lab/ab.sh" LAMQ_QWEN4_READ_OVERLAP ABBA`, Δ≥5 мс и ≥2% на каждом запросе, иначе отключить worker и оставить serial. Повторить на 1024 через фиксированный размер в отдельной копии ab.sh при принятии V2.3. Два preadv без нового окна уже дали +2,8%/+0,9%. Далее V2.8 при успехе V2.5, иначе V2.9.

## V2.8. Резидентные эксперты, 3–8 мс, средняя сложность после V2.5

Зависимость — V2.5 прошла все тесты. В `model.py:_GroupedHotSide.__init__/__call__` использовать неизменяемые slab_of/loc_of для выбора кода и шкалы в исходных slabs. В `pascal_gemv.cu` переиспользовать dot из V2.5, grid по активным слотам, ID брать с устройства как в `_run_hot_group`. Эталон `gemv.py:MoESideGEMV.__call__` для каждой стороны. При смешении с неподдерживаемыми форматами целая группа уходит в эталон. Не копировать slabs, лимит 8 МиБ. Расширить `test_pascal_grouped_hot_experts_match_individual` на перестановки, 2–8 экспертов, disabled output rotations и разные slabs. Проверить weights[original_slot] и возрастающий порядок экспертных ID. `bash "$lab/ab.sh" LAMQ_QWEN4_PASCAL_HOT ABBA`, ≥20% на парах GU/DN в CUDA Events и Δ≥3 мс. При отказе выключить hot-кандидат независимо от arena. Далее V2.9.

## V2.9. Граф только резидентной области, 0–5 мс, высокий риск

Зависимость — новая шкала после принятых проекций. При открытой задержке enqueue внутри shared <3 мс/шаг пропустить. В `model.py:PackedQwen4MoE._shared_work` добавить `LAMQ_QWEN4_SHARED_GRAPH`, отдельные стабильные input/output, прогрев на отдельном stream и capture только shared_output и GU input RHT для T=1. Внешние D2H, Python, чтение файлов и LRU остаются вне графа. Защитить повторное использование результатов событием до завершения потребителя, при другом stream/shape, capture или дефиците памяти перейти на eager до запуска. Эталон прямой _shared_work. Измерить pool по всем 40 слоям, суммарно ≤64 МиБ. Проверить 100 смен входа, два stream, повторный запрос, освобождение и побитовое равенство обоих выходов. `bash "$lab/ab.sh" LAMQ_QWEN4_SHARED_GRAPH ABBA`, Δ≥3 мс с учётом копий, иначе вернуть eager. Граф полного split decode не захватывать. Далее V2.10.

## V2.10. Сначала цена точной проверки T=2, затем решение о proposer

Зависимость — повторная стоимость одиночного шага C1 после принятых оптимизаций. Эталон `stream_qwen4_cuda` по одному токену. Порядок экспериментов следующий.

1. `"$vpy" -u ../optimization-profile/t9a_oracle.py ../models/qwen4-5.3-13.5gb` и `python3 "$lab/ngram.py" "$v2/cache.jsonl"`. Сравнить oracle с `2·C1` и `3·C1`. При дорогом пути проверить в отдельном эксперименте T=2 в `PackedQwen4MoE.__call__`, не включать drafter. Построить union по (layer, expert) двух позиций, считать каждую запись один раз через staging, делить на пакеты по slot_bytes с сохранением результатов. Отдельно выполнить оригинальные GEMV, BF16 и ordered reduce для каждой позиции. Учитывать стоимость T=2 остальных слоёв. Лимит +32 МиБ VRAM.
2. За `LAMQ_QWEN4_VERIFY_PAIR` сравнить старый и новый verifier четырьмя запусками `for b in 0 1 1 0; do env LAMQ_QWEN4_VERIFY_PAIR="$b" "$vpy" -u ../optimization-profile/t9a_oracle.py ../models/qwen4-5.3-13.5gb; done` с выводом в новый лог. До этого добавить в лабораторную копию oracle третий запрос и первый ответ на 128 позиций, обрабатывать хвост обычным T=1, писать ID и времена раундов. Требование — T=2 <2·C1 даже с измеренными накладными расходами, 0 различий с serial. Далее по формуле из PROFILING_V2 нужна экономия ≥5% на каждом запросе с учётом всех пропущенных раундов. Старый n-gram replay это условие не выполняет.
3. Только при обоих успехах отдельной задачей использовать `ngram.propose` в `model.py:stream_qwen4_cuda`, за `LAMQ_QWEN4_EXACT_LOOKUP`. Проверять жадным target, на несовпадении выдать первый правильный ID, вызвать `Qwen4Cache.rollback_verify`, при отсутствии предложения выполнить serial. Тесты `test_zero_replay_verify_rollback`, несовпадения в начале/конце, EOS, хвост лимита, переход через QSA group, рост KV, GDN и PLE. После каждого отказа сверить последующие logits, ID и доступное состояние с serial. `bash "$lab/ab.sh" LAMQ_QWEN4_EXACT_LOOKUP ABBA`, ≥5% по фактически выданным токенам на каждом запросе. При любом провале отключить оба флага, оставить serial, обновить профиль и бюджеты. Не добавлять скачивание drafter.

## Закрытие цикла

Повторить общую матрицу со всеми принятыми путями против исходного профиля d4ac2de через единый лабораторный переключатель набора, с двумя порядками и сохранением хешей. Отдельно проверить профиль кеша. Снять новую Kineto на подтверждённой версии, не переносить вычеты из старой. Если 4 т/с не достигнуты, ранжировать новые открытые окна по мс, пересмотреть следующий план. Исследовательский агент нужен повторно здесь или при непреодолимом расхождении арифметики.
