from score import ids, data, Path, json
from statistics import median
loc=json.loads(Path('local-score.json').read_text())
assert len(loc)==len(ids)
cloud={'Claude Sonnet 4.6':'claude','GPT-5 mini':'gpt5','DeepSeek Chat':'deepseek','GPT-4':'gpt-4','GPT-3.5 Turbo':'gpt-3.5-turbo','Code Llama 34B Instruct':'codellama-34b-instruct'}
rows={name:json.loads(Path(file+'.json').read_text()) for name,file in cloud.items()}
lines=[]
p=lines.append
p('# Qwen4 Compact на GTX 1070 • Python')
p('\n13 декабря 2026 г. • LookAtMyQuant c833894 • stock, BF16 KV, greedy, без инструментов\n')
p('## Рейтинг на десяти задачах HumanEval\n')
p('Сортировка по доле решений, которые прошли все тесты своей задачи. За каждую задачу модель получает одинаковый вес. В последней колонке только ответ №1 по порядку в архиве или единственный ответ Qwen4.\n')
p('| Модель | Пройдено | Доля | Только №1 |\n|---|---:|---:|---:|')
total=sum(v['result']=='pass' for v in loc.values())
rank=[(total*10,'Qwen4-35B-A3B Compact',total,10,total)]
for name,table in rows.items():
    successes=sum(r['result']=='pass' for group in table.values() for r in group)
    n=sum(map(len,table.values()))
    rank.append((100*successes//n,name,successes,n,sum(g[0]['result']=='pass' for g in table.values())))
for pct,name,ok,n,first in sorted(rank,key=lambda x:-x[0]):
    p(f'|{name}|{ok}/{n}|{pct}%|{first}/10|')
p('\nЭто срез задач, а не место в мировом рейтинге. Один ответ Qwen4 меняет результат на 10 п.п. Публичные задачи могли встречаться при обучении. Генерация функций в один ход не проверяет работу с репозиторием, инструментами или длинным диалогом.\n')
p('## По задачам\n')
p('| ID и ответ Qwen4 | Функция | Qwen4 | Полное время, с | Токены ответа | Sonnet 4.6 /5 | GPT-5 mini /5 | DeepSeek /5 | GPT-4 /10 | GPT-3.5 /10 | Code Llama /10 |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for i in ids:
    s=loc[str(i)]
    verdict='OK' if s['result']=='pass' else ('лимит' if s['stop']=='length' else s['result'].split(':')[0])
    counts='|'.join(str(sum(r['result']=='pass' for r in t[str(i)])) for t in rows.values())
    p(f"|[{i}](local-{i}.json)|{data[i]['entry_point']}|{verdict}|{s['seconds']}|{s['tokens']}|{counts}|")
times=[v['seconds'] for v in loc.values()]
p(f"\nВ сумме {sum(times):.1f} с. Медиана {median(times):.1f} с. Время включает обработку запроса и генерацию. Завершений по лимиту — {sum(v['stop']=='length' for v in loc.values())}.")
p('''\n## Что видно в коде

- В №62 функция должна вернуть коэффициенты производной. Для [3, 1, 2, 4, 5] нужен результат [1, 4, 12, 20]. Qwen4 выдала код, вычисляющий [0, 2, 8, 15]. После удаления константы нумерация степеней должна начинаться с единицы.
- В №163 модель исчерпала лимит на рассуждениях о смысле слова digits и не вернула функцию. В зачёт попал только первый ответ. Результат с более высоким лимитом неизвестен.
- В №26 модель использовала Counter и сохранила только числа с частотой один. Это соответствует условию и сохраняет порядок. В №70 применена сортировка и два индекса для попеременного выбора минимума и максимума.

## Влияние ограничения длины

Токенизатор локального чекпойнта применён к видимым ответам за июнь 2026 года. Все 50 решений Claude поместились в 256 токенов, максимум 192. Все 50 ответов DeepSeek тоже, максимум 182. У GPT-5 mini за предел вышли 9 ответов из 50, максимум 329. После механического обрезания всех ответов до 256 токенов и повторного запуска тестов прошли 50, 45 и 42 соответственно. Это проверка чувствительности к длине текста, которая не учитывает скрытые рассуждения, родной токенизатор и изменение поведения модели при заданном лимите. Данные в [budget.json](budget.json).

## Методика и воспроизведение

- Из 164 [задач OpenAI](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf) до просмотра ответов выбраны 10 по random.Random(42).sample(range(164),10) в Python 3.14.4.
- Qwen4 5.3–13.5 GB. Локальный API порта 8765, один новый диалог на каждую задачу, temperature 0, reasoning_effort off, окно 2048, максимум 256 новых токенов. Запрос и весь ответ находятся в local-ID.json. Объяснения в ответе возможны даже с выключенным режимом рассуждений.
- [Архив llm-ast-reliability](https://github.com/jelee0527/llm-ast-reliability/tree/ea6f8fa7ea62556a6ab39af1ee2e2d9497fac3e2) за 9–11 июня 2026 года, только шаблон basic, по пять повторов. GPT-5 mini с лимитом 3000, Claude Sonnet 4.6 и DeepSeek Chat с лимитом 1200. У всех 150 ответов совпали исходные условия HumanEval. Для проверки брали raw_response. Шаблон инструкции похож на локальный, но текст отличается. Разные бюджеты и режимы сэмплирования влияют на результат.
- [Архив James Murdza](https://github.com/jamesmurdza/humaneval-results/tree/5eac7809fcfedaafeef5cea7f0a5b37783e19704). GPT от 18 июля 2023 г., Code Llama от 1 сентября 2023 г. По 10 ответов на задачу, температура 0,2. Инструкции отличаются, лимит токенов архива не выравнивался. Запросов к платным API не было.
- Общий проверяющий скрипт score.py берёт первый полный блок Python либо весь ответ, без ремонта кода и добавления импортов. Запускает оригинальный check в отдельном процессе bubblewrap без сети с лимитами ресурсов. Десять эталонных решений прошли. Сверены все 300 оценок архива 2023 года, расхождений нет. Повторно проверены ещё 150 ответов 2026 года. Результаты отдельных попыток хранятся в JSON по имени модели.
- Для перепроверки в этом каталоге при наличии bubblewrap и prlimit выполните команды ниже. Скрипт run.py пропускает существующие файлы. Для свежего прогона скопируйте run.py и human.jsonl в пустую папку и запустите там при свободном сервере Qwen4.

```bash
python3 fetch.py
python3 modern.py
../../work/.venv/bin/python budget.py
python3 run.py
python3 score.py --cloud
python3 report.py
```
''')
for i in ids:
    doc=json.loads(Path(f'local-{i}.json').read_text())
    answer=doc['response']['choices'][0]['message']['content']
    p(f"\n### {i} · {data[i]['entry_point']}\n\n{loc[str(i)]['result']}\n\n````text\n{answer}\n````\n")
Path('REPORT.md').write_text('\n'.join(lines))
print('\n'.join(lines[:22]))
