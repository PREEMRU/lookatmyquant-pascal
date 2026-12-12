# Qwen4 Compact на GTX 1070 • Python

13 декабря 2026 г. • LookAtMyQuant c833894 • stock, BF16 KV, greedy, без инструментов

## Рейтинг на десяти задачах HumanEval

Сортировка по доле решений, которые прошли все тесты своей задачи. За каждую задачу модель получает одинаковый вес. В последней колонке только ответ №1 по порядку в архиве или единственный ответ Qwen4.

| Модель | Пройдено | Доля | Только №1 |
|---|---:|---:|---:|
|Claude Sonnet 4.6|50/50|100%|10/10|
|GPT-5 mini|49/50|98%|10/10|
|GPT-4|98/100|98%|9/10|
|DeepSeek Chat|45/50|90%|9/10|
|GPT-3.5 Turbo|85/100|85%|9/10|
|Qwen4-35B-A3B Compact|8/10|80%|8/10|
|Code Llama 34B Instruct|44/100|44%|4/10|

Это срез задач, а не место в мировом рейтинге. Один ответ Qwen4 меняет результат на 10 п.п. Публичные задачи могли встречаться при обучении. Генерация функций в один ход не проверяет работу с репозиторием, инструментами или длинным диалогом.

## По задачам

| ID и ответ Qwen4 | Функция | Qwen4 | Полное время, с | Токены ответа | Sonnet 4.6 /5 | GPT-5 mini /5 | DeepSeek /5 | GPT-4 /10 | GPT-3.5 /10 | Code Llama /10 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|[163](local-163.json)|generate_integers|лимит|132.45|256|5|4|0|8|0|0|
|[28](local-28.json)|concatenate|OK|43.07|28|5|5|5|10|10|10|
|[6](local-6.json)|parse_nested_parens|OK|90.48|108|5|5|5|10|10|0|
|[70](local-70.json)|strange_sort_list|OK|93.37|105|5|5|5|10|7|4|
|[62](local-62.json)|derivative|AssertionError|55.62|30|5|5|5|10|10|0|
|[57](local-57.json)|monotonic|OK|99.29|144|5|5|5|10|10|10|
|[35](local-35.json)|max_element|OK|78.72|97|5|5|5|10|10|10|
|[26](local-26.json)|remove_duplicates|OK|86.78|118|5|5|5|10|10|0|
|[139](local-139.json)|special_factorial|OK|66.7|66|5|5|5|10|8|0|
|[22](local-22.json)|filter_integers|OK|60.21|48|5|5|5|10|10|10|

В сумме 806.7 с. Медиана 82.8 с. Время включает обработку запроса и генерацию. Завершений по лимиту — 1.

## Что видно в коде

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


### 163 · generate_integers

SyntaxError: invalid character '→' (U+2192)

````text
Looking at this problem, I need to:
1. Handle the case where `a > b` by swapping them
2. Iterate through the range and collect even digits (single digits 0-9 that are even)

Wait, let me re-examine the examples:
- `generate_integers(2, 8)` → `[2, 4, 6, 8]` — these are the even numbers between 2 and 8
- `generate_integers(10, 14)` → `[]` — 10 and 14 are even but not single digits? No...

Actually, re-reading: "even digits" means even numbers in the range. But `generate_integers(10, 14)` returns `[]` — that's odd since 10 and 12 and 14 are even.

Wait — "even digits" means numbers whose digits are all even? No. Let me reconsider: maybe it means numbers where every digit is even. 10 has digits 1 and 3 — 1 is odd. 12 has 1 and 2 — 1 is odd. 14 has 1 and 4 —
````


### 28 · concatenate

pass

````text
```python
from typing import List


def concatenate(strings: List[str]) -> str:
    return ''.join(strings)
```
````


### 6 · parse_nested_parens

pass

````text
```python
from typing import List


def parse_nested_parens(paren_string: str) -> List[int]:
    result = []
    for group in paren_string.split():
        max_depth = 0
        current = 0
        for ch in group:
            if ch == '(':
                current += 1
                max_depth = max(max_depth, current)
            elif ch == ')':
                current -= 1
        result.append(max_depth)
    return result
```
````


### 70 · strange_sort_list

pass

````text
```python
def strange_sort_list(lst):
    sorted_list = sorted(lst)
    result = []
    left = 0
    right = len(sorted_list) - 1
    take_min = True
    while left <= right:
        if take_min:
            result.append(sorted_list[left])
            left += 1
        else:
            result.append(sorted_list[right])
            right -= 1
        take_min = not take_min
    return result
```
````


### 62 · derivative

AssertionError

````text
```python
def derivative(xs: list):
    return [i * x for i, x in enumerate(xs[1:])]
```
````


### 57 · monotonic

pass

````text
```python
def monotonic(l: list):
    """Return True is list elements are monotonically increasing or decreasing.
    >>> monotonic([1, 2, 4, 20])
    True
    >>> monotonic([1, 20, 4, 10])
    False
    >>> monotonic([4, 1, 0, -10])
    True
    """
    return all(l[i] <= l[i + 1] for i in range(len(l) - 1)) or all(l[i] >= l[i + 1] for i in range(len(l) - 1))
```
````


### 35 · max_element

pass

````text
```python
def max_element(l: list):
    """Return maximum element in the list.
    >>> max_element([1, 2, 3])
    3
    >>> max_element([5, 3, -5, 2, -3, 3, 9, 0, 123, 1, -10])
    123
    """
    return max(l)
```
````


### 26 · remove_duplicates

pass

````text
```python
from typing import List
from collections import Counter


def remove_duplicates(numbers: List[int]) -> List[int]:
    """ From a list of integers, remove all elements that occur more than once.
    Keep order of elements left the same as in the input.
    >>> remove_duplicates([1, 2, 3, 2, 4])
    [1, 3, 4]
    """
    counts = Counter(numbers)
    return [n for n in numbers if counts[n] == 1]
```
````


### 139 · special_factorial

pass

````text
```python
def special_factorial(n):
    result = 1
    for i in range(1, n + 1):
        fact = 1
        for j in range(1, i + 1):
            fact *= j
        result *= fact
    return result
```
````


### 22 · filter_integers

pass

````text
```python
from typing import List, Any


def filter_integers(values: List[Any]) -> List[int]:
    return [v for v in values if isinstance(v, int) and not isinstance(v, bool)]
```
````
