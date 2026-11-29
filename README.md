# arXiv Hybrid Retrieval

**Scientific literature search with sparse–dense retrieval and neural reranking.**

[![Python](https://img.shields.io/badge/Python-3-blue)](https://www.python.org/) ![MRR](https://img.shields.io/badge/MRR%405-0.94015-brightgreen) ![GPU](https://img.shields.io/badge/GPU-NVIDIA%20L4-76B900)

[English](#english) · [Русский](#русский)

## English

### Overview
An experimental information retrieval pipeline for scientific abstracts. It combines lexical matching with semantic similarity and a neural relevance model, returning ranked papers with identifiers, titles and abstracts. Developed as an educational NLP project at Yandex Practicum.

**98,213 papers · 1,000 evaluation queries · 0.94015 MRR@5 · 99.7% candidate recall**

### Architecture
```mermaid
flowchart TD
 Q[Query] --> S[BM25: top 50]
 Q --> E[BGE query encoder]
 E --> D[FAISS IndexFlatIP: top 50]
 S --> F[RRF candidate fusion]
 D --> F
 F --> R[Cross-Encoder reranking]
 R --> T[Top 5 papers]
```

- **Sparse retrieval:** BM25 over tokenized titles and abstracts.
- **Dense retrieval:** `BAAI/bge-base-en-v1.5`, normalized embeddings, exact inner-product search using FAISS `IndexFlatIP`.
- **Fusion:** reciprocal rank fusion with constant 60; union of 50 candidates from each retriever.
- **Reranking:** `BAAI/bge-reranker-base`, scoring query–document pairs in batches of 16.
- **Evaluation:** MRR@5, candidate recall, error analysis and GPU-synchronized stage profiling.

### Benchmark results

![Retrieval quality comparison](mrr_comparison.png)

[Download aggregate quality metrics (CSV)](metrics.csv) · [Latency statistics (CSV)](latency.csv)
Recorded in Google Colab on NVIDIA L4 (24 GB). 

| Method | MRR@5 |
|---|---:|
| BM25 | 0.880817 |
| Dense (BGE + FAISS) | 0.916017 |
| Hybrid (RRF) | 0.923067 |
| Hybrid + Cross-Encoder | **0.940150** |

| Stage | Mean (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| BM25 | 3.86 | 3.78 | 5.14 |
| Query encoding | 12.66 | 12.55 | 13.50 |
| FAISS | 16.91 | 17.70 | 18.33 |
| RRF | 0.12 | 0.12 | 0.15 |
| Reranking | 835.40 | 828.74 | 1024.21 |

Reranking improves the hybrid baseline by 1.7083 percentage points. The reference document appears in the final top five for 977 of 1,000 queries. Three misses occur during candidate retrieval; twenty occur during ranking. MRR@5 averages the reciprocal rank of the reference document, assigning zero when absent from the top five.

![Latency profile](latency_profile.png)

The sum of mean profiled stage latencies is 868.94 ms per query; reranking accounts for approximately 96.1%. This is not a full end-to-end service latency measurement. The evaluation loop took about 14 minutes 29 seconds. Parameters were fixed before evaluation; future tuning requires a separate validation set.

### Repository layout

```text
retrieval.ipynb       # retrieval and evaluation pipeline
requirements.txt     # Python dependencies
metrics.csv          # aggregate retrieval scores
latency.csv          # aggregate stage timings
mrr_comparison.png   # quality comparison
latency_profile.png   # performance visualization
.gitignore           # local data and artifacts exclusions
```

### Run locally or in Colab
```bash
python -m pip install -r requirements.txt
python -m pip install notebook
mkdir -p data
jupyter notebook retrieval.ipynb
```

```text
 data/dataset.zip
 └── nlp_s3_project/
     ├── arxiv-metadata-s.json  # JSON array: id, title, abstract
     └── test_sample.csv       # id, query (other columns ignored)
```

In Colab, select a GPU runtime, upload the notebook and requirements, install dependencies, and place the authorized archive in `data/dataset.zip` relative to the working directory. Run cells sequentially. Model weights are downloaded on first use. CPU execution is possible but slower. Dependency versions were not captured in the original run; exact reproducibility is not guaranteed.

### Data and publication
The original course dataset, query-level results, embeddings and notebook outputs are intentionally excluded. Redistribution rights have not been verified. Use only data you are authorized to access and process. The reported aggregate metrics come from the original course benchmark; results on another corpus are not directly comparable. This repository does not grant rights to third-party datasets or model weights. No license is asserted for the repository pending author review.

### Next steps
Evaluate smaller reranking candidate pools, mixed precision, compact cross-encoders and batching on a separate validation set. Cache repeated query embeddings where appropriate. This is a research notebook, not a production API.

## Русский

### О проекте
Экспериментальная Retrieval-система для поиска научных статей по заголовкам и аннотациям. Объединяет лексический и семантический поиск с нейросетевым переранжированием. Возвращает идентификаторы, заголовки и аннотации найденных статей. Учебный проект по NLP Яндекс Практикума.

**98 213 статей · 1000 запросов · MRR@5 = 0,94015 · Recall кандидатов = 99,7%**

### Архитектура
```mermaid
flowchart TD
 Q[Query] --> S[BM25: top 50]
 Q --> E[BGE query encoder]
 E --> D[FAISS IndexFlatIP: top 50]
 S --> F[RRF candidate fusion]
 D --> F
 F --> R[Cross-Encoder reranking]
 R --> T[Top 5 papers]
```

- **BM25:** лексический поиск по токенизированным заголовкам и аннотациям.
- **Dense Retrieval:** `BAAI/bge-base-en-v1.5`, нормированные эмбеддинги и точный поиск FAISS `IndexFlatIP`.
- **RRF:** объединение 50 кандидатов каждого метода, константа 60.
- **Cross-Encoder:** `BAAI/bge-reranker-base`, оценка пар запрос–документ, batch size 16.
- **Оценка:** MRR@5, полнота кандидатов, анализ ошибок и профилирование с синхронизацией GPU.


| Method | MRR@5 |
|---|---:|
| BM25 | 0.880817 |
| Dense (BGE + FAISS) | 0.916017 |
| Hybrid (RRF) | 0.923067 |
| Hybrid + Cross-Encoder | **0.940150** |

| Stage | Mean (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| BM25 | 3.86 | 3.78 | 5.14 |
| Query encoding | 12.66 | 12.55 | 13.50 |
| FAISS | 16.91 | 17.70 | 18.33 |
| RRF | 0.12 | 0.12 | 0.15 |
| Reranking | 835.40 | 828.74 | 1024.21 |

Переранжирование улучшает гибридный поиск на 1,7083 п. п. Эталонная статья попала в Top-5 для 977 запросов из 1000. В трёх случаях она отсутствовала среди кандидатов, в двадцати — не вошла в итоговую пятёрку. MRR@5 представляет собой средний обратный ранг эталонной статьи (ноль при отсутствии в Top-5).

![Профиль задержек](latency_profile.png)

Средняя суммарная задержка профилируемых компонентов — 868,94 мс, из которых около 96,1% приходится на переранжирование. Это не полная задержка пользовательской функции. Оценка 1000 запросов заняла около 14 минут 29 секунд. Для дальнейшего подбора параметров необходима отдельная валидационная выборка.

### Структура репозитория

Основной код находится в `retrieval.ipynb`, зависимости — в `requirements.txt`. Файлы `metrics.csv` и `latency.csv` содержат агрегированные результаты, а PNG-файлы — их визуализации. `.gitignore` исключает локальные данные и артефакты.

### Запуск
```bash
python -m pip install -r requirements.txt
python -m pip install notebook
mkdir -p data
jupyter notebook retrieval.ipynb
```

```text
 data/dataset.zip
 └── nlp_s3_project/
     ├── arxiv-metadata-s.json  # JSON array: id, title, abstract
     └── test_sample.csv       # id, query (other columns ignored)
```

В Colab выберите GPU, загрузите ноутбук и файл зависимостей, установите библиотеки и разместите разрешённый архив по указанному пути относительно рабочей директории. Выполните ячейки последовательно. Веса моделей загружаются при первом запуске. На CPU выполнение медленнее. Версии зависимостей исходного эксперимента не зафиксированы, поэтому точная воспроизводимость не гарантируется.

## Experimental Results / Результаты экспериментов
<h3 align="center">Retrieval Quality</h3>

<p align="center">
  <img src="mrr_comparison.png" width="85%" alt="MRR@5 Comparison">
</p>

<h3 align="center">Performance Profiling</h3>

<p align="center">
  <img src="latency_profile.png" width="85%" alt="Latency Profile">
</p>



### Данные и ограничения публикации
Исходный учебный датасет, результаты по отдельным запросам, эмбеддинги и выводы ячеек не включены. Права на распространение данных не проверены. Используйте только данные, к которым у вас есть разрешённый доступ. Приведённые агрегированные метрики относятся к исходному эксперименту и не гарантируются на другом корпусе. Репозиторий не предоставляет прав на сторонние данные и веса моделей. Лицензия на код пока не выбрана.

### Дальнейшее развитие
Сокращение числа кандидатов для переранжирования, FP16, более компактный Cross-Encoder, пакетная обработка и кэширование повторных запросов. Проверять гипотезы следует на отдельной валидационной выборке. Проект представляет собой исследовательский ноутбук, а не готовый production API.
