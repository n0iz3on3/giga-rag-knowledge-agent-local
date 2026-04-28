# RAG Knowledge Agent — GigaChat Edition

Локальная версия RAG-агента на базе GigaChat API и ChromaDB. Без внешних зависимостей для эмбеддингов — всё через API Сбера.

## Архитектура

```
┌──────────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Web UI (Flask)  │────▶│   ChromaDB   │────▶│  GigaChat API   │
│  localhost:8788   │     │  (local)     │     │  Embeddings+LLM │
└──────────────────┘     └──────────────┘     └─────────────────┘
```

### Компоненты

- **`server.py`** — Flask-сервер. REST API для загрузки, удаления, поиска документов. Конвертация → чанкинг → ChromaDB → GigaChat.
- **`llm.py`** — Клиент GigaChat API: OAuth-авторизация, chat completions (GigaChat-Pro), embeddings (GigaChat-Embeddings).
- **`static/index.html`** — Веб-интерфейс: загрузка файлов, поиск, markdown-рендеринг ответов.

### Стек

- **Python 3** + Flask
- **ChromaDB** — локальное векторное хранилище (cosine similarity)
- **GigaChat-Pro** — генерация ответов
- **GigaChat-Embeddings** — векторизация документов и запросов
- **markitdown** — конвертация xlsx/pdf → markdown
- **кастомный docx-конвертер** — нумерация Word-документов

## Отличия от основной версии

| | Основная (rag-ui) | GigaChat (rag-ui-local) |
|---|---|---|
| LLM | OpenAI API (proxy) | GigaChat-Pro |
| Embeddings | gbrain (pglite) | GigaChat-Embeddings |
| Хранилище | pglite + pgvector | ChromaDB |
| Порт | 8787 | 8788 |
| Внешние зависимости | gbrain, OpenAI API | GigaChat API |

## Установка

```bash
pip install flask chromadb markitdown
```

## Переменные окружения

```bash
# GigaChat Client Secret (Base64)
export GIGACHAT_CLIENT_SECRET="your-base64-secret"

# Scope (default: GIGACHAT_API_PERS)
export GIGACHAT_SCOPE="GIGACHAT_API_PERS"
```

## Запуск

```bash
python server.py
```

Откроется на http://localhost:8788

## API

### GET /api/documents
Список загруженных документов.

### POST /api/documents
Загрузка документа (multipart/form-data, поле `file`).

### DELETE /api/documents/:id
Удаление документа по ID.

### POST /api/search
Поиск по базе знаний. Body: `{"query": "вопрос"}`. Возвращает `{"query", "answer", "sources"}`.

## Лицензия

MIT
