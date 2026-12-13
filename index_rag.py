"""
Скрипт индексации 3 файлов базы знаний по ML в PostgreSQL (pgvector).
Запуск: python index_rag.py
"""

import os
import requests
import psycopg2

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"

OLLAMA_SESSION = requests.Session()
OLLAMA_SESSION.trust_env = False

DB_CONFIG = dict(
    host=os.environ.get("PGHOST", "localhost"),
    port=int(os.environ.get("PGPORT", "5432")),
    dbname=os.environ.get("PGDATABASE", "ragdb"),
    user=os.environ.get("PGUSER", "raguser"),
    password=os.environ.get("PGPASSWORD", ""),
    connect_timeout=3,
)

def get_embedding(text: str):
    clean = " ".join(text.split())
    res = OLLAMA_SESSION.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": clean},
        timeout=60
    )
    res.raise_for_status()
    return res.json()["embedding"]

def init_postgres_table():
    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            # Пересоздаём таблицу, поскольку в старой схеме векторы имели 4096 измерений
            cur.execute("DROP TABLE IF EXISTS documents;")
            cur.execute("""
                CREATE TABLE documents (
                    id SERIAL PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    chunk_number INTEGER NOT NULL,
                    embedding VECTOR(768)
                );
            """)
    print("[PostgreSQL] Таблица documents пересоздана с векторной размерностью 768.")

def create_vector_index():
    try:
        with psycopg2.connect(**DB_CONFIG) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE INDEX IF NOT EXISTS documents_embedding_hnsw ON documents USING hnsw (embedding vector_cosine_ops);")
        print("[PostgreSQL] HNSW векторный индекс успешно создан.")
    except Exception as e:
        print(f"[PostgreSQL Index Note] {e}")

def index_all_knowledge_files():
    kb_dir = os.path.join(os.path.dirname(__file__), "knowledge")
    files = [f for f in os.listdir(kb_dir) if f.endswith(".txt")]
    
    total_chunks = 0
    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            for fname in sorted(files):
                fpath = os.path.join(kb_dir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()
                
                sections = [s.strip() for s in content.split("\n\n") if len(s.strip()) > 30]
                for idx, sec in enumerate(sections):
                    emb = get_embedding(sec)
                    emb_str = "[" + ",".join(str(x) for x in emb) + "]"
                    cur.execute(
                        """
                        INSERT INTO documents (title, content, chunk_number, embedding)
                        VALUES (%s, %s, %s, %s::vector)
                        """,
                        (fname, sec, idx + 1, emb_str)
                    )
                    total_chunks += 1
                print(f"[OK] Проиндексирован файл {fname}: {len(sections)} чанков")

    print(f"\nВсего успешно загружено {total_chunks} чанков в PostgreSQL (pgvector)!")

if __name__ == "__main__":
    try:
        init_postgres_table()
        index_all_knowledge_files()
        create_vector_index()
    except Exception as e:
        print(f"[PostgreSQL Error] {e}")
        print("База PostgreSQL не запущена или недоступна. В local WebUI автоматически работает встроенный векторный поиск по тем же 3 файлам.")
