import os
import re
import json
import html
import secrets
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row
from pgvector.psycopg import register_vector
from google import genai
from google.genai import types

APP_NAME = "Ecommerce Intelligent Support & Knowledge Pipeline"


def _clean_env(key: str, default: str = "") -> str:
    val = os.getenv(key, default)
    if not val:
        return ""
    return val.strip().strip('"').strip("'").strip()


DATABASE_URL = _clean_env("DATABASE_URL")
GEMINI_API_KEY = _clean_env("GEMINI_API_KEY")
CHAT_MODEL = _clean_env("GEMINI_CHAT_MODEL") or "gemini-3.5-flash-lite"
EMBED_MODEL = _clean_env("GEMINI_EMBED_MODEL") or "gemini-embedding-001"
APP_URL = _clean_env("APP_URL").rstrip("/")

CANDIDATE_CHAT_MODELS = list(
    dict.fromkeys(
        [
            m
            for m in [
                _clean_env("GEMINI_CHAT_MODEL"),
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash",
            ]
            if m
        ]
    )
)

NO_INFO = "I don’t have enough information to answer that."
SECURITY_MSG = "For security, I can’t share order details. Please provide your order number and the email used at checkout."
ORDER_STATUSES = ["Pending", "Processing", "Shipped", "Delivered", "Cancelled"]

pool = None
_pool_error = None


def _configure_conn(conn):
    try:
        register_vector(conn)
    except Exception:
        pass


def db_pool():
    global pool, _pool_error
    if not DATABASE_URL:
        raise HTTPException(503, "DATABASE_URL is not configured.")
    if pool is None:
        try:
            pool = ConnectionPool(
                conninfo=DATABASE_URL,
                min_size=1,
                max_size=5,
                open=True,
                configure=_configure_conn,
                kwargs={
                    "autocommit": True,
                    "row_factory": dict_row,
                    "prepare_threshold": None,
                },
            )
        except Exception as exc:
            _pool_error = str(exc)
            raise HTTPException(503, f"Database connection failed: {_pool_error}")
    return pool


def query(sql, params=(), one=False, all_rows=False):
    try:
        with db_pool().connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                if one:
                    return cur.fetchone()
                if all_rows:
                    return cur.fetchall()
                return cur.rowcount
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f"Database operation failed: {str(exc)}")


def init_db():
    if not DATABASE_URL:
        return
    ddl = [
        "CREATE EXTENSION IF NOT EXISTS vector",
        """CREATE TABLE IF NOT EXISTS sellers(
           id BIGSERIAL PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL,
           password_hash TEXT NOT NULL, created_at TIMESTAMPTZ DEFAULT now())""",
        """CREATE TABLE IF NOT EXISTS stores(
           id BIGSERIAL PRIMARY KEY, seller_id BIGINT NOT NULL REFERENCES sellers(id) ON DELETE CASCADE,
           name TEXT NOT NULL, domain TEXT, embed_key TEXT UNIQUE NOT NULL,
           shop_domain TEXT, shop_token TEXT, shop_scopes TEXT, connected_at TIMESTAMPTZ,
           last_sync_at TIMESTAMPTZ, created_at TIMESTAMPTZ DEFAULT now(),
           UNIQUE(id,seller_id))""",
        """CREATE TABLE IF NOT EXISTS products(
           id BIGSERIAL PRIMARY KEY, seller_id BIGINT NOT NULL, store_id BIGINT NOT NULL,
           title TEXT NOT NULL, description TEXT DEFAULT '', price NUMERIC(12,2),
           currency TEXT DEFAULT 'USD', inventory_status TEXT DEFAULT 'In Stock',
           image_url TEXT, product_url TEXT, tags TEXT DEFAULT '',
           source TEXT DEFAULT 'manual', external_id TEXT,
           created_at TIMESTAMPTZ DEFAULT now(), updated_at TIMESTAMPTZ DEFAULT now(),
           FOREIGN KEY(store_id,seller_id) REFERENCES stores(id,seller_id) ON DELETE CASCADE)""",
        """CREATE TABLE IF NOT EXISTS policies(
           id BIGSERIAL PRIMARY KEY, seller_id BIGINT NOT NULL, store_id BIGINT NOT NULL,
           title TEXT NOT NULL, content TEXT NOT NULL, source TEXT DEFAULT 'manual',
           created_at TIMESTAMPTZ DEFAULT now(), updated_at TIMESTAMPTZ DEFAULT now(),
           FOREIGN KEY(store_id,seller_id) REFERENCES stores(id,seller_id) ON DELETE CASCADE)""",
        """CREATE TABLE IF NOT EXISTS faqs(
           id BIGSERIAL PRIMARY KEY, seller_id BIGINT NOT NULL, store_id BIGINT NOT NULL,
           question TEXT NOT NULL, answer TEXT NOT NULL,
           created_at TIMESTAMPTZ DEFAULT now(), updated_at TIMESTAMPTZ DEFAULT now(),
           FOREIGN KEY(store_id,seller_id) REFERENCES stores(id,seller_id) ON DELETE CASCADE)""",
        """CREATE TABLE IF NOT EXISTS orders(
           id BIGSERIAL PRIMARY KEY, seller_id BIGINT NOT NULL, store_id BIGINT NOT NULL,
           customer_name TEXT DEFAULT '', customer_email TEXT NOT NULL, order_number TEXT NOT NULL,
           items JSONB DEFAULT '[]'::jsonb, total NUMERIC(12,2) DEFAULT 0,
           currency TEXT DEFAULT 'USD', status TEXT DEFAULT 'Pending',
           tracking_number TEXT, expected_delivery DATE, is_demo BOOLEAN DEFAULT TRUE,
           external_id TEXT, created_at TIMESTAMPTZ DEFAULT now(), updated_at TIMESTAMPTZ DEFAULT now(),
           FOREIGN KEY(store_id,seller_id) REFERENCES stores(id,seller_id) ON DELETE CASCADE,
           UNIQUE(store_id,order_number))""",
        """CREATE TABLE IF NOT EXISTS knowledge_chunks(
           id BIGSERIAL PRIMARY KEY, seller_id BIGINT NOT NULL, store_id BIGINT NOT NULL,
           source_type TEXT NOT NULL, source_id BIGINT NOT NULL, chunk_text TEXT NOT NULL,
           embedding vector(768), metadata JSONB DEFAULT '{}'::jsonb,
           created_at TIMESTAMPTZ DEFAULT now(),
           FOREIGN KEY(store_id,seller_id) REFERENCES stores(id,seller_id) ON DELETE CASCADE)""",
        """CREATE TABLE IF NOT EXISTS chats(
           id BIGSERIAL PRIMARY KEY, seller_id BIGINT NOT NULL, store_id BIGINT NOT NULL,
           session_id TEXT NOT NULL, status TEXT DEFAULT 'open',
           escalated BOOLEAN DEFAULT FALSE, created_at TIMESTAMPTZ DEFAULT now(),
           updated_at TIMESTAMPTZ DEFAULT now(),
           FOREIGN KEY(store_id,seller_id) REFERENCES stores(id,seller_id) ON DELETE CASCADE)""",
        """CREATE TABLE IF NOT EXISTS chat_messages(
           id BIGSERIAL PRIMARY KEY, seller_id BIGINT NOT NULL, store_id BIGINT NOT NULL,
           chat_id BIGINT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
           role TEXT NOT NULL, message TEXT NOT NULL, created_at TIMESTAMPTZ DEFAULT now(),
           FOREIGN KEY(store_id,seller_id) REFERENCES stores(id,seller_id) ON DELETE CASCADE)""",
        """CREATE TABLE IF NOT EXISTS support_tickets(
           id BIGSERIAL PRIMARY KEY, seller_id BIGINT NOT NULL, store_id BIGINT NOT NULL,
           chat_id BIGINT REFERENCES chats(id) ON DELETE SET NULL,
           customer_email TEXT DEFAULT '', subject TEXT NOT NULL, message TEXT NOT NULL,
           priority TEXT DEFAULT 'Normal', status TEXT DEFAULT 'Open',
           created_at TIMESTAMPTZ DEFAULT now(), updated_at TIMESTAMPTZ DEFAULT now(),
           FOREIGN KEY(store_id,seller_id) REFERENCES stores(id,seller_id) ON DELETE CASCADE)""",
        "CREATE INDEX IF NOT EXISTS products_store_idx ON products(seller_id,store_id)",
        "CREATE INDEX IF NOT EXISTS policies_store_idx ON policies(seller_id,store_id)",
        "CREATE INDEX IF NOT EXISTS chunks_store_idx ON knowledge_chunks(seller_id,store_id)",
        "CREATE INDEX IF NOT EXISTS orders_lookup_idx ON orders(store_id,order_number,customer_email)",
        "CREATE INDEX IF NOT EXISTS chats_store_idx ON chats(seller_id,store_id,updated_at DESC)",
        "CREATE INDEX IF NOT EXISTS tickets_store_idx ON support_tickets(seller_id,store_id,status,priority)",
    ]
    try:
        with db_pool().connection() as conn:
            with conn.cursor() as cur:
                for stmt in ddl:
                    cur.execute(stmt)
                try:
                    register_vector(conn)
                except Exception:
                    pass
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app):
    init_db()
    yield


app = FastAPI(title=APP_NAME, version="2.4.0", lifespan=lifespan)

allowed_origins = [o for o in [APP_URL, "http://localhost:8000", "http://127.0.0.1:8000"] if o]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https://.*\.vercel\.app$",
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-Embed-Key"],
)


# ---------- single-owner mode (no login) ----------
def require_config():
    if not DATABASE_URL:
        raise HTTPException(503, "Set DATABASE_URL in Vercel environment variables.")


def current_user():
    """No login: the oldest seller row is the owner. It is created automatically if none exists."""
    require_config()
    init_db()
    seller = query("SELECT id,name,email FROM sellers ORDER BY id LIMIT 1", one=True)
    if not seller:
        query(
            "INSERT INTO sellers(name,email,password_hash) VALUES('Owner','owner@local','-') ON CONFLICT (email) DO NOTHING"
        )
        seller = query("SELECT id,name,email FROM sellers ORDER BY id LIMIT 1", one=True)
    return seller


def seller_store(store_id: int, seller):
    store = query("SELECT * FROM stores WHERE id=%s AND seller_id=%s", (store_id, seller["id"]), one=True)
    if not store:
        raise HTTPException(404, "Store not found.")
    return store


def gemini_client():
    if not GEMINI_API_KEY:
        raise HTTPException(503, "Gemini is not configured. Set GEMINI_API_KEY.")
    return genai.Client(api_key=GEMINI_API_KEY)


def generate_ai_reply(prompt: str) -> Optional[str]:
    if not GEMINI_API_KEY:
        return None
    client = gemini_client()
    for model_name in CANDIDATE_CHAT_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            text = (getattr(response, "text", None) or "").strip()
            if text:
                return text
        except Exception as exc:
            print(f"Gemini error ({model_name}): {exc}", flush=True)
            continue
    return None


def chunks(text_value, max_chars=900):
    paras = re.split(r"(?<=[.!?])\s+|\n+", text_value.strip())
    result, current = [], ""
    for p in paras:
        p = p.strip()
        if not p:
            continue
        if len(current) + len(p) + 1 > max_chars and current:
            result.append(current)
            current = ""
        if len(p) > max_chars:
            for start in range(0, len(p), max_chars):
                result.append(p[start : start + max_chars])
        else:
            current = (current + " " + p).strip()
    if current:
        result.append(current)
    return result or [text_value[:max_chars]]


def embed_text(text_value):
    response = gemini_client().models.embed_content(
        model=EMBED_MODEL,
        contents=text_value,
        config=types.EmbedContentConfig(output_dimensionality=768),
    )
    return response.embeddings[0].values


def index_source(seller_id, store_id, source_type, source_id, text_value, metadata=None):
    """Delete old embeddings of this item and create new ones (used after add AND update)."""
    if not GEMINI_API_KEY:
        return
    try:
        query(
            "DELETE FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND source_type=%s AND source_id=%s",
            (seller_id, store_id, source_type, source_id),
        )
        for part in chunks(text_value):
            vector = embed_text(part)
            query(
                """INSERT INTO knowledge_chunks
                   (seller_id,store_id,source_type,source_id,chunk_text,embedding,metadata)
                   VALUES(%s,%s,%s,%s,%s,%s,%s::jsonb)""",
                (seller_id, store_id, source_type, source_id, part, vector, json.dumps(metadata or {})),
            )
    except Exception:
        pass


def product_text(p):
    return f"Product: {p['title']}. Description: {p['description']}. Price: {p['price']} {p['currency']}. Availability: {p['inventory_status']}. Tags: {p['tags']}"


def retrieve_context(seller_id, store_id, question, limit=7):
    if not GEMINI_API_KEY:
        return []
    try:
        vector = embed_text(question)
        rows = query(
            """SELECT source_type,source_id,chunk_text,metadata
               FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND embedding IS NOT NULL
               ORDER BY embedding <=> %s::vector LIMIT %s""",
            (seller_id, store_id, vector, limit),
            all_rows=True,
        )
        return rows or []
    except Exception:
        return []


def fallback_store_answer(seller_id, store_id, question):
    q_words = [w.lower() for w in re.findall(r"[a-zA-Z0-9]{3,}", question)]
    policies = query(
        "SELECT title, content FROM policies WHERE seller_id=%s AND store_id=%s ORDER BY id DESC LIMIT 10",
        (seller_id, store_id),
        all_rows=True,
    ) or []
    faqs = query(
        "SELECT question, answer FROM faqs WHERE seller_id=%s AND store_id=%s ORDER BY id DESC LIMIT 10",
        (seller_id, store_id),
        all_rows=True,
    ) or []
    products = query(
        "SELECT title, description, price, currency, inventory_status FROM products WHERE seller_id=%s AND store_id=%s ORDER BY id DESC LIMIT 10",
        (seller_id, store_id),
        all_rows=True,
    ) or []

    scored = []
    for p in policies:
        blob = f"{p['title']} {p['content']}".lower()
        score = sum(1 for w in q_words if w in blob)
        if score > 0:
            scored.append((score, f"Policy ({p['title']}): {p['content']}"))
    for f in faqs:
        blob = f"{f['question']} {f['answer']}".lower()
        score = sum(1 for w in q_words if w in blob)
        if score > 0:
            scored.append((score, f"FAQ ({f['question']}): {f['answer']}"))
    for pr in products:
        blob = f"{pr['title']} {pr['description']}".lower()
        score = sum(1 for w in q_words if w in blob)
        if score > 0:
            scored.append(
                (
                    score,
                    f"Product ({pr['title']}): {pr['description']} — {pr['price']} {pr['currency']} ({pr['inventory_status']})",
                )
            )

    scored.sort(key=lambda x: x[0], reverse=True)
    if scored:
        return "\n\n".join([item[1] for item in scored[:3]])

    all_facts = []
    for p in policies[:2]:
        all_facts.append(f"Policy ({p['title']}): {p['content']}")
    for f in faqs[:2]:
        all_facts.append(f"FAQ ({f['question']}): {f['answer']}")
    for pr in products[:2]:
        all_facts.append(f"Product ({pr['title']}): {pr['description']} — {pr['price']} {pr['currency']}")
    return "\n\n".join(all_facts) if all_facts else None


# ---------- order helpers (privacy: order number AND email must both match) ----------
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
ORDER_WORD_RE = re.compile(r"\b(order|package|parcel|shipment|delivery|tracking)\b", re.I)
STATUS_RE = re.compile(r"\b(status|track\w*|where is|where's|when (will|does|is)|arrive|shipped|delivered|eta|my order)\b", re.I)
HUMAN_RE = re.compile(r"\b(human|person|agent|representative|real support)\b", re.I)


def norm_order(n):
    return (n or "").strip().lstrip("#").lower()


def extract_email(text_value):
    found = EMAIL_RE.findall(text_value or "")
    return found[-1].lower() if found else None


def extract_order_candidates(text_value):
    t = EMAIL_RE.sub(" ", text_value or "")
    return {norm_order(tok) for tok in re.findall(r"#?[A-Za-z0-9][A-Za-z0-9\-]*", t) if any(c.isdigit() for c in tok)}


def format_order(o):
    items = o.get("items") or []
    parts = []
    for i in items:
        if isinstance(i, dict):
            parts.append(f"{i.get('quantity', 1)} x {i.get('name') or i.get('title') or 'Item'}")
        else:
            parts.append(str(i))
    lines = [
        f"Here are the details for order {o['order_number']}:",
        f"- Status: {o['status']}",
        f"- Items: {', '.join(parts) or 'Not available'}",
        f"- Total: {o['total']} {o['currency']}",
        f"- Tracking number: {o['tracking_number']}" if o.get("tracking_number") else "- Tracking: not available yet",
    ]
    if o.get("expected_delivery"):
        lines.append(f"- Expected delivery: {o['expected_delivery'].strftime('%d %b %Y')}")
    return "\n".join(lines)


class StoreCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    domain: Optional[str] = None


class ProductIn(BaseModel):
    title: str
    description: str = ""
    price: Optional[float] = None
    currency: str = "USD"
    inventory_status: str = "In Stock"
    image_url: Optional[str] = None
    product_url: Optional[str] = None
    tags: str = ""


class PolicyIn(BaseModel):
    title: str
    content: str


class FAQIn(BaseModel):
    question: str
    answer: str


class OrderIn(BaseModel):
    customer_name: str = ""
    customer_email: str
    order_number: str
    items: list = []
    total: float = 0
    currency: str = "USD"
    status: str = "Pending"
    tracking_number: Optional[str] = None
    expected_delivery: Optional[str] = None


class OrderUpdate(BaseModel):
    customer_name: Optional[str] = None
    customer_email: Optional[str] = None
    order_number: Optional[str] = None
    items: Optional[list] = None
    total: Optional[float] = None
    currency: Optional[str] = None
    status: Optional[str] = None
    tracking_number: Optional[str] = None
    expected_delivery: Optional[str] = None


class TicketUpdate(BaseModel):
    status: Optional[str] = None
    priority: Optional[str] = None


class ChatIn(BaseModel):
    store_key: str
    session_id: str
    message: str
    order_number: Optional[str] = None
    customer_email: Optional[str] = None


def owned_store(seller, store_id):
    return seller_store(store_id, seller)


@app.get("/health")
@app.get("/api/health")
def health():
    init_db()
    if not DATABASE_URL:
        return {"status": "degraded", "database": "not_configured", "message": "Set DATABASE_URL."}
    try:
        query("SELECT 1 AS ok", one=True)
        return {"status": "ok", "database": "connected", "pgvector": "extension configured"}
    except Exception as exc:
        return JSONResponse(status_code=503, content={"status": "error", "database": str(exc)})


@app.get("/api/me")
def me(user=Depends(current_user)):
    stores = query(
        "SELECT id,name,domain,shop_domain,connected_at,last_sync_at,embed_key FROM stores WHERE seller_id=%s ORDER BY id",
        (user["id"],),
        all_rows=True,
    )
    if not stores:
        key = secrets.token_urlsafe(32)
        created = query(
            "INSERT INTO stores(seller_id,name,embed_key) VALUES(%s,%s,%s) RETURNING id,name,domain,shop_domain,connected_at,last_sync_at,embed_key",
            (user["id"], "My Store", key),
            one=True,
        )
        stores = [created]
    return {"seller": user, "stores": stores}


@app.post("/api/stores")
def create_store(data: StoreCreate, user=Depends(current_user)):
    key = secrets.token_urlsafe(32)
    return query(
        "INSERT INTO stores(seller_id,name,domain,embed_key) VALUES(%s,%s,%s,%s) RETURNING id,name,domain,embed_key",
        (user["id"], data.name.strip(), data.domain, key),
        one=True,
    )


# ---------------- products ----------------
@app.get("/api/stores/{store_id}/products")
def list_products(store_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    return query("SELECT * FROM products WHERE seller_id=%s AND store_id=%s ORDER BY id DESC", (user["id"], store_id), all_rows=True)


@app.post("/api/stores/{store_id}/products")
def add_product(store_id: int, data: ProductIn, user=Depends(current_user)):
    owned_store(user, store_id)
    p = query(
        """INSERT INTO products(seller_id,store_id,title,description,price,currency,inventory_status,image_url,product_url,tags)
           VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *""",
        (
            user["id"],
            store_id,
            data.title.strip(),
            data.description,
            data.price,
            (data.currency or "USD").upper(),
            data.inventory_status or "In Stock",
            data.image_url,
            data.product_url,
            data.tags,
        ),
        one=True,
    )
    index_source(user["id"], store_id, "product", p["id"], product_text(p), {"title": p["title"]})
    return p


@app.put("/api/stores/{store_id}/products/{product_id}")
def update_product(store_id: int, product_id: int, data: ProductIn, user=Depends(current_user)):
    """Edit a product (for example the price). Old embeddings are deleted and new ones created."""
    owned_store(user, store_id)
    p = query(
        """UPDATE products SET title=%s,description=%s,price=%s,currency=%s,inventory_status=%s,image_url=%s,product_url=%s,tags=%s,updated_at=now()
           WHERE id=%s AND seller_id=%s AND store_id=%s RETURNING *""",
        (
            data.title.strip(),
            data.description,
            data.price,
            (data.currency or "USD").upper(),
            data.inventory_status or "In Stock",
            data.image_url,
            data.product_url,
            data.tags,
            product_id,
            user["id"],
            store_id,
        ),
        one=True,
    )
    if not p:
        raise HTTPException(404, "Product not found.")
    index_source(user["id"], store_id, "product", p["id"], product_text(p), {"title": p["title"]})
    return p


@app.delete("/api/stores/{store_id}/products/{product_id}")
def delete_product(store_id: int, product_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    query("DELETE FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND source_type='product' AND source_id=%s", (user["id"], store_id, product_id))
    count = query("DELETE FROM products WHERE id=%s AND seller_id=%s AND store_id=%s", (product_id, user["id"], store_id))
    if not count:
        raise HTTPException(404, "Product not found.")
    return {"success": True}


# ---------------- policies ----------------
@app.get("/api/stores/{store_id}/policies")
def list_policies(store_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    return query("SELECT * FROM policies WHERE seller_id=%s AND store_id=%s ORDER BY id DESC", (user["id"], store_id), all_rows=True)


@app.post("/api/stores/{store_id}/policies")
def add_policy(store_id: int, data: PolicyIn, user=Depends(current_user)):
    owned_store(user, store_id)
    p = query(
        "INSERT INTO policies(seller_id,store_id,title,content) VALUES(%s,%s,%s,%s) RETURNING *",
        (user["id"], store_id, data.title.strip(), data.content.strip()),
        one=True,
    )
    index_source(user["id"], store_id, "policy", p["id"], f"Policy: {p['title']}. {p['content']}", {"title": p["title"]})
    return p


@app.put("/api/stores/{store_id}/policies/{policy_id}")
def update_policy(store_id: int, policy_id: int, data: PolicyIn, user=Depends(current_user)):
    """Edit a policy and refresh its embeddings."""
    owned_store(user, store_id)
    p = query(
        "UPDATE policies SET title=%s,content=%s,updated_at=now() WHERE id=%s AND seller_id=%s AND store_id=%s RETURNING *",
        (data.title.strip(), data.content.strip(), policy_id, user["id"], store_id),
        one=True,
    )
    if not p:
        raise HTTPException(404, "Policy not found.")
    index_source(user["id"], store_id, "policy", p["id"], f"Policy: {p['title']}. {p['content']}", {"title": p["title"]})
    return p


@app.delete("/api/stores/{store_id}/policies/{policy_id}")
def delete_policy(store_id: int, policy_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    query("DELETE FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND source_type='policy' AND source_id=%s", (user["id"], store_id, policy_id))
    query("DELETE FROM policies WHERE id=%s AND seller_id=%s AND store_id=%s", (policy_id, user["id"], store_id))
    return {"success": True}


# ---------------- FAQs ----------------
@app.get("/api/stores/{store_id}/faqs")
def list_faqs(store_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    return query("SELECT * FROM faqs WHERE seller_id=%s AND store_id=%s ORDER BY id DESC", (user["id"], store_id), all_rows=True)


@app.post("/api/stores/{store_id}/faqs")
def add_faq(store_id: int, data: FAQIn, user=Depends(current_user)):
    owned_store(user, store_id)
    f = query(
        "INSERT INTO faqs(seller_id,store_id,question,answer) VALUES(%s,%s,%s,%s) RETURNING *",
        (user["id"], store_id, data.question.strip(), data.answer.strip()),
        one=True,
    )
    index_source(user["id"], store_id, "faq", f["id"], f"Question: {f['question']}. Answer: {f['answer']}")
    return f


@app.put("/api/stores/{store_id}/faqs/{faq_id}")
def update_faq(store_id: int, faq_id: int, data: FAQIn, user=Depends(current_user)):
    """Edit a FAQ and refresh its embeddings."""
    owned_store(user, store_id)
    f = query(
        "UPDATE faqs SET question=%s,answer=%s,updated_at=now() WHERE id=%s AND seller_id=%s AND store_id=%s RETURNING *",
        (data.question.strip(), data.answer.strip(), faq_id, user["id"], store_id),
        one=True,
    )
    if not f:
        raise HTTPException(404, "FAQ not found.")
    index_source(user["id"], store_id, "faq", f["id"], f"Question: {f['question']}. Answer: {f['answer']}")
    return f


@app.delete("/api/stores/{store_id}/faqs/{faq_id}")
def delete_faq(store_id: int, faq_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    query("DELETE FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND source_type='faq' AND source_id=%s", (user["id"], store_id, faq_id))
    query("DELETE FROM faqs WHERE id=%s AND seller_id=%s AND store_id=%s", (faq_id, user["id"], store_id))
    return {"success": True}


# ---------------- orders ----------------
@app.get("/api/stores/{store_id}/orders")
def list_orders(store_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    return query("SELECT * FROM orders WHERE seller_id=%s AND store_id=%s ORDER BY id DESC", (user["id"], store_id), all_rows=True)


@app.post("/api/stores/{store_id}/orders")
def add_order(store_id: int, data: OrderIn, user=Depends(current_user)):
    owned_store(user, store_id)
    if data.status not in ORDER_STATUSES:
        raise HTTPException(400, "Invalid order status.")
    return query(
        """INSERT INTO orders(seller_id,store_id,customer_name,customer_email,order_number,items,total,currency,status,tracking_number,expected_delivery,is_demo)
           VALUES(%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,TRUE) RETURNING *""",
        (
            user["id"],
            store_id,
            data.customer_name,
            data.customer_email.strip().lower(),
            data.order_number.strip(),
            json.dumps(data.items),
            data.total,
            (data.currency or "USD").upper(),
            data.status,
            data.tracking_number or None,
            data.expected_delivery or None,
        ),
        one=True,
    )


@app.put("/api/stores/{store_id}/orders/{order_id}")
def update_order(store_id: int, order_id: int, data: OrderUpdate, user=Depends(current_user)):
    """Change order status, tracking number, delivery date, etc. The chatbot reads the latest values."""
    owned_store(user, store_id)
    fields = data.model_dump(exclude_unset=True)
    if "status" in fields and fields["status"] not in ORDER_STATUSES:
        raise HTTPException(400, "Invalid order status.")
    if not fields:
        raise HTTPException(400, "Nothing to update.")
    if "customer_email" in fields and fields["customer_email"]:
        fields["customer_email"] = fields["customer_email"].strip().lower()
    if "order_number" in fields and fields["order_number"]:
        fields["order_number"] = fields["order_number"].strip()
    if "currency" in fields and fields["currency"]:
        fields["currency"] = fields["currency"].upper()
    if "expected_delivery" in fields and not fields["expected_delivery"]:
        fields["expected_delivery"] = None
    sets, values = [], []
    for key, val in fields.items():  # keys come from the OrderUpdate model, never from the raw request
        if key == "items":
            sets.append("items=%s::jsonb")
            values.append(json.dumps(val))
        else:
            sets.append(f"{key}=%s")
            values.append(val)
    row = query(
        f"UPDATE orders SET {', '.join(sets)}, updated_at=now() WHERE id=%s AND seller_id=%s AND store_id=%s RETURNING *",
        (*values, order_id, user["id"], store_id),
        one=True,
    )
    if not row:
        raise HTTPException(404, "Order not found.")
    return row


@app.delete("/api/stores/{store_id}/orders/{order_id}")
def delete_order(store_id: int, order_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    query("DELETE FROM orders WHERE id=%s AND seller_id=%s AND store_id=%s", (order_id, user["id"], store_id))
    return {"success": True}


# ---------------- Shopify order sync ----------------
SHOPIFY_SHOP = _clean_env("SHOPIFY_SHOP").lower()  # example: my-store.myshopify.com
SHOPIFY_CLIENT_ID = _clean_env("SHOPIFY_CLIENT_ID")
SHOPIFY_CLIENT_SECRET = _clean_env("SHOPIFY_CLIENT_SECRET")
SHOPIFY_API_VERSION = "2026-10"

SHOPIFY_ORDERS_QUERY = """
{
  orders(first: 50, sortKey: CREATED_AT, reverse: true) {
    nodes {
      id name email cancelledAt displayFulfillmentStatus
      currentTotalPriceSet { shopMoney { amount currencyCode } }
      lineItems(first: 20) { nodes { name quantity } }
      fulfillments(first: 5) { deliveredAt estimatedDeliveryAt trackingInfo(first: 1) { number } }
    }
  }
}
"""


def shopify_post(url, body, headers):
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as res:
            return json.loads(res.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="ignore")[:200]
        print(f"Shopify error {exc.code}: {detail}", flush=True)
        raise HTTPException(502, f"Shopify request failed ({exc.code}). Check Vercel logs.")
    except Exception as exc:
        print(f"Shopify connection error: {exc}", flush=True)
        raise HTTPException(502, "Could not connect to Shopify. Check SHOPIFY_SHOP.")


def shopify_token():
    if not re.fullmatch(r"[a-z0-9][a-z0-9\-]*\.myshopify\.com", SHOPIFY_SHOP):
        raise HTTPException(503, "Set SHOPIFY_SHOP like my-store.myshopify.com")
    if not SHOPIFY_CLIENT_ID or not SHOPIFY_CLIENT_SECRET:
        raise HTTPException(503, "Set SHOPIFY_CLIENT_ID and SHOPIFY_CLIENT_SECRET.")
    form = urllib.parse.urlencode(
        {"grant_type": "client_credentials", "client_id": SHOPIFY_CLIENT_ID, "client_secret": SHOPIFY_CLIENT_SECRET}
    ).encode()
    token = shopify_post(
        f"https://{SHOPIFY_SHOP}/admin/oauth/access_token",
        form,
        {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
    ).get("access_token")
    if not token:
        raise HTTPException(502, "Shopify did not return an access token.")
    return token


def shopify_graphql(token, gql, variables=None):
    result = shopify_post(
        f"https://{SHOPIFY_SHOP}/admin/api/{SHOPIFY_API_VERSION}/graphql.json",
        json.dumps({"query": gql, "variables": variables or {}}).encode(),
        {"Content-Type": "application/json", "X-Shopify-Access-Token": token},
    )
    if result.get("errors"):
        print(f"Shopify GraphQL errors: {result['errors']}", flush=True)
        raise HTTPException(502, f"Shopify: {str(result['errors'])[:200]}")
    return result["data"]


def fetch_shopify_orders():
    return shopify_graphql(shopify_token(), SHOPIFY_ORDERS_QUERY)["orders"]["nodes"]


SHOPIFY_PRODUCTS_QUERY = """
{
  products(first: 50, sortKey: UPDATED_AT, reverse: true, query: "status:active") {
    nodes {
      id title description handle onlineStoreUrl tags totalInventory
      priceRangeV2 { minVariantPrice { amount currencyCode } }
      featuredImage { url }
    }
  }
}
"""
SHOPIFY_POLICIES_QUERY = "{ shop { shopPolicies { title body type } } }"
SHOPIFY_PAGES_QUERY = "{ pages(first: 20) { nodes { id title body } } }"
SHOPIFY_ORDER_FIELDS = """id name email cancelledAt displayFulfillmentStatus
      currentTotalPriceSet { shopMoney { amount currencyCode } }
      lineItems(first: 20) { nodes { name quantity } }
      fulfillments(first: 5) { deliveredAt estimatedDeliveryAt trackingInfo(first: 1) { number } }"""
SHOPIFY_ORDER_LOOKUP = "query($q: String!) { orders(first: 3, query: $q) { nodes { " + SHOPIFY_ORDER_FIELDS + " } } }"


def strip_html(value):
    text_value = re.sub(r"<[^>]+>", " ", value or "")
    return re.sub(r"\s+", " ", html.unescape(text_value)).strip()


def map_shopify_order(o):
    fulfillments = o.get("fulfillments") or []
    state = o.get("displayFulfillmentStatus")
    if o.get("cancelledAt"):
        status = "Cancelled"
    elif state == "FULFILLED" and fulfillments and all(f.get("deliveredAt") for f in fulfillments):
        status = "Delivered"
    elif state == "FULFILLED":
        status = "Shipped"
    elif state in ("IN_PROGRESS", "PARTIALLY_FULFILLED", "PENDING_FULFILLMENT", "SCHEDULED", "ON_HOLD"):
        status = "Processing"
    else:
        status = "Pending"
    tracking = [t["number"] for f in fulfillments for t in (f.get("trackingInfo") or []) if t.get("number")]
    dates = [f["estimatedDeliveryAt"][:10] for f in fulfillments if f.get("estimatedDeliveryAt")]
    money = o["currentTotalPriceSet"]["shopMoney"]
    return {
        "external_id": o["id"],
        "order_number": o["name"],
        "email": (o.get("email") or "").strip().lower(),
        "items": [{"name": i["name"], "quantity": i["quantity"]} for i in o["lineItems"]["nodes"]],
        "total": money["amount"],
        "currency": money["currencyCode"],
        "status": status,
        "tracking": ", ".join(tracking) or None,
        "delivery": max(dates) if dates else None,
    }


def upsert_shopify_order(seller_id, store_id, o):
    # a manually added order with the same number is never overwritten
    return query(
        """INSERT INTO orders(seller_id,store_id,customer_email,order_number,items,total,currency,status,tracking_number,expected_delivery,is_demo,external_id)
           VALUES(%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,FALSE,%s)
           ON CONFLICT(store_id,order_number) DO UPDATE SET
             customer_email=EXCLUDED.customer_email, items=EXCLUDED.items, total=EXCLUDED.total,
             currency=EXCLUDED.currency, status=EXCLUDED.status, tracking_number=EXCLUDED.tracking_number,
             expected_delivery=EXCLUDED.expected_delivery, external_id=EXCLUDED.external_id, updated_at=now()
           WHERE orders.external_id IS NOT NULL""",
        (seller_id, store_id, o["email"], o["order_number"], json.dumps(o["items"]), o["total"],
         o["currency"], o["status"], o["tracking"], o["delivery"], o["external_id"]),
    )


def sync_shopify_orders(seller_id, store_id):
    synced = skipped = 0
    for raw in fetch_shopify_orders():
        o = map_shopify_order(raw)
        if not o["email"]:
            skipped += 1
            continue
        if upsert_shopify_order(seller_id, store_id, o):
            synced += 1
        else:
            skipped += 1
    return {"synced": synced, "skipped": skipped}


def sync_shopify_products(seller_id, store_id):
    nodes = shopify_graphql(shopify_token(), SHOPIFY_PRODUCTS_QUERY)["products"]["nodes"]
    seen = []
    for n in nodes:
        price = (n.get("priceRangeV2") or {}).get("minVariantPrice") or {}
        inv = n.get("totalInventory")
        stock = "Out of Stock" if (inv is not None and inv <= 0) else "In Stock"
        values = (
            n["title"],
            (n.get("description") or "")[:2000],
            price.get("amount"),
            price.get("currencyCode") or "USD",
            stock,
            (n.get("featuredImage") or {}).get("url"),
            n.get("onlineStoreUrl"),
            ", ".join(n.get("tags") or []),
        )
        existing = query(
            "SELECT id FROM products WHERE seller_id=%s AND store_id=%s AND source='shopify' AND external_id=%s",
            (seller_id, store_id, n["id"]),
            one=True,
        )
        if existing:
            p = query(
                """UPDATE products SET title=%s,description=%s,price=%s,currency=%s,inventory_status=%s,image_url=%s,product_url=%s,tags=%s,updated_at=now()
                   WHERE id=%s RETURNING *""",
                (*values, existing["id"]),
                one=True,
            )
        else:
            p = query(
                """INSERT INTO products(title,description,price,currency,inventory_status,image_url,product_url,tags,seller_id,store_id,source,external_id)
                   VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'shopify',%s) RETURNING *""",
                (*values, seller_id, store_id, n["id"]),
                one=True,
            )
        index_source(seller_id, store_id, "product", p["id"], product_text(p), {"title": p["title"]})
        seen.append(n["id"])
    stale = query(
        "SELECT id FROM products WHERE seller_id=%s AND store_id=%s AND source='shopify' AND NOT (external_id = ANY(%s::text[]))",
        (seller_id, store_id, seen),
        all_rows=True,
    ) or []
    for row in stale:
        query("DELETE FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND source_type='product' AND source_id=%s", (seller_id, store_id, row["id"]))
        query("DELETE FROM products WHERE id=%s", (row["id"],))
    return len(nodes)


def _replace_shopify_policies(seller_id, store_id, items, kind):
    """kind is 'policy' or 'page'. Old Shopify rows of that kind are removed, then re-created."""
    prefix = "shopify" if kind == "policy" else "shopify-page"
    old = query(
        "SELECT id FROM policies WHERE seller_id=%s AND store_id=%s AND source=%s",
        (seller_id, store_id, prefix),
        all_rows=True,
    ) or []
    for row in old:
        query("DELETE FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND source_type='policy' AND source_id=%s", (seller_id, store_id, row["id"]))
        query("DELETE FROM policies WHERE id=%s", (row["id"],))
    count = 0
    for title, body in items:
        body = strip_html(body)[:6000]
        if not title or not body:
            continue
        p = query(
            "INSERT INTO policies(seller_id,store_id,title,content,source) VALUES(%s,%s,%s,%s,%s) RETURNING *",
            (seller_id, store_id, title.strip(), body, prefix),
            one=True,
        )
        index_source(seller_id, store_id, "policy", p["id"], f"Policy: {p['title']}. {p['content']}", {"title": p["title"]})
        count += 1
    return count


def sync_shopify_policies(seller_id, store_id):
    data = shopify_graphql(shopify_token(), SHOPIFY_POLICIES_QUERY)
    pols = (data.get("shop") or {}).get("shopPolicies") or []
    return _replace_shopify_policies(seller_id, store_id, [(x.get("title"), x.get("body")) for x in pols], "policy")


def sync_shopify_pages(seller_id, store_id):
    nodes = shopify_graphql(shopify_token(), SHOPIFY_PAGES_QUERY)["pages"]["nodes"]
    return _replace_shopify_policies(seller_id, store_id, [(x.get("title"), x.get("body")) for x in nodes], "page")


def live_shopify_order(seller_id, store_id, email, cands):
    """Ask Shopify directly for the order, so brand-new orders work without pressing sync."""
    if not (SHOPIFY_SHOP and SHOPIFY_CLIENT_ID and SHOPIFY_CLIENT_SECRET):
        return None
    try:
        token = shopify_token()
        for cand in list(cands)[:3]:
            if not re.fullmatch(r"[A-Za-z0-9\-]+", cand):
                continue
            nodes = shopify_graphql(token, SHOPIFY_ORDER_LOOKUP, {"q": f"name:{cand}"})["orders"]["nodes"]
            for raw in nodes:
                o = map_shopify_order(raw)
                if o["email"] == email and norm_order(o["order_number"]) == cand:
                    upsert_shopify_order(seller_id, store_id, o)
                    return query(
                        """SELECT order_number,items,total,currency,status,tracking_number,expected_delivery
                           FROM orders WHERE seller_id=%s AND store_id=%s AND order_number=%s""",
                        (seller_id, store_id, o["order_number"]),
                        one=True,
                    )
    except Exception as exc:
        print(f"Live Shopify lookup failed: {exc}", flush=True)
    return None


@app.post("/api/stores/{store_id}/shopify/sync")
def sync_shopify(store_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    result = sync_shopify_orders(user["id"], store_id)
    query("UPDATE stores SET shop_domain=%s,last_sync_at=now() WHERE id=%s AND seller_id=%s", (SHOPIFY_SHOP, store_id, user["id"]))
    return result


@app.post("/api/stores/{store_id}/shopify/sync-all")
def sync_shopify_all(store_id: int, user=Depends(current_user)):
    """One click: products, store policies, pages and orders come from Shopify. Each part reports its own error."""
    owned_store(user, store_id)
    synced, errors = {}, {}
    steps = [
        ("products", sync_shopify_products),
        ("policies", sync_shopify_policies),
        ("pages", sync_shopify_pages),
        ("orders", sync_shopify_orders),
    ]
    for name, fn in steps:
        try:
            synced[name] = fn(user["id"], store_id)
        except HTTPException as exc:
            errors[name] = str(exc.detail)
        except Exception as exc:
            errors[name] = str(exc)[:150]
    query("UPDATE stores SET shop_domain=%s,last_sync_at=now() WHERE id=%s AND seller_id=%s", (SHOPIFY_SHOP, store_id, user["id"]))
    return {"synced": synced, "errors": errors}


# ---------------- tickets ----------------
@app.get("/api/stores/{store_id}/tickets")
def list_tickets(store_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    return query(
        """SELECT * FROM support_tickets WHERE seller_id=%s AND store_id=%s
           ORDER BY (status='Resolved'), (priority NOT IN ('High','Urgent')), id DESC""",
        (user["id"], store_id),
        all_rows=True,
    )


@app.put("/api/stores/{store_id}/tickets/{ticket_id}")
def update_ticket(store_id: int, ticket_id: int, data: TicketUpdate, user=Depends(current_user)):
    """Change ticket status (Open / In Progress / Resolved) or priority."""
    owned_store(user, store_id)
    if data.status and data.status not in ["Open", "In Progress", "Resolved"]:
        raise HTTPException(400, "Invalid ticket status.")
    t = query(
        """UPDATE support_tickets SET status=COALESCE(%s,status), priority=COALESCE(%s,priority), updated_at=now()
           WHERE id=%s AND seller_id=%s AND store_id=%s RETURNING *""",
        (data.status, data.priority, ticket_id, user["id"], store_id),
        one=True,
    )
    if not t:
        raise HTTPException(404, "Ticket not found.")
    return t


class TicketReply(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


@app.post("/api/stores/{store_id}/tickets/{ticket_id}/reply")
def reply_ticket(store_id: int, ticket_id: int, data: TicketReply, user=Depends(current_user)):
    """Seller (human) replies; the customer sees it in the same chat widget."""
    owned_store(user, store_id)
    text_value = data.message.strip()
    if not text_value:
        raise HTTPException(400, "Reply cannot be empty.")
    t = query(
        "SELECT chat_id FROM support_tickets WHERE id=%s AND seller_id=%s AND store_id=%s",
        (ticket_id, user["id"], store_id),
        one=True,
    )
    if not t or not t["chat_id"]:
        raise HTTPException(404, "No chat found for this ticket.")
    query(
        "INSERT INTO chat_messages(seller_id,store_id,chat_id,role,message) VALUES(%s,%s,%s,'agent',%s)",
        (user["id"], store_id, t["chat_id"], text_value),
    )
    query(
        "UPDATE support_tickets SET status='In Progress', updated_at=now() WHERE id=%s AND seller_id=%s AND store_id=%s",
        (ticket_id, user["id"], store_id),
    )
    return {"success": True}


@app.get("/api/chat/replies")
def chat_replies(store_key: str, session_id: str, after: int = 0):
    """Public: only human replies for this visitor's own chat session."""
    store = get_public_store(store_key)
    return query(
        """SELECT m.id, m.message FROM chat_messages m JOIN chats c ON c.id=m.chat_id
           WHERE c.seller_id=%s AND c.store_id=%s AND c.session_id=%s AND m.role='agent' AND m.id>%s
           ORDER BY m.id""",
        (store["seller_id"], store["id"], session_id, after),
        all_rows=True,
    )


@app.get("/api/stores/{store_id}/analytics")
def analytics(store_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    return query(
        """SELECT
           (SELECT count(*) FROM products WHERE seller_id=%s AND store_id=%s) products,
           (SELECT count(*) FROM policies WHERE seller_id=%s AND store_id=%s) policies,
           (SELECT count(*) FROM faqs WHERE seller_id=%s AND store_id=%s) faqs,
           (SELECT count(*) FROM orders WHERE seller_id=%s AND store_id=%s) orders,
           (SELECT count(*) FROM chats WHERE seller_id=%s AND store_id=%s) chats,
           (SELECT count(*) FROM support_tickets WHERE seller_id=%s AND store_id=%s AND status<>'Resolved') open_tickets""",
        (user["id"], store_id) * 6,
        one=True,
    )


# ---------------- public chat ----------------
def get_public_store(embed_key):
    store = query("SELECT id,seller_id,name,shop_domain FROM stores WHERE embed_key=%s", (embed_key,), one=True)
    if not store:
        raise HTTPException(404, "This store chat link is invalid.")
    return store


@app.post("/api/chat")
def public_chat(data: ChatIn):
    store = get_public_store(data.store_key)
    sid, stid = store["seller_id"], store["id"]
    chat = query("SELECT * FROM chats WHERE seller_id=%s AND store_id=%s AND session_id=%s", (sid, stid, data.session_id), one=True)
    if not chat:
        chat = query("INSERT INTO chats(seller_id,store_id,session_id) VALUES(%s,%s,%s) RETURNING *", (sid, stid, data.session_id), one=True)
    query("INSERT INTO chat_messages(seller_id,store_id,chat_id,role,message) VALUES(%s,%s,%s,'customer',%s)", (sid, stid, chat["id"], data.message))

    # order number + email may come from the message text itself (or from earlier messages in this same chat)
    recent = query(
        "SELECT message FROM chat_messages WHERE chat_id=%s AND role='customer' ORDER BY id DESC LIMIT 6",
        (chat["id"],),
        all_rows=True,
    ) or []
    joined = " ".join(r["message"] for r in recent)
    email = (data.customer_email or "").strip().lower() or extract_email(joined)
    cands = extract_order_candidates(joined)
    if data.order_number:
        cands.add(norm_order(data.order_number))

    open_ticket = query(
        "SELECT id FROM support_tickets WHERE chat_id=%s AND seller_id=%s AND store_id=%s AND status<>'Resolved' ORDER BY id DESC LIMIT 1",
        (chat["id"], sid, stid),
        one=True,
    )
    small = re.sub(r"[^a-z ]", "", data.message.lower()).strip()
    if open_ticket:
        # a human is handling this chat: add the message to the ticket, the bot stays quiet
        query(
            "UPDATE support_tickets SET message = message || %s, updated_at=now() WHERE id=%s",
            ("\nCustomer: " + data.message, open_ticket["id"]),
        )
        answer = "Your message has been sent to our support team."
    elif small in ("hi", "hello", "hey", "salam", "aoa", "assalam o alaikum", "assalamualaikum"):
        answer = "Hello! How can I help you today? You can ask about products, policies or your order."
    elif small in ("thanks", "thank you", "ok", "okay", "shukria"):
        answer = "You’re welcome! Is there anything else I can help with?"
    elif small in ("no", "bye", "no thanks", "goodbye"):
        answer = "Alright. Have a great day!"
    elif HUMAN_RE.search(data.message):
        query("UPDATE chats SET escalated=TRUE,updated_at=now() WHERE id=%s AND seller_id=%s AND store_id=%s", (chat["id"], sid, stid))
        query(
            "INSERT INTO support_tickets(seller_id,store_id,chat_id,customer_email,subject,message,priority) VALUES(%s,%s,%s,%s,%s,%s,'High')",
            (sid, stid, chat["id"], email or "", "Customer requested human support", data.message),
        )
        answer = "I’ve escalated your message to our support team. A specialist will reply shortly."
    else:
        order = None
        if email and cands:
            order = query(
                """SELECT order_number,items,total,currency,status,tracking_number,expected_delivery
                   FROM orders WHERE seller_id=%s AND store_id=%s AND lower(customer_email)=%s
                   AND lower(regexp_replace(order_number,'^#','')) = ANY(%s) LIMIT 1""",
                (sid, stid, email, list(cands)),
                one=True,
            )
        if not order and email and cands and SHOPIFY_SHOP and store.get("shop_domain") == SHOPIFY_SHOP:
            order = live_shopify_order(sid, stid, email, cands)
        order_context = bool(ORDER_WORD_RE.search(joined))
        if order:
            answer = format_order(order)
        elif (ORDER_WORD_RE.search(data.message) and STATUS_RE.search(data.message)) or (email and order_context) or data.order_number:
            answer = SECURITY_MSG
        else:
            context = retrieve_context(sid, stid, data.message)
            fb_text = fallback_store_answer(sid, stid, data.message)
            facts_parts = []
            if context:
                facts_parts.extend([r["chunk_text"] for r in context if r.get("chunk_text")])
            if fb_text and fb_text not in "\n\n".join(facts_parts):
                facts_parts.append(fb_text)

            if not facts_parts:
                answer = NO_INFO
            elif not GEMINI_API_KEY:
                answer = "\n\n".join(facts_parts)
            else:
                context_text = "\n\n".join(facts_parts)
                prompt = (
                    "You are a helpful, polite ecommerce store support assistant. "
                    "Answer clearly and concisely using ONLY the store facts below. "
                    f"If the facts do not contain the answer, reply exactly: {NO_INFO} "
                    "Never invent prices, policies or order details. "
                    "Do not include technical notes or internal tags.\n\n"
                    f"STORE FACTS:\n{context_text}\n\nCUSTOMER QUESTION: {data.message}"
                )
                ai_answer = generate_ai_reply(prompt)
                answer = ai_answer or "\n\n".join(facts_parts)

    query("INSERT INTO chat_messages(seller_id,store_id,chat_id,role,message) VALUES(%s,%s,%s,'assistant',%s)", (sid, stid, chat["id"], answer))
    query("UPDATE chats SET updated_at=now() WHERE id=%s", (chat["id"],))
    return {"answer": answer, "chat_id": chat["id"]}


@app.get("/api/widget/{store_key}", response_class=HTMLResponse)
def widget(store_key: str):
    store = get_public_store(store_key)
    safe_key = html.escape(store_key, quote=True)
    safe_name = html.escape(store["name"], quote=True)
    return HTMLResponse(f"""<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <style>
    body {{ font-family: Inter, system-ui, -apple-system, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
    .box {{ max-width: 400px; margin: 0 auto; background: #fff; border: 1px solid #e2e8f0; border-radius: 16px; overflow: hidden; box-shadow: 0 10px 25px rgba(15,23,42,.08); }}
    header {{ background: linear-gradient(135deg, #4f46e5, #6366f1); color: #fff; padding: 14px 16px; font-weight: 600; display: flex; justify-content: space-between; align-items: center; }}
    .dot {{ width: 8px; height: 8px; border-radius: 999px; background: #4ade80; display: inline-block; margin-right: 6px; }}
    #msgs {{ height: 340px; overflow-y: auto; padding: 14px; background: #f8fafc; display: flex; flex-direction: column; gap: 8px; }}
    .m {{ padding: 10px 12px; border-radius: 12px; max-width: 82%; font-size: 14px; line-height: 1.45; white-space: pre-wrap; }}
    .u {{ background: #4f46e5; color: #fff; align-self: flex-end; border-bottom-right-radius: 4px; }}
    .a {{ background: #fff; color: #0f172a; border: 1px solid #e2e8f0; align-self: flex-start; border-bottom-left-radius: 4px; }}
    form {{ display: flex; gap: 8px; padding: 12px; border-top: 1px solid #e2e8f0; background: #fff; }}
    input {{ flex: 1; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 10px; font-size: 14px; outline: none; }}
    input:focus {{ border-color: #4f46e5; }}
    button {{ background: #4f46e5; color: #fff; border: 0; padding: 10px 16px; border-radius: 10px; font-weight: 600; cursor: pointer; }}
    button:hover {{ background: #4338ca; }}
    .human {{ width: calc(100% - 24px); margin: 0 12px 12px; background: #eef2ff; color: #4338ca; border: 1px solid #c7d2fe; }}
    .human:hover {{ background: #e0e7ff; }}
    .m {{ animation: pop .25s ease-out; }}
    @keyframes pop {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: none; }} }}
    .typing span {{ display: inline-block; width: 6px; height: 6px; margin: 0 2px; border-radius: 999px; background: #94a3b8; animation: blink 1s infinite; }}
    .typing span:nth-child(2) {{ animation-delay: .2s; }}
    .typing span:nth-child(3) {{ animation-delay: .4s; }}
    @keyframes blink {{ 50% {{ opacity: .2; transform: translateY(-3px); }} }}
    .chips {{ display: flex; gap: 6px; padding: 8px 12px 0; flex-wrap: wrap; }}
    .chips button {{ background: #fff; color: #4338ca; border: 1px solid #c7d2fe; border-radius: 999px; padding: 6px 10px; font-size: 12px; }}
    .chips button:hover {{ background: #eef2ff; }}
  </style>
</head>
<body>
  <div class="box">
    <header><span><span class="dot"></span>{safe_name} AI Support</span></header>
    <div id="msgs"><div class="m a">Hi! Ask me about products, policies, FAQs, or your order. For order status, send your order number and the email you used at checkout.</div></div>
    <div class="chips">
      <button type="button" data-q="What is your return policy?">Return policy</button>
      <button type="button" data-q="What products do you have?">Products</button>
      <button type="button" data-q="Where is my order?">Order status</button>
    </div>
    <form id="f">
      <input id="inp" placeholder="Type your question..." autocomplete="off" required />
      <button type="submit">Send</button>
    </form>
    <button class="human" id="hb" type="button">Talk to human</button>
  </div>
  <script>
    const STORE_KEY = {json.dumps(safe_key)};
    let SID = null;
    try {{ SID = localStorage.getItem("sid_" + STORE_KEY); }} catch (e) {{}}
    if (!SID) {{
      SID = "w_" + Math.random().toString(36).slice(2, 12) + Date.now().toString(36);
      try {{ localStorage.setItem("sid_" + STORE_KEY, SID); }} catch (e) {{}}
    }}
    const msgs = document.getElementById("msgs");
    const form = document.getElementById("f");
    const inp = document.getElementById("inp");
    function addMsg(txt, cls) {{
      const d = document.createElement("div");
      d.className = "m " + cls;
      d.textContent = txt;
      msgs.appendChild(d);
      msgs.scrollTop = msgs.scrollHeight;
    }}
    async function send(q) {{
      addMsg(q, "u");
      const typing = document.createElement("div");
      typing.className = "m a typing";
      typing.innerHTML = "<span></span><span></span><span></span>";
      msgs.appendChild(typing);
      msgs.scrollTop = msgs.scrollHeight;
      try {{
        const r = await fetch("/api/chat", {{
          method: "POST",
          headers: {{"Content-Type": "application/json"}},
          body: JSON.stringify({{store_key: STORE_KEY, session_id: SID, message: q}})
        }});
        const j = await r.json();
        typing.remove();
        addMsg(j.answer || j.detail || "No response.", "a");
      }} catch (err) {{
        typing.remove();
        addMsg("Network error. Please try again.", "a");
      }}
    }}
    document.querySelectorAll(".chips button").forEach((b) => b.addEventListener("click", () => send(b.dataset.q)));
    let lastReply = 0, checking = false;
    async function checkReplies() {{
      if (checking || document.hidden) return;
      checking = true;
      try {{
        const qs = new URLSearchParams({{store_key: STORE_KEY, session_id: SID, after: lastReply}});
        const r = await fetch("/api/chat/replies?" + qs);
        if (r.ok) {{
          for (const m of await r.json()) {{
            addMsg("Support team: " + m.message, "a");
            lastReply = m.id;
          }}
        }}
      }} catch (e) {{}}
      checking = false;
    }}
    checkReplies();
    setInterval(checkReplies, 5000);
    form.addEventListener("submit", (e) => {{
      e.preventDefault();
      const q = inp.value.trim();
      if (!q) return;
      inp.value = "";
      send(q);
    }});
    document.getElementById("hb").addEventListener("click", () => send("I want to talk to a human agent"));
  </script>
</body>
</html>""")


# ---------------- seller dashboard (no login) ----------------
@app.get("/", response_class=HTMLResponse)
def dashboard_ui():
    return HTMLResponse("""<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Store Support Dashboard</title>
  <style>
    :root {
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-subtle: #f1f5f9;
      --ink: #0f172a;
      --muted: #64748b;
      --border: #e2e8f0;
      --primary: #4f46e5;
      --primary-hover: #4338ca;
      --primary-soft: #eef2ff;
      --sidebar-bg: #0f172a;
      --sidebar-ink: #cbd5e1;
      --success-bg: #dcfce7;
      --success-ink: #166534;
      --danger-bg: #fee2e2;
      --danger-ink: #991b1b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
    }
    .app-shell { display: flex; min-height: 100vh; }
    .sidebar {
      width: 248px;
      background: var(--sidebar-bg);
      color: var(--sidebar-ink);
      display: flex;
      flex-direction: column;
      padding: 20px 14px;
      gap: 6px;
      flex-shrink: 0;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 8px 10px 18px;
      color: #fff;
      font-weight: 700;
      font-size: 16px;
      border-bottom: 1px solid rgba(255,255,255,.08);
      margin-bottom: 8px;
    }
    .brand-badge {
      width: 32px; height: 32px; border-radius: 10px;
      background: linear-gradient(135deg, #4f46e5, #06b6d4);
      display: grid; place-items: center; font-weight: 800; color: #fff;
    }
    .nav-btn {
      width: 100%; text-align: left; background: transparent; border: 0;
      color: var(--sidebar-ink); padding: 10px 12px; border-radius: 10px;
      font-size: 14px; font-weight: 500; cursor: pointer; transition: .15s;
    }
    .nav-btn:hover { background: rgba(255,255,255,.06); color: #fff; }
    .nav-btn.active { background: var(--primary); color: #fff; font-weight: 600; }
    .main-area { flex: 1; display: flex; flex-direction: column; min-width: 0; }
    .topbar {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 14px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    .topbar-left h1 { margin: 0; font-size: 18px; font-weight: 700; }
    .topbar-left p { margin: 2px 0 0; font-size: 12.5px; color: var(--muted); }
    .topbar-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .content { padding: 24px; max-width: 1120px; width: 100%; margin: 0 auto; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 20px;
      box-shadow: 0 1px 3px rgba(15,23,42,.05);
      margin-bottom: 20px;
    }
    .card h2 { margin: 0 0 14px; font-size: 16px; font-weight: 700; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; }
    .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 18px; }
    .stat-box {
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
    }
    .stat-label { font-size: 12px; color: var(--muted); font-weight: 500; }
    .stat-val { font-size: 22px; font-weight: 700; margin-top: 4px; color: var(--ink); }
    label { display: block; font-size: 12.5px; font-weight: 600; color: #334155; margin-bottom: 6px; }
    input, textarea, select {
      width: 100%; padding: 10px 12px; border: 1px solid #cbd5e1;
      border-radius: 10px; font-size: 14px; background: #fff; color: var(--ink);
      outline: none; transition: .15s;
    }
    input:focus, textarea:focus, select:focus {
      border-color: var(--primary);
      box-shadow: 0 0 0 3px rgba(79,70,229,.12);
    }
    textarea { min-height: 88px; resize: vertical; }
    .btn {
      background: var(--primary); color: #fff; border: 0; padding: 10px 18px;
      border-radius: 10px; font-weight: 600; font-size: 14px; cursor: pointer;
      transition: .15s; display: inline-flex; align-items: center; gap: 6px;
    }
    .btn:hover:not(:disabled) { background: var(--primary-hover); }
    .btn:disabled { opacity: .6; cursor: not-allowed; }
    .btn-ghost {
      background: var(--surface-subtle); color: var(--ink); border: 1px solid var(--border);
      padding: 8px 14px; border-radius: 10px; font-weight: 600; font-size: 13px; cursor: pointer;
    }
    .btn-danger {
      background: var(--danger-bg); color: var(--danger-ink); border: 0;
      padding: 6px 10px; border-radius: 8px; font-weight: 600; font-size: 12px; cursor: pointer;
    }
    .toast {
      padding: 12px 16px; border-radius: 12px; font-size: 13.5px; font-weight: 500;
      margin-bottom: 16px; display: none;
    }
    .toast.ok { display: block; background: var(--success-bg); color: var(--success-ink); border: 1px solid #86efac; }
    .toast.err { display: block; background: var(--danger-bg); color: var(--danger-ink); border: 1px solid #fca5a5; }
    table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
    th, td { text-align: left; padding: 11px 12px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; background: var(--surface-subtle); }
    .pill {
      display: inline-block; padding: 3px 9px; border-radius: 999px;
      font-size: 12px; font-weight: 600; background: var(--primary-soft); color: var(--primary);
    }
    .hidden { display: none !important; }
    .sec { animation: fadeIn .3s ease-out; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
    .stat-box { transition: transform .15s, box-shadow .15s; }
    .stat-box:hover { transform: translateY(-3px); box-shadow: 0 8px 18px rgba(15,23,42,.1); }
    tbody tr:hover { background: var(--primary-soft); }
    code { background: var(--surface-subtle); padding: 2px 6px; border-radius: 6px; font-size: 12.5px; }
    /* ===== animated theme ===== */
    body { transition: background .3s, color .3s; }
    body.dark { --bg:#0b1020; --surface:#151b2e; --surface-subtle:#1d2540; --ink:#e8ecf8; --muted:#97a3c0; --border:#2a3354; --primary-soft:#262b55; }
    body.dark label { color: var(--ink); }
    input, textarea, select { background: var(--surface); color: var(--ink); }
    .sidebar { background: linear-gradient(180deg,#1e1b4b,#0f172a); }
    .nav-btn:hover { transform: translateX(5px); }
    .nav-btn.active { background: linear-gradient(135deg,#6366f1,#8b5cf6); box-shadow: 0 8px 20px rgba(99,102,241,.4); }
    .card { animation: rise .45s ease-out; transition: box-shadow .25s, background .3s; }
    .card:hover { box-shadow: 0 12px 30px rgba(79,70,229,.14); }
    @keyframes rise { from { opacity:0; transform: translateY(16px); } to { opacity:1; transform:none; } }
    .btn { background: linear-gradient(135deg,#4f46e5,#8b5cf6); }
    .btn:hover:not(:disabled) { transform: translateY(-2px); box-shadow: 0 8px 18px rgba(99,102,241,.4); }
    .stat-box { border:0; color:#fff; animation: rise .5s ease-out; }
    .stat-box .stat-label, .stat-box .stat-val { color:#fff; }
    .stat-box:nth-child(1) { background: linear-gradient(135deg,#6366f1,#8b5cf6); }
    .stat-box:nth-child(2) { background: linear-gradient(135deg,#0ea5e9,#2563eb); }
    .stat-box:nth-child(3) { background: linear-gradient(135deg,#10b981,#0d9488); }
    .stat-box:nth-child(4) { background: linear-gradient(135deg,#f59e0b,#ea580c); }
    .stat-box:nth-child(5) { background: linear-gradient(135deg,#ec4899,#be185d); }
    .stat-box:nth-child(6) { background: linear-gradient(135deg,#ef4444,#b91c1c); }
    .bar-row { display:grid; grid-template-columns:100px 1fr 40px; align-items:center; gap:10px; margin:10px 0; font-size:13px; }
    .bar-track { height:12px; background:var(--surface-subtle); border-radius:99px; overflow:hidden; }
    .bar { height:100%; border-radius:99px; background:linear-gradient(90deg,#4f46e5,#06b6d4); transition: width .8s ease; }
    .modal { position:fixed; inset:0; background:rgba(2,6,23,.6); display:grid; place-items:center; z-index:20; padding:16px; }
    .modal .card { width:100%; max-width:440px; max-height:90vh; overflow:auto; margin:0; }
    .modal label { margin-top:10px; }
    .sec table { display:block; overflow-x:auto; }
    @media (max-width: 760px) {
      .app-shell { flex-direction:column; }
      .sidebar { width:100%; flex-direction:row; overflow-x:auto; padding:10px; }
      .sidebar .brand { display:none; }
      .nav-btn { width:auto; white-space:nowrap; }
      .content { padding:14px; }
    }
  </style>
</head>
<body>
  <div id="appView" class="app-shell">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-badge">S</div>
        <span>Support Dashboard</span>
      </div>
      <button class="nav-btn active" data-sec="overview" onclick="openSection('overview', this)">Overview</button>
      <button class="nav-btn" data-sec="products" onclick="openSection('products', this)">Products</button>
      <button class="nav-btn" data-sec="policies" onclick="openSection('policies', this)">Policies</button>
      <button class="nav-btn" data-sec="faqs" onclick="openSection('faqs', this)">FAQs</button>
      <button class="nav-btn" data-sec="orders" onclick="openSection('orders', this)">Orders</button>
      <button class="nav-btn" data-sec="tickets" onclick="openSection('tickets', this)">Support Tickets</button>
      <button class="nav-btn" data-sec="widget" onclick="openSection('widget', this)">Chat Widget</button>
    </aside>

    <div class="main-area">
      <header class="topbar">
        <div class="topbar-left">
          <h1>Ecommerce Intelligent Support &amp; Knowledge Pipeline</h1>
          <p id="sellerMeta">Loading...</p>
        </div>
        <div class="topbar-right">
          <div style="min-width:200px;">
            <select id="storeSelect" onchange="onStoreChange()"></select>
          </div>
          <button class="btn-ghost" onclick="toggleTheme()">🌓 Theme</button>
          <button class="btn-ghost" onclick="openNewStorePrompt()">+ Add Store</button>
        </div>
      </header>

      <main class="content">
        <div id="toast" class="toast"></div>

        <section id="sec-overview" class="sec">
          <div class="stats-grid" id="statsGrid"></div>
          <div class="card">
            <h2>Shopify Store Sync</h2>
            <p style="color:var(--muted); margin:0 0 12px; line-height:1.6;">One click brings products, store policies, pages and orders from your connected Shopify store. The chatbot uses them automatically.</p>
            <button type="button" id="syncAllBtn" class="btn" onclick="syncAll()">Sync Store from Shopify</button>
            <p id="lastSync" style="color:var(--muted); font-size:12.5px; margin:10px 0 0;"></p>
          </div>
          <div class="card">
            <h2>Store Activity</h2>
            <div id="chart" style="margin-bottom:16px;"></div>
            <p style="color:var(--muted); margin:0; line-height:1.6;">
              Add <strong>Products</strong>, <strong>Policies</strong>, <strong>FAQs</strong>, and <strong>Orders</strong>. Saved store facts power the customer AI chat widget.
            </p>
          </div>
        </section>

        <section id="sec-products" class="sec hidden">
          <div class="card">
            <h2>Add Product</h2>
            <form id="productForm" onsubmit="saveProduct(event)">
              <div class="grid-2">
                <div>
                  <label>Title</label>
                  <input id="pTitle" required placeholder="Blue Cotton T-Shirt" />
                </div>
                <div>
                  <label>Price</label>
                  <input id="pPrice" type="number" step="0.01" placeholder="25.00" />
                </div>
                <div>
                  <label>Currency</label>
                  <input id="pCurrency" value="USD" placeholder="USD / PKR" />
                </div>
                <div>
                  <label>Inventory Status</label>
                  <input id="pInventory" value="In Stock" placeholder="In Stock / 10 in stock" />
                </div>
              </div>
              <div style="margin-top:12px;">
                <label>Description</label>
                <textarea id="pDesc" placeholder="Product details, sizing, material, features..."></textarea>
              </div>
              <div style="margin-top:14px;">
                <button type="submit" id="pSaveBtn" class="btn">Save Product</button>
              </div>
            </form>
          </div>
          <div class="card">
            <h2>Saved Products</h2>
            <div id="productsList">No records yet.</div>
          </div>
        </section>

        <section id="sec-policies" class="sec hidden">
          <div class="card">
            <h2>Add Store Policy</h2>
            <form id="policyForm" onsubmit="savePolicy(event)">
              <div style="margin-bottom:12px;">
                <label>Policy Title</label>
                <input id="polTitle" required placeholder="Shipping & Return Policy" />
              </div>
              <div style="margin-bottom:14px;">
                <label>Policy Details</label>
                <textarea id="polContent" required placeholder="Delivery timelines, return window, refund rules..."></textarea>
              </div>
              <button type="submit" id="polSaveBtn" class="btn">Save Policy</button>
            </form>
          </div>
          <div class="card">
            <h2>Saved Policies</h2>
            <div id="policiesList">No records yet.</div>
          </div>
        </section>

        <section id="sec-faqs" class="sec hidden">
          <div class="card">
            <h2>Add FAQ</h2>
            <form id="faqForm" onsubmit="saveFaq(event)">
              <div style="margin-bottom:12px;">
                <label>Question</label>
                <input id="faqQ" required placeholder="Do you offer cash on delivery?" />
              </div>
              <div style="margin-bottom:14px;">
                <label>Answer</label>
                <textarea id="faqA" required placeholder="Yes, cash on delivery is available on eligible orders."></textarea>
              </div>
              <button type="submit" id="faqSaveBtn" class="btn">Save FAQ</button>
            </form>
          </div>
          <div class="card">
            <h2>Saved FAQs</h2>
            <div id="faqsList">No records yet.</div>
          </div>
        </section>

        <section id="sec-orders" class="sec hidden">
          <div class="card">
            <h2>Add Order</h2>
            <form id="orderForm" onsubmit="saveOrder(event)">
              <div class="grid-2">
                <div>
                  <label>Order Number</label>
                  <input id="oNum" required placeholder="ORD-1001" />
                </div>
                <div>
                  <label>Customer Email</label>
                  <input id="oEmail" type="email" required placeholder="buyer@example.com" />
                </div>
                <div>
                  <label>Total</label>
                  <input id="oTotal" type="number" step="0.01" value="0" />
                </div>
                <div>
                  <label>Status</label>
                  <select id="oStatus">
                    <option value="Pending">Pending</option>
                    <option value="Processing">Processing</option>
                    <option value="Shipped">Shipped</option>
                    <option value="Delivered">Delivered</option>
                    <option value="Cancelled">Cancelled</option>
                  </select>
                </div>
              </div>
              <div style="margin-top:14px;">
                <button type="submit" id="oSaveBtn" class="btn">Save Order</button>
              </div>
            </form>
          </div>
          <div class="card">
            <h2>Saved Orders</h2>
            <button type="button" id="shopifyBtn" class="btn" style="margin-bottom:12px;" onclick="syncShopify()">Sync Shopify Orders</button>
            <div id="ordersList">No records yet.</div>
          </div>
        </section>

        <section id="sec-tickets" class="sec hidden">
          <div class="card">
            <h2>Escalated Support Tickets</h2>
            <div id="ticketsList">No records yet.</div>
          </div>
        </section>

        <section id="sec-widget" class="sec hidden">
          <div class="card">
            <h2>Embeddable Customer Chat Widget</h2>
            <p style="color:var(--muted);">Embed this iframe on any storefront:</p>
            <pre style="background:var(--surface-subtle); padding:12px; border-radius:10px; overflow:auto;"><code id="embedSnippet"></code></pre>
            <div style="margin-top:16px;">
              <iframe id="widgetPreview" style="width:100%; max-width:420px; height:630px; border:0; border-radius:16px;"></iframe>
            </div>
          </div>
        </section>
      </main>
    </div>
  </div>

  <script>
    let stores = [];
    let activeStoreId = null;

    function showToast(msg, isErr = false, targetId = "toast") {
      const el = document.getElementById(targetId);
      el.textContent = msg;
      el.className = "toast " + (isErr ? "err" : "ok");
      clearTimeout(el._t);
      el._t = setTimeout(() => { el.className = "toast"; }, 4500);
    }

    async function api(path, opts = {}) {
      const headers = Object.assign({ "Content-Type": "application/json" }, opts.headers || {});
      const res = await fetch(path, Object.assign({}, opts, { headers }));
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || data.message || ("Request failed (" + res.status + ")"));
      return data;
    }

    async function bootApp() {
      try {
        const meData = await api("/api/me");
        document.getElementById("sellerMeta").textContent = "Store owner dashboard";
        stores = meData.stores || [];
        const sel = document.getElementById("storeSelect");
        sel.innerHTML = stores.map(s => `<option value="${s.id}">${escapeHtml(s.name)}</option>`).join("");
        activeStoreId = stores.length ? stores[0].id : null;
        if (activeStoreId) await refreshAll();
      } catch (err) {
        showToast(err.message, true);
      }
    }

    async function onStoreChange() {
      activeStoreId = Number(document.getElementById("storeSelect").value);
      await refreshAll();
    }

    async function openNewStorePrompt() {
      const name = prompt("Enter new store name:");
      if (!name) return;
      try {
        const st = await api("/api/stores", { method: "POST", body: JSON.stringify({ name }) });
        stores.push(st);
        const sel = document.getElementById("storeSelect");
        sel.innerHTML = stores.map(s => `<option value="${s.id}">${escapeHtml(s.name)}</option>`).join("");
        sel.value = st.id;
        activeStoreId = st.id;
        showToast("Store created!");
        await refreshAll();
      } catch (err) {
        showToast(err.message, true);
      }
    }

    function openSection(sec, btn) {
      document.querySelectorAll(".sec").forEach(el => el.classList.add("hidden"));
      document.getElementById("sec-" + sec).classList.remove("hidden");
      document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
      if (btn) btn.classList.add("active");
    }

    function escapeHtml(s) {
      return String(s ?? "").replace(/[&<>"']/g, m => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[m]));
    }

    async function refreshAll() {
      if (!activeStoreId) return;
      await Promise.all([loadStats(), loadProducts(), loadPolicies(), loadFaqs(), loadOrders(), loadTickets()]);
      const st = stores.find(s => Number(s.id) === Number(activeStoreId));
      if (st) {
        const url = `${location.origin}/api/widget/${st.embed_key}`;
        document.getElementById("embedSnippet").textContent = `<iframe src="${url}" width="400" height="630" style="border:0;border-radius:16px;"></iframe>`;
        document.getElementById("widgetPreview").src = url;
      }
    }

    async function loadStats() {
      const st = await api(`/api/stores/${activeStoreId}/analytics`);
      const grid = document.getElementById("statsGrid");
      const key = activeStoreId + JSON.stringify(st);
      if (grid.dataset.key === key) return;   // redraw only when numbers change
      grid.dataset.key = key;
      const data = [["Products", st.products], ["Policies", st.policies], ["FAQs", st.faqs], ["Orders", st.orders], ["Chats", st.chats], ["Open Tickets", st.open_tickets]]
        .map(([k, v]) => [k, Number(v || 0)]);
      grid.innerHTML = data.map(([k]) => `<div class="stat-box"><div class="stat-label">${k}</div><div class="stat-val">0</div></div>`).join("");
      grid.querySelectorAll(".stat-val").forEach((el, i) => countUp(el, data[i][1]));
      const max = Math.max(1, ...data.map(d => d[1]));
      const chart = document.getElementById("chart");
      chart.innerHTML = data.map(([k, v]) => `<div class="bar-row"><span>${k}</span><div class="bar-track"><div class="bar" style="width:0"></div></div><strong>${v}</strong></div>`).join("");
      setTimeout(() => chart.querySelectorAll(".bar").forEach((el, i) => el.style.width = (data[i][1] / max * 100) + "%"), 60);
    }

    async function loadProducts() {
      const rows = await api(`/api/stores/${activeStoreId}/products`);
      CACHE.products = rows;
      const box = document.getElementById("productsList");
      if (!rows.length) { box.textContent = "No records yet."; return; }
      box.innerHTML = `<table><thead><tr><th>Title</th><th>Price</th><th>Stock</th><th>Action</th></tr></thead><tbody>` +
        rows.map(r => `<tr>
          <td><strong>${escapeHtml(r.title)}</strong><br><span style="color:var(--muted);font-size:12px;">${escapeHtml(r.description)}</span></td>
          <td>${r.price ?? "-"} ${escapeHtml(r.currency || "")}</td>
          <td><span class="pill">${escapeHtml(r.inventory_status || "")}</span></td>
          <td><button class="btn-ghost" onclick="editItem('products', ${r.id})">Edit</button> <button class="btn-danger" onclick="delItem('products', ${r.id})">Delete</button></td>
        </tr>`).join("") + `</tbody></table>`;
    }

    async function saveProduct(e) {
      e.preventDefault();
      const btn = document.getElementById("pSaveBtn");
      btn.disabled = true; btn.textContent = "Saving...";
      try {
        const rawPrice = document.getElementById("pPrice").value;
        await api(`/api/stores/${activeStoreId}/products`, {
          method: "POST",
          body: JSON.stringify({
            title: document.getElementById("pTitle").value,
            price: rawPrice === "" ? null : Number(rawPrice),
            currency: document.getElementById("pCurrency").value || "USD",
            inventory_status: document.getElementById("pInventory").value || "In Stock",
            description: document.getElementById("pDesc").value
          })
        });
        document.getElementById("productForm").reset();
        document.getElementById("pCurrency").value = "USD";
        document.getElementById("pInventory").value = "In Stock";
        showToast("Product saved!");
        await Promise.all([loadProducts(), loadStats()]);
      } catch (err) {
        showToast(err.message, true);
      } finally {
        btn.disabled = false; btn.textContent = "Save Product";
      }
    }

    async function loadPolicies() {
      const rows = await api(`/api/stores/${activeStoreId}/policies`);
      CACHE.policies = rows;
      const box = document.getElementById("policiesList");
      if (!rows.length) { box.textContent = "No records yet."; return; }
      box.innerHTML = `<table><thead><tr><th>Title</th><th>Details</th><th>Action</th></tr></thead><tbody>` +
        rows.map(r => `<tr>
          <td><strong>${escapeHtml(r.title)}</strong></td>
          <td>${escapeHtml(r.content)}</td>
          <td><button class="btn-ghost" onclick="editItem('policies', ${r.id})">Edit</button> <button class="btn-danger" onclick="delItem('policies', ${r.id})">Delete</button></td>
        </tr>`).join("") + `</tbody></table>`;
    }

    async function savePolicy(e) {
      e.preventDefault();
      const btn = document.getElementById("polSaveBtn");
      btn.disabled = true; btn.textContent = "Saving...";
      try {
        await api(`/api/stores/${activeStoreId}/policies`, {
          method: "POST",
          body: JSON.stringify({
            title: document.getElementById("polTitle").value,
            content: document.getElementById("polContent").value
          })
        });
        document.getElementById("policyForm").reset();
        showToast("Policy saved!");
        await Promise.all([loadPolicies(), loadStats()]);
      } catch (err) {
        showToast(err.message, true);
      } finally {
        btn.disabled = false; btn.textContent = "Save Policy";
      }
    }

    async function loadFaqs() {
      const rows = await api(`/api/stores/${activeStoreId}/faqs`);
      CACHE.faqs = rows;
      const box = document.getElementById("faqsList");
      if (!rows.length) { box.textContent = "No records yet."; return; }
      box.innerHTML = `<table><thead><tr><th>Question</th><th>Answer</th><th>Action</th></tr></thead><tbody>` +
        rows.map(r => `<tr>
          <td><strong>${escapeHtml(r.question)}</strong></td>
          <td>${escapeHtml(r.answer)}</td>
          <td><button class="btn-ghost" onclick="editItem('faqs', ${r.id})">Edit</button> <button class="btn-danger" onclick="delItem('faqs', ${r.id})">Delete</button></td>
        </tr>`).join("") + `</tbody></table>`;
    }

    async function saveFaq(e) {
      e.preventDefault();
      const btn = document.getElementById("faqSaveBtn");
      btn.disabled = true; btn.textContent = "Saving...";
      try {
        await api(`/api/stores/${activeStoreId}/faqs`, {
          method: "POST",
          body: JSON.stringify({
            question: document.getElementById("faqQ").value,
            answer: document.getElementById("faqA").value
          })
        });
        document.getElementById("faqForm").reset();
        showToast("FAQ saved!");
        await Promise.all([loadFaqs(), loadStats()]);
      } catch (err) {
        showToast(err.message, true);
      } finally {
        btn.disabled = false; btn.textContent = "Save FAQ";
      }
    }

    async function loadOrders() {
      const rows = await api(`/api/stores/${activeStoreId}/orders`);
      CACHE.orders = rows;
      const box = document.getElementById("ordersList");
      if (!rows.length) { box.textContent = "No records yet."; return; }
      box.innerHTML = `<table><thead><tr><th>Order #</th><th>Customer</th><th>Total</th><th>Status</th><th>Action</th></tr></thead><tbody>` +
        rows.map(r => `<tr>
          <td><strong>${escapeHtml(r.order_number)}</strong></td>
          <td>${escapeHtml(r.customer_email)}</td>
          <td>${r.total ?? 0} ${escapeHtml(r.currency || "")}</td>
          <td><span class="pill">${escapeHtml(r.status)}</span></td>
          <td><button class="btn-ghost" onclick="editItem('orders', ${r.id})">Edit</button> <button class="btn-danger" onclick="delItem('orders', ${r.id})">Delete</button></td>
        </tr>`).join("") + `</tbody></table>`;
    }

    async function saveOrder(e) {
      e.preventDefault();
      const btn = document.getElementById("oSaveBtn");
      btn.disabled = true; btn.textContent = "Saving...";
      try {
        await api(`/api/stores/${activeStoreId}/orders`, {
          method: "POST",
          body: JSON.stringify({
            order_number: document.getElementById("oNum").value,
            customer_email: document.getElementById("oEmail").value,
            total: Number(document.getElementById("oTotal").value || 0),
            status: document.getElementById("oStatus").value
          })
        });
        document.getElementById("orderForm").reset();
        showToast("Order saved!");
        await Promise.all([loadOrders(), loadStats()]);
      } catch (err) {
        showToast(err.message, true);
      } finally {
        btn.disabled = false; btn.textContent = "Save Order";
      }
    }

    async function syncShopify() {
      const btn = document.getElementById("shopifyBtn");
      btn.disabled = true; btn.textContent = "Syncing...";
      try {
        const r = await api(`/api/stores/${activeStoreId}/shopify/sync`, { method: "POST" });
        showToast(`Shopify: ${r.synced} orders synced, ${r.skipped} skipped.`);
        await Promise.all([loadOrders(), loadStats()]);
      } catch (err) {
        showToast(err.message, true);
      } finally {
        btn.disabled = false; btn.textContent = "Sync Shopify Orders";
      }
    }

    async function syncAll() {
      const btn = document.getElementById("syncAllBtn");
      btn.disabled = true; btn.textContent = "Syncing... this can take a minute";
      try {
        const r = await api(`/api/stores/${activeStoreId}/shopify/sync-all`, { method: "POST" });
        const s = r.synced || {};
        const errs = Object.entries(r.errors || {});
        const ord = s.orders ? s.orders.synced : 0;
        let msg = `Synced: ${s.products ?? 0} products, ${(s.policies ?? 0) + (s.pages ?? 0)} policies/pages, ${ord} orders.`;
        if (errs.length) msg += " Problems: " + errs.map(([k, v]) => k + " - " + v).join(" | ");
        showToast(msg, errs.length > 0);
        document.getElementById("lastSync").textContent = "Last sync: " + new Date().toLocaleString();
        await refreshAll();
      } catch (err) {
        showToast(err.message, true);
      } finally {
        btn.disabled = false; btn.textContent = "Sync Store from Shopify";
      }
    }

    async function loadTickets() {
      const rows = await api(`/api/stores/${activeStoreId}/tickets`);
      const box = document.getElementById("ticketsList");
      if (!rows.length) { box.textContent = "No records yet."; return; }
      box.innerHTML = `<table><thead><tr><th>Subject</th><th>Message</th><th>Priority</th><th>Status</th><th>Action</th></tr></thead><tbody>` +
        rows.map(r => `<tr>
          <td><strong>${escapeHtml(r.subject)}</strong></td>
          <td style="white-space:pre-wrap;">${escapeHtml(r.message)}</td>
          <td>${escapeHtml(r.priority)}</td>
          <td><span class="pill">${escapeHtml(r.status)}</span></td>
          <td>
            <button class="btn-ghost" onclick="replyTicket(${r.id})">Reply</button>
            <button class="btn-ghost" onclick="resolveTicket(${r.id})">Resolve</button>
          </td>
        </tr>`).join("") + `</tbody></table>`;
    }

    async function replyTicket(id) {
      const message = prompt("Write your reply to the customer:");
      if (!message || !message.trim()) return;
      try {
        await api(`/api/stores/${activeStoreId}/tickets/${id}/reply`, { method: "POST", body: JSON.stringify({ message }) });
        showToast("Reply sent to customer chat.");
        await Promise.all([loadTickets(), loadStats()]);
      } catch (err) {
        showToast(err.message, true);
      }
    }

    async function resolveTicket(id) {
      try {
        await api(`/api/stores/${activeStoreId}/tickets/${id}`, { method: "PUT", body: JSON.stringify({ status: "Resolved" }) });
        showToast("Ticket resolved.");
        await Promise.all([loadTickets(), loadStats()]);
      } catch (err) {
        showToast(err.message, true);
      }
    }

    async function delItem(type, id) {
      try {
        await api(`/api/stores/${activeStoreId}/${type}/${id}`, { method: "DELETE" });
        showToast("Deleted.");
        await refreshAll();
      } catch (err) {
        showToast(err.message, true);
      }
    }

    const CACHE = {};
    const STATUSES = ["Pending", "Processing", "Shipped", "Delivered", "Cancelled"];
    const FIELDS = {
      products: [["title", "Title"], ["price", "Price", "number"], ["currency", "Currency"], ["inventory_status", "Inventory Status"], ["description", "Description", "textarea"]],
      policies: [["title", "Title"], ["content", "Details", "textarea"]],
      faqs: [["question", "Question"], ["answer", "Answer", "textarea"]],
      orders: [["status", "Status", "select"], ["tracking_number", "Tracking Number"], ["expected_delivery", "Expected Delivery", "date"]]
    };

    function editItem(type, id) {
      const row = (CACHE[type] || []).find(r => Number(r.id) === id);
      if (!row) return;
      const modal = document.createElement("div");
      modal.className = "modal";
      modal.innerHTML = `<form class="card"><h2>Edit</h2>` + FIELDS[type].map(([name, label, kind]) => {
        const val = escapeHtml(row[name]);
        let field = `<input name="${name}" type="${kind || "text"}" step="0.01" value="${val}">`;
        if (kind === "textarea") field = `<textarea name="${name}">${val}</textarea>`;
        if (kind === "select") field = `<select name="${name}">` + STATUSES.map(o => `<option ${o === row[name] ? "selected" : ""}>${o}</option>`).join("") + `</select>`;
        return `<label>${label}</label>${field}`;
      }).join("") + `<div style="margin-top:16px;display:flex;gap:8px;"><button class="btn">Save</button><button type="button" class="btn-ghost">Cancel</button></div></form>`;
      document.body.appendChild(modal);
      const storeId = activeStoreId;
      modal.querySelector(".btn-ghost").onclick = () => modal.remove();
      modal.querySelector("form").onsubmit = async (e) => {
        e.preventDefault();
        const values = Object.fromEntries(new FormData(e.target));
        if (type === "products") {
          values.price = values.price === "" ? null : Number(values.price);
          Object.assign(values, { image_url: row.image_url, product_url: row.product_url, tags: row.tags || "" });
        }
        try {
          await api(`/api/stores/${storeId}/${type}/${id}`, { method: "PUT", body: JSON.stringify(values) });
          modal.remove();
          showToast("Updated!");
          await refreshAll();
        } catch (err) {
          showToast(err.message, true);
          modal.remove();
        }
      };
    }

    function countUp(el, target) {
      const start = performance.now();
      (function step(now) {
        const t = Math.max(0, Math.min(1, (now - start) / 700));
        el.textContent = Math.round(target * t);
        if (t < 1) requestAnimationFrame(step);
      })(start);
    }

    function toggleTheme() {
      const dark = document.body.classList.toggle("dark");
      try { localStorage.setItem("theme", dark ? "dark" : "light"); } catch (e) {}
    }
    try { if (localStorage.getItem("theme") === "dark") document.body.classList.add("dark"); } catch (e) {}

    // live updates: new tickets and counts appear without reloading the page
    setInterval(() => {
      if (!activeStoreId || document.hidden) return;
      Promise.all([loadStats(), loadTickets()]).catch(() => {});
    }, 10000);

    bootApp();
  </script>
</body>
</html>""")
