import os
import re
import json
import html
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional
from contextlib import asynccontextmanager

import bcrypt
import jwt
from fastapi import FastAPI, HTTPException, Depends, Header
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
CHAT_MODEL = _clean_env("GEMINI_CHAT_MODEL") or "gemini-2.5-flash-lite"
EMBED_MODEL = _clean_env("GEMINI_EMBED_MODEL") or "gemini-embedding-001"
JWT_SECRET = _clean_env("JWT_SECRET")
APP_URL = _clean_env("APP_URL").rstrip("/")
TOKEN_HOURS = int(_clean_env("TOKEN_HOURS", "24") or "24")

CANDIDATE_CHAT_MODELS = list(
    dict.fromkeys(
        [
            m
            for m in [
                _clean_env("GEMINI_CHAT_MODEL"),
                "gemini-2.5-flash-lite",
                "gemini-2.5-flash",
                "gemini-2.0-flash-lite",
                "gemini-2.0-flash",
                "gemini-1.5-flash-8b",
                "gemini-1.5-flash",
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


app = FastAPI(title=APP_NAME, version="2.2.0", lifespan=lifespan)

allowed_origins = [o for o in [APP_URL, "http://localhost:8000", "http://127.0.0.1:8000"] if o]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https://.*\.vercel\.app$",
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-Embed-Key", "X-Admin-Key"],
)


def require_config():
    if not DATABASE_URL:
        raise HTTPException(503, "Set DATABASE_URL in Vercel environment variables.")
    if not JWT_SECRET:
        raise HTTPException(503, "Set JWT_SECRET in Vercel environment variables.")


def make_token(seller_id: int):
    return jwt.encode(
        {"sub": str(seller_id), "exp": datetime.now(timezone.utc) + timedelta(hours=TOKEN_HOURS)},
        JWT_SECRET,
        algorithm="HS256",
    )


def current_user(authorization: Optional[str] = Header(None)):
    require_config()
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Please log in or create an account first.")
    try:
        payload = jwt.decode(authorization[7:], JWT_SECRET, algorithms=["HS256"])
        sid = int(payload["sub"])
    except Exception:
        raise HTTPException(401, "Your session is invalid or expired. Please log in again.")
    seller = query("SELECT id,name,email FROM sellers WHERE id=%s", (sid,), one=True)
    if not seller:
        raise HTTPException(401, "Seller account not found.")
    return seller


def seller_store(store_id: int, seller):
    store = query("SELECT * FROM stores WHERE id=%s AND seller_id=%s", (store_id, seller["id"]), one=True)
    if not store:
        raise HTTPException(404, "Store not found.")
    return store


def hash_password(password):
    if len(password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters.")
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password, hashed):
    try:
        return bcrypt.checkpw(password.encode(), hashed.encode())
    except Exception:
        return False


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
        except Exception:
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


class Signup(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str
    password: str = Field(min_length=8, max_length=200)
    store_name: str = Field(default="My Store", max_length=120)


class Login(BaseModel):
    email: str
    password: str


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


@app.post("/api/auth/signup")
def signup(data: Signup):
    require_config()
    init_db()
    email = data.email.strip().lower()
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        raise HTTPException(400, "Enter a valid email address.")
    existing = query("SELECT id FROM sellers WHERE email=%s", (email,), one=True)
    if existing:
        raise HTTPException(409, "An account with this email already exists. Please log in.")
    seller = query(
        "INSERT INTO sellers(name,email,password_hash) VALUES(%s,%s,%s) RETURNING id,name,email",
        (data.name.strip(), email, hash_password(data.password)),
        one=True,
    )
    key = secrets.token_urlsafe(32)
    query("INSERT INTO stores(seller_id,name,embed_key) VALUES(%s,%s,%s)", (seller["id"], data.store_name.strip() or "My Store", key))
    return {"token": make_token(seller["id"]), "seller": seller}


@app.post("/api/auth/login")
def login(data: Login):
    require_config()
    init_db()
    seller = query("SELECT * FROM sellers WHERE email=%s", (data.email.strip().lower(),), one=True)
    if not seller or not verify_password(data.password, seller["password_hash"]):
        raise HTTPException(401, "Email or password is incorrect.")
    return {"token": make_token(seller["id"]), "seller": {"id": seller["id"], "name": seller["name"], "email": seller["email"]}}


@app.post("/api/auth/logout")
def logout(user=Depends(current_user)):
    return {"success": True, "message": "Logged out."}


@app.get("/api/me")
def me(user=Depends(current_user)):
    init_db()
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
    """NEW: edit a product (for example the price). Old embeddings are deleted and new ones created."""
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
    """NEW: edit a policy and refresh its embeddings."""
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
    """NEW: edit a FAQ and refresh its embeddings."""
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
    """NEW: change order status, tracking number, delivery date, etc. The chatbot reads the latest values."""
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
    """NEW: change ticket status (Open / In Progress / Resolved) or priority."""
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
    store = query("SELECT id,seller_id,name FROM stores WHERE embed_key=%s", (embed_key,), one=True)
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

    if HUMAN_RE.search(data.message):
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
  </style>
</head>
<body>
  <div class="box">
    <header><span><span class="dot"></span>{safe_name} AI Support</span></header>
    <div id="msgs"><div class="m a">Hi! Ask me about products, policies, FAQs, or your order. For order status, send your order number and the email you used at checkout.</div></div>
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
      try {{
        const r = await fetch("/api/chat", {{
          method: "POST",
          headers: {{"Content-Type": "application/json"}},
          body: JSON.stringify({{store_key: STORE_KEY, session_id: SID, message: q}})
        }});
        const j = await r.json();
        addMsg(j.answer || j.detail || "No response.", "a");
      }} catch (err) {{
        addMsg("Network error. Please try again.", "a");
      }}
    }}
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
