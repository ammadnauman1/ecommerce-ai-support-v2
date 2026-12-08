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
DATABASE_URL = os.getenv("DATABASE_URL", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.0-flash")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
JWT_SECRET = os.getenv("JWT_SECRET", "")
APP_URL = os.getenv("APP_URL", "").rstrip("/")
TOKEN_HOURS = int(os.getenv("TOKEN_HOURS", "24"))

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


app = FastAPI(title=APP_NAME, version="2.1.0", lifespan=lifespan)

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

    # If keywords didn't match directly, return top available store facts so user still sees saved knowledge
    all_facts = []
    for p in policies[:2]:
        all_facts.append(f"Policy ({p['title']}): {p['content']}")
    for f in faqs[:2]:
        all_facts.append(f"FAQ ({f['question']}): {f['answer']}")
    for pr in products[:2]:
        all_facts.append(f"Product ({pr['title']}): {pr['description']} — {pr['price']} {pr['currency']}")
    return "\n\n".join(all_facts) if all_facts else None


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
    index_source(
        user["id"],
        store_id,
        "product",
        p["id"],
        f"Product: {p['title']}. Description: {p['description']}. Price: {p['price']} {p['currency']}. Availability: {p['inventory_status']}. Tags: {p['tags']}",
        {"title": p["title"]},
    )
    return p


@app.delete("/api/stores/{store_id}/products/{product_id}")
def delete_product(store_id: int, product_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    query("DELETE FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND source_type='product' AND source_id=%s", (user["id"], store_id, product_id))
    count = query("DELETE FROM products WHERE id=%s AND seller_id=%s AND store_id=%s", (product_id, user["id"], store_id))
    if not count:
        raise HTTPException(404, "Product not found.")
    return {"success": True}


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


@app.delete("/api/stores/{store_id}/policies/{policy_id}")
def delete_policy(store_id: int, policy_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    query("DELETE FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND source_type='policy' AND source_id=%s", (user["id"], store_id, policy_id))
    query("DELETE FROM policies WHERE id=%s AND seller_id=%s AND store_id=%s", (policy_id, user["id"], store_id))
    return {"success": True}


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


@app.delete("/api/stores/{store_id}/faqs/{faq_id}")
def delete_faq(store_id: int, faq_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    query("DELETE FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND source_type='faq' AND source_id=%s", (user["id"], store_id, faq_id))
    query("DELETE FROM faqs WHERE id=%s AND seller_id=%s AND store_id=%s", (faq_id, user["id"], store_id))
    return {"success": True}


@app.get("/api/stores/{store_id}/orders")
def list_orders(store_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    return query("SELECT * FROM orders WHERE seller_id=%s AND store_id=%s ORDER BY id DESC", (user["id"], store_id), all_rows=True)


@app.post("/api/stores/{store_id}/orders")
def add_order(store_id: int, data: OrderIn, user=Depends(current_user)):
    owned_store(user, store_id)
    if data.status not in ["Pending", "Processing", "Shipped", "Delivered", "Cancelled"]:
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
            data.tracking_number,
            data.expected_delivery,
        ),
        one=True,
    )


@app.delete("/api/stores/{store_id}/orders/{order_id}")
def delete_order(store_id: int, order_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    query("DELETE FROM orders WHERE id=%s AND seller_id=%s AND store_id=%s", (order_id, user["id"], store_id))
    return {"success": True}


@app.get("/api/stores/{store_id}/tickets")
def list_tickets(store_id: int, user=Depends(current_user)):
    owned_store(user, store_id)
    return query(
        "SELECT * FROM support_tickets WHERE seller_id=%s AND store_id=%s ORDER BY id DESC",
        (user["id"], store_id),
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

    if data.order_number or data.customer_email:
        if not data.order_number or not data.customer_email:
            answer = "Please provide both your order number and checkout email so I can check your order."
        else:
            order = query(
                """SELECT order_number,items,total,currency,status,tracking_number,expected_delivery
                   FROM orders WHERE seller_id=%s AND store_id=%s AND order_number=%s AND lower(customer_email)=lower(%s)""",
                (sid, stid, data.order_number.strip(), data.customer_email.strip()),
                one=True,
            )
            if not order:
                answer = "No matching order was found for that order number and email."
            else:
                answer = (
                    f"Order {order['order_number']} is currently {order['status']}. "
                    f"Total: {order['total']} {order['currency']}. "
                    f"Tracking: {order['tracking_number'] or 'Pending'}."
                )
    elif re.search(r"\b(human|person|agent|representative|real support)\b", data.message, re.I):
        query("UPDATE chats SET escalated=TRUE,updated_at=now() WHERE id=%s AND seller_id=%s AND store_id=%s", (chat["id"], sid, stid))
        query(
            "INSERT INTO support_tickets(seller_id,store_id,chat_id,subject,message,priority) VALUES(%s,%s,%s,%s,%s,'High')",
            (sid, stid, chat["id"], "Customer requested human support", data.message),
        )
        answer = "I’ve escalated your message to our support team. A specialist will reply shortly."
    else:
        context = retrieve_context(sid, stid, data.message)
        fb_text = fallback_store_answer(sid, stid, data.message)
        facts_parts = []
        if context:
            facts_parts.extend([f"[{r['source_type']}] {r['chunk_text']}" for r in context])
        if fb_text and fb_text not in "\n\n".join(facts_parts):
            facts_parts.append(fb_text)

        if not facts_parts:
            answer = "I don’t have enough information to answer that yet."
        elif not GEMINI_API_KEY:
            answer = "\n\n".join(facts_parts)
        else:
            context_text = "\n\n".join(facts_parts)
            prompt = (
                "You are a helpful ecommerce store support assistant. Answer clearly and concisely using ONLY the store facts below.\n\n"
                f"STORE FACTS:\n{context_text}\n\nCUSTOMER QUESTION: {data.message}"
            )
            try:
                response = gemini_client().models.generate_content(model=CHAT_MODEL, contents=prompt)
                answer = (response.text or "").strip() or "\n\n".join(facts_parts)
            except Exception as exc:
                answer = f"{facts_parts[0]}\n\n(AI note: {str(exc)[:140]})"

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
  </style>
</head>
<body>
  <div class="box">
    <header><span><span class="dot"></span>{safe_name} AI Support</span></header>
    <div id="msgs"><div class="m a">Hi! Ask me about products, policies, FAQs, or order status.</div></div>
    <form id="f">
      <input id="inp" placeholder="Type your question..." required />
      <button type="submit">Send</button>
    </form>
  </div>
  <script>
    const sid = localStorage.getItem("chat_sid") || ("s_" + Math.random().toString(36).slice(2, 10));
    localStorage.setItem("chat_sid", sid);
    const msgs = document.getElementById("msgs");
    const inp = document.getElementById("inp");
    function addMsg(text, cls) {{
      const d = document.createElement("div");
      d.className = "m " + cls;
      d.textContent = text;
      msgs.appendChild(d);
      msgs.scrollTop = msgs.scrollHeight;
    }}
    document.getElementById("f").addEventListener("submit", async (e) => {{
      e.preventDefault();
      const text = inp.value.trim();
      if (!text) return;
      addMsg(text, "u");
      inp.value = "";
      const res = await fetch("/api/chat", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ store_key: "{safe_key}", session_id: sid, message: text }})
      }});
      const data = await res.json();
      addMsg(data.answer || "No response.", "a");
    }});
  </script>
</body>
</html>""")


@app.get("/", response_class=HTMLResponse)
def dashboard_ui():
    return HTMLResponse("""<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PulseCart AI — Ecommerce Knowledge & Support Studio</title>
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
    .auth-card { max-width: 440px; margin: 48px auto; }
    .tabs { display: flex; gap: 8px; margin-bottom: 16px; }
    .tab-btn {
      flex: 1; padding: 9px; border-radius: 10px; border: 1px solid var(--border);
      background: var(--surface-subtle); font-weight: 600; cursor: pointer;
    }
    .tab-btn.active { background: var(--primary); color: #fff; border-color: var(--primary); }
    .hidden { display: none !important; }
    code { background: var(--surface-subtle); padding: 2px 6px; border-radius: 6px; font-size: 12.5px; }
  </style>
</head>
<body>
  <div id="authView" class="content">
    <div class="card auth-card">
      <div class="brand" style="color:var(--ink); border-bottom-color:var(--border); padding-left:0;">
        <div class="brand-badge">P</div>
        <span>PulseCart AI Workspace</span>
      </div>
      <div id="authToast" class="toast"></div>
      <div class="tabs">
        <button type="button" id="tabLogin" class="tab-btn active" onclick="switchAuthTab('login')">Log In</button>
        <button type="button" id="tabSignup" class="tab-btn" onclick="switchAuthTab('signup')">Create Account</button>
      </div>
      <form id="loginForm" onsubmit="handleLogin(event)">
        <div style="margin-bottom:12px;">
          <label>Email</label>
          <input type="email" id="loginEmail" required placeholder="seller@store.com" />
        </div>
        <div style="margin-bottom:16px;">
          <label>Password</label>
          <input type="password" id="loginPassword" required placeholder="••••••••" />
        </div>
        <button type="submit" class="btn" style="width:100%; justify-content:center;">Sign In to Workspace</button>
      </form>
      <form id="signupForm" class="hidden" onsubmit="handleSignup(event)">
        <div style="margin-bottom:12px;">
          <label>Your Name</label>
          <input type="text" id="signupName" required placeholder="Your Name" />
        </div>
        <div style="margin-bottom:12px;">
          <label>Email</label>
          <input type="email" id="signupEmail" required placeholder="seller@store.com" />
        </div>
        <div style="margin-bottom:12px;">
          <label>Store Name</label>
          <input type="text" id="signupStore" value="My Store" required />
        </div>
        <div style="margin-bottom:16px;">
          <label>Password (min 8 chars)</label>
          <input type="password" id="signupPassword" minlength="8" required placeholder="Create a strong password" />
        </div>
        <button type="submit" class="btn" style="width:100%; justify-content:center;">Create Account & Store</button>
      </form>
    </div>
  </div>

  <div id="appView" class="app-shell hidden">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-badge">P</div>
        <span>PulseCart AI</span>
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
          <h1>Seller Workspace</h1>
          <p id="sellerMeta">Loading account...</p>
        </div>
        <div class="topbar-right">
          <div style="min-width:200px;">
            <select id="storeSelect" onchange="onStoreChange()"></select>
          </div>
          <button class="btn-ghost" onclick="openNewStorePrompt()">+ Add Store</button>
          <button class="btn-ghost" onclick="logout()">Log Out</button>
        </div>
      </header>

      <main class="content">
        <div id="toast" class="toast"></div>

        <section id="sec-overview" class="sec">
          <div class="stats-grid" id="statsGrid"></div>
          <div class="card">
            <h2>Quick Knowledge & Support Status</h2>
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
              <iframe id="widgetPreview" style="width:100%; max-width:420px; height:470px; border:0; border-radius:16px;"></iframe>
            </div>
          </div>
        </section>
      </main>
    </div>
  </div>

  <script>
    let token = localStorage.getItem("token") || "";
    let stores = [];
    let activeStoreId = null;

    function showToast(msg, isErr = false, targetId = "toast") {
      const el = document.getElementById(targetId);
      el.textContent = msg;
      el.className = "toast " + (isErr ? "err" : "ok");
      clearTimeout(el._t);
      el._t = setTimeout(() => { el.className = "toast"; }, 4500);
    }

    function switchAuthTab(tab) {
      document.getElementById("tabLogin").classList.toggle("active", tab === "login");
      document.getElementById("tabSignup").classList.toggle("active", tab === "signup");
      document.getElementById("loginForm").classList.toggle("hidden", tab !== "login");
      document.getElementById("signupForm").classList.toggle("hidden", tab !== "signup");
    }

    async function api(path, opts = {}) {
      const headers = Object.assign({ "Content-Type": "application/json" }, opts.headers || {});
      if (token) headers["Authorization"] = "Bearer " + token;
      const res = await fetch(path, Object.assign({}, opts, { headers }));
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        if (res.status === 401) logout(false);
        throw new Error(data.detail || data.message || ("Request failed (" + res.status + ")"));
      }
      return data;
    }

    async function handleLogin(e) {
      e.preventDefault();
      try {
        const data = await api("/api/auth/login", {
          method: "POST",
          body: JSON.stringify({
            email: document.getElementById("loginEmail").value,
            password: document.getElementById("loginPassword").value
          })
        });
        token = data.token;
        localStorage.setItem("token", token);
        await bootApp();
      } catch (err) {
        showToast(err.message, true, "authToast");
      }
    }

    async function handleSignup(e) {
      e.preventDefault();
      try {
        const data = await api("/api/auth/signup", {
          method: "POST",
          body: JSON.stringify({
            name: document.getElementById("signupName").value,
            email: document.getElementById("signupEmail").value,
            store_name: document.getElementById("signupStore").value,
            password: document.getElementById("signupPassword").value
          })
        });
        token = data.token;
        localStorage.setItem("token", token);
        await bootApp();
      } catch (err) {
        showToast(err.message, true, "authToast");
      }
    }

    function logout(notify = true) {
      token = "";
      localStorage.removeItem("token");
      document.getElementById("appView").classList.add("hidden");
      document.getElementById("authView").classList.remove("hidden");
      if (notify) showToast("Logged out.", false, "authToast");
    }

    async function bootApp() {
      if (!token) {
        document.getElementById("authView").classList.remove("hidden");
        document.getElementById("appView").classList.add("hidden");
        return;
      }
      try {
        const meData = await api("/api/me");
        document.getElementById("authView").classList.add("hidden");
        document.getElementById("appView").classList.remove("hidden");
        document.getElementById("sellerMeta").textContent = meData.seller.name + " · " + meData.seller.email;
        stores = meData.stores || [];
        const sel = document.getElementById("storeSelect");
        sel.innerHTML = stores.map(s => `<option value="${s.id}">${escapeHtml(s.name)}</option>`).join("");
        activeStoreId = stores.length ? stores[0].id : null;
        if (activeStoreId) await refreshAll();
      } catch (err) {
        logout(false);
        showToast(err.message, true, "authToast");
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
        document.getElementById("embedSnippet").textContent = `<iframe src="${url}" width="400" height="470" style="border:0;border-radius:16px;"></iframe>`;
        document.getElementById("widgetPreview").src = url;
      }
    }

    async function loadStats() {
      const st = await api(`/api/stores/${activeStoreId}/analytics`);
      document.getElementById("statsGrid").innerHTML = [
        ["Products", st.products],
        ["Policies", st.policies],
        ["FAQs", st.faqs],
        ["Orders", st.orders],
        ["Chats", st.chats],
        ["Open Tickets", st.open_tickets]
      ].map(([k, v]) => `<div class="stat-box"><div class="stat-label">${k}</div><div class="stat-val">${v ?? 0}</div></div>`).join("");
    }

    async function loadProducts() {
      const rows = await api(`/api/stores/${activeStoreId}/products`);
      const box = document.getElementById("productsList");
      if (!rows.length) { box.textContent = "No records yet."; return; }
      box.innerHTML = `<table><thead><tr><th>Title</th><th>Price</th><th>Stock</th><th>Action</th></tr></thead><tbody>` +
        rows.map(r => `<tr>
          <td><strong>${escapeHtml(r.title)}</strong><br><span style="color:var(--muted);font-size:12px;">${escapeHtml(r.description)}</span></td>
          <td>${r.price ?? "-"} ${escapeHtml(r.currency || "")}</td>
          <td><span class="pill">${escapeHtml(r.inventory_status || "")}</span></td>
          <td><button class="btn-danger" onclick="delItem('products', ${r.id})">Delete</button></td>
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
      const box = document.getElementById("policiesList");
      if (!rows.length) { box.textContent = "No records yet."; return; }
      box.innerHTML = `<table><thead><tr><th>Title</th><th>Details</th><th>Action</th></tr></thead><tbody>` +
        rows.map(r => `<tr>
          <td><strong>${escapeHtml(r.title)}</strong></td>
          <td>${escapeHtml(r.content)}</td>
          <td><button class="btn-danger" onclick="delItem('policies', ${r.id})">Delete</button></td>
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
      const box = document.getElementById("faqsList");
      if (!rows.length) { box.textContent = "No records yet."; return; }
      box.innerHTML = `<table><thead><tr><th>Question</th><th>Answer</th><th>Action</th></tr></thead><tbody>` +
        rows.map(r => `<tr>
          <td><strong>${escapeHtml(r.question)}</strong></td>
          <td>${escapeHtml(r.answer)}</td>
          <td><button class="btn-danger" onclick="delItem('faqs', ${r.id})">Delete</button></td>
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
      const box = document.getElementById("ordersList");
      if (!rows.length) { box.textContent = "No records yet."; return; }
      box.innerHTML = `<table><thead><tr><th>Order #</th><th>Customer</th><th>Total</th><th>Status</th><th>Action</th></tr></thead><tbody>` +
        rows.map(r => `<tr>
          <td><strong>${escapeHtml(r.order_number)}</strong></td>
          <td>${escapeHtml(r.customer_email)}</td>
          <td>${r.total ?? 0} ${escapeHtml(r.currency || "")}</td>
          <td><span class="pill">${escapeHtml(r.status)}</span></td>
          <td><button class="btn-danger" onclick="delItem('orders', ${r.id})">Delete</button></td>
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

    async function loadTickets() {
      const rows = await api(`/api/stores/${activeStoreId}/tickets`);
      const box = document.getElementById("ticketsList");
      if (!rows.length) { box.textContent = "No records yet."; return; }
      box.innerHTML = `<table><thead><tr><th>Subject</th><th>Message</th><th>Priority</th><th>Status</th></tr></thead><tbody>` +
        rows.map(r => `<tr>
          <td><strong>${escapeHtml(r.subject)}</strong></td>
          <td>${escapeHtml(r.message)}</td>
          <td>${escapeHtml(r.priority)}</td>
          <td><span class="pill">${escapeHtml(r.status)}</span></td>
        </tr>`).join("") + `</tbody></table>`;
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

    bootApp();
  </script>
</body>
</html>""")
