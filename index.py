import os
import re
import json
import hmac
import html
import time
import base64
import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional, Any
from contextlib import asynccontextmanager

import bcrypt
import jwt
import httpx
from cryptography.fernet import Fernet
from fastapi import FastAPI, Request, HTTPException, Depends, Header
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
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
ENCRYPTION_KEY = os.getenv("ENCRYPTION_KEY", "")
APP_URL = os.getenv("APP_URL", "").rstrip("/")
SHOPIFY_API_KEY = os.getenv("SHOPIFY_API_KEY", "")
SHOPIFY_API_SECRET = os.getenv("SHOPIFY_API_SECRET", "")
SHOPIFY_SCOPES = os.getenv("SHOPIFY_SCOPES", "read_products,read_orders,read_content")
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")
TOKEN_HOURS = int(os.getenv("TOKEN_HOURS", "24"))

pool = None
_pool_error = None

def db_pool():
    global pool, _pool_error
    if not DATABASE_URL:
        raise HTTPException(503, "DATABASE_URL is not configured.")
    if pool is None:
        try:
            pool = ConnectionPool(
                conninfo=DATABASE_URL, min_size=1, max_size=5, open=True,
                kwargs={"autocommit": True, "row_factory": dict_row,
                        "prepare_threshold": None}
            )
        except Exception as exc:
            _pool_error = str(exc)
            raise HTTPException(503, "Database connection could not be established.")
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
        raise HTTPException(500, "A database operation failed.")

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
       currency TEXT DEFAULT 'USD', inventory_status TEXT DEFAULT 'Unknown',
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
    """CREATE TABLE IF NOT EXISTS webhook_events(
       id BIGSERIAL PRIMARY KEY, seller_id BIGINT NOT NULL, store_id BIGINT NOT NULL,
       event_id TEXT NOT NULL, topic TEXT, received_at TIMESTAMPTZ DEFAULT now(),
       UNIQUE(store_id,event_id),
       FOREIGN KEY(store_id,seller_id) REFERENCES stores(id,seller_id) ON DELETE CASCADE)""",
    "CREATE INDEX IF NOT EXISTS products_store_idx ON products(seller_id,store_id)",
    "CREATE INDEX IF NOT EXISTS policies_store_idx ON policies(seller_id,store_id)",
    "CREATE INDEX IF NOT EXISTS chunks_store_idx ON knowledge_chunks(seller_id,store_id)",
    "CREATE INDEX IF NOT EXISTS orders_lookup_idx ON orders(store_id,order_number,customer_email)",
    "CREATE INDEX IF NOT EXISTS chats_store_idx ON chats(seller_id,store_id,updated_at DESC)",
    "CREATE INDEX IF NOT EXISTS tickets_store_idx ON support_tickets(seller_id,store_id,status,priority)"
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
        # Health endpoint reports unavailable database; app can still render setup guidance.
        pass

@asynccontextmanager
async def lifespan(_app):
    init_db()
    yield

app = FastAPI(title=APP_NAME, version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=[APP_URL] if APP_URL else [],
    allow_credentials=True, allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-Embed-Key", "X-Admin-Key"]
)

def require_config():
    if not DATABASE_URL:
        raise HTTPException(503, "Set DATABASE_URL in Vercel environment variables.")
    if not JWT_SECRET:
        raise HTTPException(503, "Set JWT_SECRET in Vercel environment variables.")

def make_token(seller_id: int):
    return jwt.encode({"sub": str(seller_id), "exp": datetime.now(timezone.utc)+timedelta(hours=TOKEN_HOURS)}, JWT_SECRET, algorithm="HS256")

def current_user(authorization: Optional[str] = Header(None)):
    require_config()
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Please log in.")
    try:
        payload = jwt.decode(authorization[7:], JWT_SECRET, algorithms=["HS256"])
        sid = int(payload["sub"])
    except Exception:
        raise HTTPException(401, "Your session is invalid or expired.")
    seller = query("SELECT id,name,email FROM sellers WHERE id=%s", (sid,), one=True)
    if not seller:
        raise HTTPException(401, "Seller account not found.")
    return seller

def seller_store(store_id: int, seller):
    store = query("SELECT * FROM stores WHERE id=%s AND seller_id=%s", (store_id,seller["id"]), one=True)
    if not store:
        raise HTTPException(404, "Store not found.")
    return store

def hash_password(password):
    if len(password) < 10:
        raise HTTPException(400, "Password must be at least 10 characters.")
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
        if not p: continue
        if len(current)+len(p)+1 > max_chars and current:
            result.append(current); current = ""
        if len(p) > max_chars:
            for start in range(0, len(p), max_chars):
                result.append(p[start:start+max_chars])
        else:
            current = (current+" "+p).strip()
    if current: result.append(current)
    return result or [text_value[:max_chars]]

def embed_text(text_value):
    response = gemini_client().models.embed_content(
        model=EMBED_MODEL, contents=text_value,
        config=types.EmbedContentConfig(output_dimensionality=768)
    )
    return response.embeddings[0].values

def index_source(seller_id, store_id, source_type, source_id, text_value, metadata=None):
    """Best-effort knowledge indexing. Product/policy/FAQ always saves even if Gemini fails."""
    if not GEMINI_API_KEY:
        return
    try:
        query("DELETE FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND source_type=%s AND source_id=%s",
              (seller_id, store_id, source_type, source_id))
        for part in chunks(text_value):
            vector = embed_text(part)
            query("""INSERT INTO knowledge_chunks
              (seller_id,store_id,source_type,source_id,chunk_text,embedding,metadata)
              VALUES(%s,%s,%s,%s,%s,%s,%s::jsonb)""",
              (seller_id, store_id, source_type, source_id, part, vector, json.dumps(metadata or {})))
    except Exception:
        pass

def retrieve_context(seller_id, store_id, question, limit=7):
    if not GEMINI_API_KEY:
        return []
    try:
        vector = embed_text(question)
        rows = query("""SELECT source_type,source_id,chunk_text,metadata
            FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector LIMIT %s""",
            (seller_id, store_id, vector, limit), all_rows=True)
        return rows or []
    except Exception:
        return []

def encrypt_token(token):
    if not ENCRYPTION_KEY:
        raise HTTPException(503, "Set ENCRYPTION_KEY to securely store Shopify credentials.")
    try:
        return Fernet(ENCRYPTION_KEY.encode()).encrypt(token.encode()).decode()
    except Exception:
        raise HTTPException(500, "ENCRYPTION_KEY must be a valid Fernet key.")

def decrypt_token(token):
    return Fernet(ENCRYPTION_KEY.encode()).decrypt(token.encode()).decode()

class Signup(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str
    password: str = Field(min_length=10, max_length=200)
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
    inventory_status: str = "Unknown"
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

class TicketReply(BaseModel):
    status: Optional[str] = None
    priority: Optional[str] = None
    reply: Optional[str] = None

def owned_store(seller, store_id):
    return seller_store(store_id, seller)

@app.get("/health")
@app.get("/api/health")
def health():
    if not DATABASE_URL:
        return {"status":"degraded","database":"not_configured","message":"Set DATABASE_URL."}
    try:
        row = query("SELECT 1 AS ok", one=True)
        return {"status":"ok","database":"connected","pgvector":"extension configured"}
    except Exception:
        return JSONResponse(status_code=503, content={"status":"error","database":"unavailable"})

@app.post("/api/auth/signup")
def signup(data: Signup):
    require_config()
    email = data.email.strip().lower()
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        raise HTTPException(400, "Enter a valid email address.")
    try:
        seller = query("INSERT INTO sellers(name,email,password_hash) VALUES(%s,%s,%s) RETURNING id,name,email",
                       (data.name.strip(),email,hash_password(data.password)), one=True)
    except Exception:
        raise HTTPException(409, "An account with this email may already exist.")
    key = secrets.token_urlsafe(32)
    query("INSERT INTO stores(seller_id,name,embed_key) VALUES(%s,%s,%s)", (seller["id"],data.store_name,key))
    return {"token":make_token(seller["id"]),"seller":seller}

@app.post("/api/auth/login")
def login(data: Login):
    require_config()
    seller = query("SELECT * FROM sellers WHERE email=%s", (data.email.strip().lower(),), one=True)
    if not seller or not verify_password(data.password,seller["password_hash"]):
        raise HTTPException(401, "Email or password is incorrect.")
    return {"token":make_token(seller["id"]),"seller":{"id":seller["id"],"name":seller["name"],"email":seller["email"]}}

@app.post("/api/auth/logout")
def logout(user=Depends(current_user)):
    return {"success":True,"message":"You are logged out. Remove the token from this browser."}

@app.get("/api/me")
def me(user=Depends(current_user)):
    stores = query("SELECT id,name,domain,shop_domain,connected_at,last_sync_at,embed_key FROM stores WHERE seller_id=%s ORDER BY id",
                   (user["id"],),all_rows=True)
    return {"seller":user,"stores":stores}

@app.post("/api/stores")
def create_store(data: StoreCreate, user=Depends(current_user)):
    key = secrets.token_urlsafe(32)
    store = query("INSERT INTO stores(seller_id,name,domain,embed_key) VALUES(%s,%s,%s,%s) RETURNING id,name,domain,embed_key",
                  (user["id"],data.name,data.domain,key),one=True)
    return store

@app.get("/api/stores/{store_id}/products")
def list_products(store_id:int,user=Depends(current_user)):
    owned_store(user,store_id)
    return query("SELECT * FROM products WHERE seller_id=%s AND store_id=%s ORDER BY updated_at DESC",
                 (user["id"],store_id),all_rows=True)

@app.post("/api/stores/{store_id}/products")
def add_product(store_id:int,data:ProductIn,user=Depends(current_user)):
    owned_store(user,store_id)
    p=query("""INSERT INTO products(seller_id,store_id,title,description,price,currency,inventory_status,image_url,product_url,tags)
      VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *""",
      (user["id"],store_id,data.title,data.description,data.price,data.currency,data.inventory_status,data.image_url,data.product_url,data.tags),one=True)
    index_source(user["id"],store_id,"product",p["id"],
        f"Product: {p['title']}. Description: {p['description']}. Price: {p['price']} {p['currency']}. Availability: {p['inventory_status']}. Tags: {p['tags']}",
        {"title":p["title"]})
    return p

@app.put("/api/stores/{store_id}/products/{product_id}")
def update_product(store_id:int,product_id:int,data:ProductIn,user=Depends(current_user)):
    owned_store(user,store_id)
    p=query("""UPDATE products SET title=%s,description=%s,price=%s,currency=%s,inventory_status=%s,
      image_url=%s,product_url=%s,tags=%s,updated_at=now()
      WHERE id=%s AND seller_id=%s AND store_id=%s RETURNING *""",
      (data.title,data.description,data.price,data.currency,data.inventory_status,data.image_url,data.product_url,data.tags,product_id,user["id"],store_id),one=True)
    if not p: raise HTTPException(404,"Product not found.")
    index_source(user["id"],store_id,"product",p["id"],
        f"Product: {p['title']}. Description: {p['description']}. Price: {p['price']} {p['currency']}. Availability: {p['inventory_status']}. Tags: {p['tags']}")
    return p

@app.delete("/api/stores/{store_id}/products/{product_id}")
def delete_product(store_id:int,product_id:int,user=Depends(current_user)):
    owned_store(user,store_id)
    query("DELETE FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND source_type='product' AND source_id=%s",(user["id"],store_id,product_id))
    count=query("DELETE FROM products WHERE id=%s AND seller_id=%s AND store_id=%s",(product_id,user["id"],store_id))
    if not count: raise HTTPException(404,"Product not found.")
    return {"success":True}

@app.get("/api/stores/{store_id}/policies")
def list_policies(store_id:int,user=Depends(current_user)):
    owned_store(user,store_id)
    return query("SELECT * FROM policies WHERE seller_id=%s AND store_id=%s ORDER BY updated_at DESC",(user["id"],store_id),all_rows=True)

@app.post("/api/stores/{store_id}/policies")
def add_policy(store_id:int,data:PolicyIn,user=Depends(current_user)):
    owned_store(user,store_id)
    p=query("INSERT INTO policies(seller_id,store_id,title,content) VALUES(%s,%s,%s,%s) RETURNING *",
            (user["id"],store_id,data.title,data.content),one=True)
    index_source(user["id"],store_id,"policy",p["id"],f"Policy: {p['title']}. {p['content']}",{"title":p["title"]})
    return p

@app.put("/api/stores/{store_id}/policies/{policy_id}")
def update_policy(store_id:int,policy_id:int,data:PolicyIn,user=Depends(current_user)):
    owned_store(user,store_id)
    p=query("UPDATE policies SET title=%s,content=%s,updated_at=now() WHERE id=%s AND seller_id=%s AND store_id=%s RETURNING *",
            (data.title,data.content,policy_id,user["id"],store_id),one=True)
    if not p: raise HTTPException(404,"Policy not found.")
    index_source(user["id"],store_id,"policy",p["id"],f"Policy: {p['title']}. {p['content']}")
    return p

@app.delete("/api/stores/{store_id}/policies/{policy_id}")
def delete_policy(store_id:int,policy_id:int,user=Depends(current_user)):
    owned_store(user,store_id)
    query("DELETE FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND source_type='policy' AND source_id=%s",(user["id"],store_id,policy_id))
    query("DELETE FROM policies WHERE id=%s AND seller_id=%s AND store_id=%s",(policy_id,user["id"],store_id))
    return {"success":True}

@app.get("/api/stores/{store_id}/faqs")
def list_faqs(store_id:int,user=Depends(current_user)):
    owned_store(user,store_id)
    return query("SELECT * FROM faqs WHERE seller_id=%s AND store_id=%s ORDER BY id DESC",(user["id"],store_id),all_rows=True)

@app.post("/api/stores/{store_id}/faqs")
def add_faq(store_id:int,data:FAQIn,user=Depends(current_user)):
    owned_store(user,store_id)
    f=query("INSERT INTO faqs(seller_id,store_id,question,answer) VALUES(%s,%s,%s,%s) RETURNING *",
            (user["id"],store_id,data.question,data.answer),one=True)
    index_source(user["id"],store_id,"faq",f["id"],f"Question: {f['question']}. Answer: {f['answer']}")
    return f

@app.delete("/api/stores/{store_id}/faqs/{faq_id}")
def delete_faq(store_id:int,faq_id:int,user=Depends(current_user)):
    owned_store(user,store_id)
    query("DELETE FROM knowledge_chunks WHERE seller_id=%s AND store_id=%s AND source_type='faq' AND source_id=%s",(user["id"],store_id,faq_id))
    query("DELETE FROM faqs WHERE id=%s AND seller_id=%s AND store_id=%s",(faq_id,user["id"],store_id))
    return {"success":True}

@app.get("/api/stores/{store_id}/orders")
def list_orders(store_id:int,user=Depends(current_user)):
    owned_store(user,store_id)
    return query("SELECT * FROM orders WHERE seller_id=%s AND store_id=%s ORDER BY created_at DESC",(user["id"],store_id),all_rows=True)

@app.post("/api/stores/{store_id}/orders")
def add_order(store_id:int,data:OrderIn,user=Depends(current_user)):
    owned_store(user,store_id)
    if data.status not in ["Pending","Processing","Shipped","Delivered","Cancelled"]:
        raise HTTPException(400,"Invalid order status.")
    o=query("""INSERT INTO orders(seller_id,store_id,customer_name,customer_email,order_number,items,total,currency,status,tracking_number,expected_delivery,is_demo)
      VALUES(%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,TRUE) RETURNING *""",
      (user["id"],store_id,data.customer_name,data.customer_email.lower(),data.order_number,
       json.dumps(data.items),data.total,data.currency,data.status,data.tracking_number,data.expected_delivery),one=True)
    return o

@app.patch("/api/stores/{store_id}/orders/{order_id}")
def update_order(store_id:int,order_id:int,data:dict,user=Depends(current_user)):
    owned_store(user,store_id)
    allowed={"Pending","Processing","Shipped","Delivered","Cancelled"}
    status=data.get("status")
    if status not in allowed: raise HTTPException(400,"Choose a valid order status.")
    o=query("UPDATE orders SET status=%s,tracking_number=%s,expected_delivery=%s,updated_at=now() WHERE id=%s AND seller_id=%s AND store_id=%s RETURNING *",
            (status,data.get("tracking_number"),data.get("expected_delivery"),order_id,user["id"],store_id),one=True)
    if not o: raise HTTPException(404,"Order not found.")
    return o

@app.delete("/api/stores/{store_id}/orders/{order_id}")
def delete_order(store_id:int,order_id:int,user=Depends(current_user)):
    owned_store(user,store_id)
    query("DELETE FROM orders WHERE id=%s AND seller_id=%s AND store_id=%s",(order_id,user["id"],store_id))
    return {"success":True}

@app.get("/api/stores/{store_id}/chats")
def list_chats(store_id:int,user=Depends(current_user)):
    owned_store(user,store_id)
    return query("""SELECT c.*, (SELECT message FROM chat_messages m WHERE m.chat_id=c.id ORDER BY m.id DESC LIMIT 1) last_message
      FROM chats c WHERE c.seller_id=%s AND c.store_id=%s ORDER BY c.updated_at DESC""",(user["id"],store_id),all_rows=True)

@app.get("/api/stores/{store_id}/tickets")
def list_tickets(store_id:int,user=Depends(current_user)):
    owned_store(user,store_id)
    return query("SELECT * FROM support_tickets WHERE seller_id=%s AND store_id=%s ORDER BY CASE priority WHEN 'Urgent' THEN 0 WHEN 'High' THEN 1 ELSE 2 END,created_at DESC",
                 (user["id"],store_id),all_rows=True)

@app.patch("/api/stores/{store_id}/tickets/{ticket_id}")
def update_ticket(store_id:int,ticket_id:int,data:TicketReply,user=Depends(current_user)):
    owned_store(user,store_id)
    ticket=query("UPDATE support_tickets SET status=COALESCE(%s,status),priority=COALESCE(%s,priority),updated_at=now() WHERE id=%s AND seller_id=%s AND store_id=%s RETURNING *",
                 (data.status,data.priority,ticket_id,user["id"],store_id),one=True)
    if not ticket: raise HTTPException(404,"Ticket not found.")
    if data.reply and ticket["chat_id"]:
        query("INSERT INTO chat_messages(seller_id,store_id,chat_id,role,message) VALUES(%s,%s,%s,'seller',%s)",
              (user["id"],store_id,ticket["chat_id"],data.reply))
    return ticket

@app.get("/api/stores/{store_id}/analytics")
def analytics(store_id:int,user=Depends(current_user)):
    owned_store(user,store_id)
    stats=query("""SELECT
      (SELECT count(*) FROM products WHERE seller_id=%s AND store_id=%s) products,
      (SELECT count(*) FROM policies WHERE seller_id=%s AND store_id=%s) policies,
      (SELECT count(*) FROM orders WHERE seller_id=%s AND store_id=%s) orders,
      (SELECT count(*) FROM chats WHERE seller_id=%s AND store_id=%s) chats,
      (SELECT count(*) FROM chat_messages WHERE seller_id=%s AND store_id=%s) messages,
      (SELECT count(*) FROM chats WHERE seller_id=%s AND store_id=%s AND escalated) escalated,
      (SELECT count(*) FROM support_tickets WHERE seller_id=%s AND store_id=%s AND status<>'Resolved') open_tickets""",
      (user["id"],store_id)*7,one=True)
    return stats

def get_public_store(embed_key):
    store=query("SELECT id,seller_id,name FROM stores WHERE embed_key=%s",(embed_key,),one=True)
    if not store: raise HTTPException(404,"This store chat link is invalid.")
    return store

@app.post("/api/chat")
def public_chat(data:ChatIn):
    store=get_public_store(data.store_key)
    sid, stid=store["seller_id"],store["id"]
    chat=query("SELECT * FROM chats WHERE seller_id=%s AND store_id=%s AND session_id=%s",
               (sid,stid,data.session_id),one=True)
    if not chat:
        chat=query("INSERT INTO chats(seller_id,store_id,session_id) VALUES(%s,%s,%s) RETURNING *",
                   (sid,stid,data.session_id),one=True)
    query("INSERT INTO chat_messages(seller_id,store_id,chat_id,role,message) VALUES(%s,%s,%s,'customer',%s)",
          (sid,stid,chat["id"],data.message))
    order_context=""
    if data.order_number or data.customer_email:
        if not data.order_number or not data.customer_email:
            answer="For security, I can’t share order details. Please provide your order number and the email used at checkout."
        else:
            order=query("""SELECT order_number,items,total,currency,status,tracking_number,expected_delivery
              FROM orders WHERE seller_id=%s AND store_id=%s AND order_number=%s AND lower(customer_email)=lower(%s)""",
              (sid,stid,data.order_number,data.customer_email),one=True)
            if not order:
                answer="For security, I can’t share order details. Please provide your order number and the email used at checkout."
            else:
                answer=(f"Your order {order['order_number']} is {order['status']}. "
                  f"Items: {json.dumps(order['items'])}. Total: {order['total']} {order['currency']}. "
                  f"Tracking: {order['tracking_number'] or 'Not available yet'}. "
                  f"Expected delivery: {order['expected_delivery'] or 'Not available'}.")
    elif re.search(r"\b(human|person|agent|representative|real support)\b",data.message,re.I):
        query("UPDATE chats SET escalated=TRUE,updated_at=now() WHERE id=%s AND seller_id=%s AND store_id=%s",(chat["id"],sid,stid))
        query("""INSERT INTO support_tickets(seller_id,store_id,chat_id,subject,message,priority)
          VALUES(%s,%s,%s,%s,%s,'High')""",(sid,stid,chat["id"],"Customer requested a human agent",data.message))
        answer="I’ve sent your request to the store support team. A team member can follow up soon."
    else:
        try:
            context=retrieve_context(sid,stid,data.message)
            if not context:
                answer="I don’t have enough information to answer that."
            else:
                context_text="\n\n".join([f"[{r['source_type']}] {r['chunk_text']}" for r in context])
                prompt=("You are a helpful ecommerce store support assistant. Answer using ONLY the store facts below. "
                  "Do not invent prices, policies, stock, delivery dates, or features. If the context does not answer "
                  "the question, say exactly: I don’t have enough information to answer that.\n\n"
                  f"STORE FACTS:\n{context_text}\n\nCUSTOMER QUESTION: {data.message}")
                response=gemini_client().models.generate_content(model=CHAT_MODEL,contents=prompt)
                answer=(response.text or "I don’t have enough information to answer that.").strip()
        except HTTPException:
            answer="I’m unable to access the store knowledge right now. Please try again shortly."
        except Exception:
            answer="I’m unable to access the store knowledge right now. Please try again shortly."
    query("INSERT INTO chat_messages(seller_id,store_id,chat_id,role,message) VALUES(%s,%s,%s,'assistant',%s)",
          (sid,stid,chat["id"],answer))
    query("UPDATE chats SET updated_at=now() WHERE id=%s",(chat["id"],))
    return {"answer":answer,"chat_id":chat["id"]}

@app.get("/api/chat/{store_key}/history")
def chat_history(store_key:str,session_id:str):
    store=get_public_store(store_key)
    chat=query("SELECT id FROM chats WHERE seller_id=%s AND store_id=%s AND session_id=%s",
               (store["seller_id"],store["id"],session_id),one=True)
    if not chat: return []
    return query("SELECT role,message,created_at FROM chat_messages WHERE chat_id=%s ORDER BY id",(chat["id"],),all_rows=True)

@app.get("/api/widget/{store_key}",response_class=HTMLResponse)
def widget(store_key:str):
    store=get_public_store(store_key)
    safe_key=html.escape(store_key,quote=True)
    return HTMLResponse(f"""<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
    <style>body{{font:14px Arial;margin:0;color:#172033}}#box{{border:1px solid #dbe2ea;border-radius:14px;overflow:hidden;max-width:390px}}
    header{{background:#172b4d;color:white;padding:14px;font-weight:bold}}#msgs{{height:340px;overflow:auto;padding:12px;background:#f7f9fc}}
    .m{{padding:9px 11px;border-radius:12px;margin:8px 0;max-width:85%;white-space:pre-wrap}}.u{{background:#dceafe;margin-left:auto}}.a{{background:white;border:1px solid #e5eaf0}}
    footer{{display:flex;padding:10px;gap:6px}}input{{flex:1;min-width:0;padding:10px;border:1px solid #ccd5e0;border-radius:8px}}button{{background:#2563eb;color:white;border:0;border-radius:8px;padding:10px}}</style></head>
    <body><div id="box"><header>{html.escape(store['name'])} Support</header><div id="msgs"><div class="m a">Hello! How can I help you today?</div></div>
    <footer><input id="q" placeholder="Ask about products or policies"><button onclick="send()">Send</button></footer></div>
    <script>const key="{safe_key}";let sid=localStorage.getItem("eis_session")||crypto.randomUUID();localStorage.setItem("eis_session",sid);
    async function send(){{let q=document.getElementById('q'),v=q.value.trim();if(!v)return;q.value='';add(v,'u');
    try{{let r=await fetch('/api/chat',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{store_key:key,session_id:sid,message:v}})}});let d=await r.json();add(d.answer||d.detail||'Please try again.','a')}}catch(e){{add('Connection error. Please try again.','a')}}}}
    function add(t,c){{let d=document.createElement('div');d.className='m '+c;d.textContent=t;document.getElementById('msgs').appendChild(d);d.scrollIntoView()}}
    document.getElementById('q').addEventListener('keydown',e=>{{if(e.key==='Enter')send()}});</script></body></html>""")


class ShopifyDomain(BaseModel):
    domain: str

@app.post("/api/stores/{store_id}/shopify-domain")
def set_shopify_domain(store_id:int,data:ShopifyDomain,user=Depends(current_user)):
    owned_store(user,store_id)
    domain=data.domain.strip().lower()
    if not re.match(r"^[a-z0-9][a-z0-9-]*\.myshopify\.com$",domain):
        raise HTTPException(400,"Enter a valid shop-name.myshopify.com domain.")
    query("UPDATE stores SET domain=%s WHERE id=%s AND seller_id=%s",(domain,store_id,user["id"]))
    return {"success":True}



@app.put("/api/stores/{store_id}/faqs/{faq_id}")
def update_faq(store_id:int,faq_id:int,data:FAQIn,user=Depends(current_user)):
    owned_store(user,store_id)
    f=query("""UPDATE faqs SET question=%s,answer=%s,updated_at=now()
      WHERE id=%s AND seller_id=%s AND store_id=%s RETURNING *""",
      (data.question,data.answer,faq_id,user["id"],store_id),one=True)
    if not f: raise HTTPException(404,"FAQ not found.")
    index_source(user["id"],store_id,"faq",f["id"],f"Question: {f['question']}. Answer: {f['answer']}")
    return f

@app.post("/api/stores/{store_id}/reindex")
def reindex_store(store_id:int,user=Depends(current_user)):
    owned_store(user,store_id)
    products=query("SELECT * FROM products WHERE seller_id=%s AND store_id=%s",(user["id"],store_id),all_rows=True)
    policies=query("SELECT * FROM policies WHERE seller_id=%s AND store_id=%s",(user["id"],store_id),all_rows=True)
    faqs=query("SELECT * FROM faqs WHERE seller_id=%s AND store_id=%s",(user["id"],store_id),all_rows=True)
    count=0
    for p in products:
        index_source(user["id"],store_id,"product",p["id"],f"Product: {p['title']}. Description: {p['description']}. Price: {p['price']} {p['currency']}. Availability: {p['inventory_status']}. Tags: {p['tags']}")
        count+=1
    for p in policies:
        index_source(user["id"],store_id,"policy",p["id"],f"Policy: {p['title']}. {p['content']}")
        count+=1
    for f in faqs:
        index_source(user["id"],store_id,"faq",f["id"],f"Question: {f['question']}. Answer: {f['answer']}")
        count+=1
    return {"success":True,"sources_indexed":count}

@app.get("/api/admin/dashboard")
def admin_dashboard(x_admin_key:Optional[str]=Header(None)):
    if not ADMIN_API_KEY or not x_admin_key or not hmac.compare_digest(ADMIN_API_KEY,x_admin_key):
        raise HTTPException(401,"Admin access denied.")
    metrics=query("""SELECT (SELECT count(*) FROM sellers) total_sellers,
      (SELECT count(*) FROM stores WHERE shop_domain IS NOT NULL) connected_stores,
      (SELECT count(*) FROM products) total_products,(SELECT count(*) FROM policies) total_policies,
      (SELECT count(*) FROM orders) total_orders,(SELECT count(*) FROM chats) total_chats,
      (SELECT count(*) FROM chats WHERE escalated=TRUE) escalated_chats,
      (SELECT count(*) FROM support_tickets WHERE status='Resolved') resolved_tickets""",one=True)
    recent=query("SELECT id,store_id,session_id,status,escalated,updated_at FROM chats ORDER BY updated_at DESC LIMIT 10",all_rows=True)
    return {"metrics":metrics,"recent_conversations":recent}

# Shopify OAuth and signed webhooks
@app.get("/api/shopify/connect/{store_id}")
def shopify_connect(store_id:int,user=Depends(current_user)):
    store=owned_store(user,store_id)
    if not SHOPIFY_API_KEY or not SHOPIFY_API_SECRET or not APP_URL:
        raise HTTPException(503,"Configure SHOPIFY_API_KEY, SHOPIFY_API_SECRET and APP_URL.")
    shop=(store.get("shop_domain") or store.get("domain") or "").strip().lower()
    if not shop: raise HTTPException(400,"Add your myshopify.com domain to this store first.")
    if not re.match(r"^[a-z0-9][a-z0-9-]*\.myshopify\.com$",shop):
        raise HTTPException(400,"Enter a valid shop-name.myshopify.com domain.")
    state=secrets.token_urlsafe(24)
    # State is signed and bound to seller/store; callback validates it.
    payload=base64.urlsafe_b64encode(json.dumps({"s":user["id"],"t":store_id,"n":state,"e":int(time.time())+600}).encode()).decode().rstrip("=")
    signature=hmac.new(JWT_SECRET.encode(),payload.encode(),hashlib.sha256).hexdigest()
    redirect=f"{APP_URL}/api/shopify/callback"
    url=f"https://{shop}/admin/oauth/authorize?client_id={SHOPIFY_API_KEY}&scope={SHOPIFY_SCOPES}&redirect_uri={redirect}&state={payload}.{signature}"
    return {"authorization_url":url}

@app.get("/api/shopify/callback")
async def shopify_callback(request:Request):
    params=dict(request.query_params)
    shop=params.get("shop","")
    state=params.get("state","")
    code=params.get("code","")
    if not SHOPIFY_API_SECRET or not APP_URL: raise HTTPException(503,"Shopify is not configured.")
    hmac_value=params.get("hmac","")
    signed={k:v for k,v in params.items() if k not in ("hmac","signature")}
    message="&".join(f"{k}={v}" for k,v in sorted(signed.items()))
    digest=hmac.new(SHOPIFY_API_SECRET.encode(),message.encode(),hashlib.sha256).hexdigest()
    if not hmac.compare_digest(digest,hmac_value): raise HTTPException(401,"Shopify callback signature is invalid.")
    try:
        payload,sig=state.rsplit(".",1)
        expected=hmac.new(JWT_SECRET.encode(),payload.encode(),hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig,expected): raise ValueError()
        data=json.loads(base64.urlsafe_b64decode(payload+"==="))
        if data["e"]<int(time.time()): raise ValueError()
        sid,stid=int(data["s"]),int(data["t"])
    except Exception: raise HTTPException(400,"Shopify state is invalid or expired.")
    if not re.match(r"^[a-z0-9][a-z0-9-]*\.myshopify\.com$",shop): raise HTTPException(400,"Invalid Shopify domain.")
    token_response=httpx.post(f"https://{shop}/admin/oauth/access_token",
        json={"client_id":SHOPIFY_API_KEY,"client_secret":SHOPIFY_API_SECRET,"code":code},timeout=20)
    if token_response.status_code!=200: raise HTTPException(502,"Shopify token exchange failed.")
    token_data=token_response.json()
    encrypted=encrypt_token(token_data["access_token"])
    query("UPDATE stores SET shop_domain=%s,shop_token=%s,shop_scopes=%s,connected_at=now() WHERE id=%s AND seller_id=%s",
          (shop,encrypted,token_data.get("scope",""),stid,sid))
    return RedirectResponse(f"{APP_URL}/?shopify=connected")

@app.post("/api/shopify/webhooks/{store_id}")
async def shopify_webhook(store_id:int,request:Request):
    body=await request.body()
    signature=request.headers.get("X-Shopify-Hmac-Sha256","")
    if not SHOPIFY_API_SECRET: raise HTTPException(503,"Shopify webhook secret is not configured.")
    digest=base64.b64encode(hmac.new(SHOPIFY_API_SECRET.encode(),body,hashlib.sha256).digest()).decode()
    if not hmac.compare_digest(digest,signature): raise HTTPException(401,"Invalid webhook signature.")
    event_id=request.headers.get("X-Shopify-Webhook-Id") or hashlib.sha256(body).hexdigest()
    topic=request.headers.get("X-Shopify-Topic","")
    store=query("SELECT * FROM stores WHERE id=%s",(store_id,),one=True)
    if not store: raise HTTPException(404,"Store not found.")
    inserted=query("INSERT INTO webhook_events(seller_id,store_id,event_id,topic) VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                   (store["seller_id"],store_id,event_id,topic))
    if not inserted: return {"success":True,"duplicate":True}
    payload=json.loads(body or b"{}")
    token=decrypt_token(store["shop_token"]) if store.get("shop_token") else None
    if not token: raise HTTPException(400,"Shopify store is not connected.")
    # Shopify webhook payloads update the local canonical records; product data is re-embedded.
    if topic=="products/update":
        ext=str(payload.get("id"))
        p=query("SELECT id FROM products WHERE seller_id=%s AND store_id=%s AND external_id=%s",
                (store["seller_id"],store_id,ext),one=True)
        values=(payload.get("title","Product"),payload.get("body_html") or "",payload.get("variants",[{}])[0].get("price"),
                "USD","Available" if payload.get("status")=="active" else "Unavailable",
                (payload.get("images") or [{}])[0].get("src"),payload.get("handle") and f"https://{store['shop_domain']}/products/{payload['handle']}",
                ",".join(payload.get("tags",[]) if isinstance(payload.get("tags"),list) else [payload.get("tags","")]))
        if p:
            product=query("""UPDATE products SET title=%s,description=%s,price=%s,currency=%s,inventory_status=%s,image_url=%s,product_url=%s,tags=%s,updated_at=now()
              WHERE id=%s AND seller_id=%s AND store_id=%s RETURNING *""",values+(p["id"],store["seller_id"],store_id),one=True)
        else:
            product=query("""INSERT INTO products(seller_id,store_id,title,description,price,currency,inventory_status,image_url,product_url,tags,source,external_id)
              VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'shopify',%s) RETURNING *""",
              (store["seller_id"],store_id)+values+(ext,),one=True)
        index_source(store["seller_id"],store_id,"product",product["id"],f"{product['title']}. {product['description']}. Price {product['price']} {product['currency']}. {product['inventory_status']}")
    elif topic in ("orders/create","orders/updated"):
        ext=str(payload.get("id")); number=str(payload.get("name") or payload.get("order_number") or ext)
        query("""INSERT INTO orders(seller_id,store_id,customer_name,customer_email,order_number,items,total,currency,status,tracking_number,is_demo,external_id)
          VALUES(%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,FALSE,%s)
          ON CONFLICT(store_id,order_number) DO UPDATE SET status=EXCLUDED.status,items=EXCLUDED.items,total=EXCLUDED.total,updated_at=now()""",
          (store["seller_id"],store_id,(payload.get("customer") or {}).get("first_name",""),
           (payload.get("email") or "").lower(),number,json.dumps(payload.get("line_items",[])),
           payload.get("total_price") or 0,payload.get("currency") or "USD",
           (payload.get("fulfillment_status") or "Pending").title(),
           None,ext))
    query("UPDATE stores SET last_sync_at=now() WHERE id=%s",(store_id,))
    return {"success":True}

@app.post("/api/admin/metrics")
def admin_metrics(x_admin_key:Optional[str]=Header(None)):
    if not ADMIN_API_KEY or not x_admin_key or not hmac.compare_digest(ADMIN_API_KEY,x_admin_key):
        raise HTTPException(401,"Admin access denied.")
    return query("""SELECT
      (SELECT count(*) FROM sellers) sellers,(SELECT count(*) FROM stores WHERE shop_domain IS NOT NULL) connected_stores,
      (SELECT count(*) FROM products) products,(SELECT count(*) FROM policies) policies,
      (SELECT count(*) FROM orders) orders,(SELECT count(*) FROM chats) chats,
      (SELECT count(*) FROM chats WHERE escalated) escalated_chats,
      (SELECT count(*) FROM support_tickets WHERE status='Resolved') resolved_tickets""",one=True)

@app.get("/",response_class=HTMLResponse)
def home():
    return HTMLResponse(PAGE)

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ecommerce Intelligent Support & Knowledge Pipeline</title>
<style>
:root{--navy:#172b4d;--blue:#2563eb;--ink:#172033;--muted:#64748b;--line:#e2e8f0;--bg:#f5f7fb}
*{box-sizing:border-box}body{margin:0;font:15px Inter,system-ui,Arial;color:var(--ink);background:var(--bg)}
button,input,textarea,select{font:inherit}button{cursor:pointer;border:0;border-radius:9px;padding:10px 14px;background:var(--blue);color:white;font-weight:600}
button.secondary{background:white;color:var(--navy);border:1px solid var(--line)}button.danger{background:#dc2626}
input,textarea,select{width:100%;padding:11px;border:1px solid var(--line);border-radius:8px;background:white;margin:5px 0 12px}
nav{display:flex;justify-content:space-between;align-items:center;padding:18px 5%;background:white;border-bottom:1px solid var(--line)}
.brand{font-weight:800;color:var(--navy);font-size:17px}.wrap{max-width:1160px;margin:auto;padding:34px 22px}
.hero{background:linear-gradient(120deg,#132747,#2457a6);color:white;padding:68px 7%;border-radius:18px}
.hero h1{font-size:clamp(30px,5vw,48px);max-width:760px;line-height:1.1;margin:0 0 18px}.hero p{max-width:680px;color:#e1eaff;line-height:1.7}
section{margin:42px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px}
.card{background:white;border:1px solid var(--line);border-radius:13px;padding:20px;box-shadow:0 4px 18px #14213d08}
h2{color:var(--navy)}h3{margin-top:0}.muted{color:var(--muted)}.pill{display:inline-block;background:#eaf1ff;color:#1d4ed8;border-radius:30px;padding:5px 10px;font-size:12px}
#app{display:none}.layout{display:grid;grid-template-columns:220px 1fr;gap:20px}.side{background:var(--navy);border-radius:13px;padding:14px;height:max-content;color:white}
.side button{display:block;width:100%;text-align:left;background:transparent;color:#dbeafe;margin:3px 0}.side button.active,.side button:hover{background:#ffffff20}
.panel{min-width:0}.topline{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:18px}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{text-align:left;padding:10px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted)}
.formgrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.hide{display:none!important}
.modal{max-width:470px;margin:45px auto}.modal h2{margin-top:0}.notice{padding:12px;border-radius:8px;background:#eff6ff;color:#1e40af;margin:12px 0}
.notice.err{background:#fef2f2;color:#991b1b;border:1px solid #fecaca}
.notice.ok{background:#ecfdf5;color:#065f46;border:1px solid #a7f3d0}
#toast{position:fixed;bottom:24px;right:24px;z-index:99;min-width:240px;max-width:360px;padding:14px 18px;border-radius:12px;background:#0f172a;color:#fff;font-weight:600;box-shadow:0 12px 40px rgba(0,0,0,.25);opacity:0;transform:translateY(16px);transition:opacity .25s,transform .25s;pointer-events:none}
#toast.show{opacity:1;transform:translateY(0)}#toast.ok{background:#059669}#toast.err{background:#dc2626}
@media(max-width:760px){.layout{grid-template-columns:1fr}.side{display:grid;grid-template-columns:repeat(2,1fr)}.wrap{padding:20px 13px}.hero{padding:40px 25px}.formgrid{grid-template-columns:1fr}}
.hero{background:radial-gradient(circle at 80% 0%,#1d4ed8 0,transparent 45%),linear-gradient(135deg,#0b1220,#13233f);position:relative;overflow:hidden}
.hero .pill{background:#0f2a4d;color:#7dd3fc;border:1px solid #1e4976}
.pipe{display:flex;align-items:stretch;gap:0;overflow-x:auto;padding:6px 2px 14px}
.stage{flex:1 0 150px;min-width:150px;background:#0f172a;color:#e2e8f0;border:1px solid #1e293b;border-radius:13px;padding:14px;position:relative}
.stage .n{font:700 11px ui-monospace,Consolas,monospace;color:#38bdf8;letter-spacing:.08em}
.stage h4{margin:6px 0 4px;font-size:14px;color:white}.stage p{margin:0;font-size:12px;line-height:1.5;color:#94a3b8}
.stage .cnt{margin-top:8px;font:700 20px ui-monospace,Consolas,monospace;color:#34d399}
.link{flex:0 0 34px;position:relative;align-self:center;height:2px;background:#1e3a5f;overflow:hidden}
.link:after{content:"";position:absolute;top:0;left:-12px;width:12px;height:2px;background:#38bdf8;box-shadow:0 0 8px #38bdf8;animation:flow 1.6s linear infinite}
@keyframes flow{to{left:34px}}
.stage.live{border-color:#0e7490;box-shadow:0 0 0 1px #0e749055 inset}
.kicker{font:600 12px ui-monospace,Consolas,monospace;color:#2563eb;letter-spacing:.1em;text-transform:uppercase}
@media(max-width:760px){.pipe{flex-direction:column}.link{width:2px;height:22px;flex:0 0 22px;align-self:center}.link:after{display:none}}
</style></head><body>
<nav><div class="brand">Ecommerce Intelligent Support</div><div id="navActions"><button class="secondary" onclick="showAuth('login')">Login</button> <button onclick="showAuth('signup')">Create free account</button></div></nav>
<div id="landing" class="wrap"><div class="hero"><span class="pill">ECOMMERCE SUPPORT &middot; KNOWLEDGE PIPELINE</span><h1>Ecommerce customer support, powered by your own store knowledge.</h1><p>Your products, orders, policies and FAQs flow through a knowledge pipeline, so customers get accurate answers instantly and tricky cases go to your team.</p><button onclick="showAuth('signup')">Start for free</button> <button class="secondary" onclick="showAuth('login')">Seller login</button></div>
<section><div class="kicker">Knowledge pipeline</div><h2>From your store data to customer answers</h2><div class="pipe"><div class="stage"><div class="n">STAGE 01</div><h4>Product Catalog</h4><p>Add products manually or sync from Shopify.</p></div><div class="link"></div><div class="stage"><div class="n">STAGE 02</div><h4>Order Data</h4><p>Customers check orders with number and email.</p></div><div class="link"></div><div class="stage"><div class="n">STAGE 03</div><h4>Store Policies</h4><p>Return, shipping and FAQ policies.</p></div><div class="link"></div><div class="stage"><div class="n">STAGE 04</div><h4>Chunking</h4><p>Your content is split into small passages.</p></div><div class="link"></div><div class="stage"><div class="n">STAGE 05</div><h4>Indexing</h4><p>Passages are indexed for meaning-based search.</p></div><div class="link"></div><div class="stage"><div class="n">STAGE 06</div><h4>Retrieval</h4><p>Finds the most relevant store information.</p></div><div class="link"></div><div class="stage"><div class="n">STAGE 07</div><h4>AI Answers</h4><p>AI writes an answer based on your store info.</p></div><div class="link"></div><div class="stage"><div class="n">STAGE 08</div><h4>Customer Support</h4><p>Chat widget, support tickets, human handoff.</p></div></div></section>
<section><h2>Everything your support team needs</h2><div class="grid">
<div class="card"><h3>Store knowledge</h3><p class="muted">Keep products, FAQs, and policies organized and searchable.</p></div>
<div class="card"><h3>AI customer chat</h3><p class="muted">Give customers helpful answers grounded in your store information.</p></div>
<div class="card"><h3>Order support</h3><p class="muted">Verify order number and checkout email before sharing order details.</p></div>
<div class="card"><h3>Human escalation</h3><p class="muted">Send conversations that need a person to your support inbox.</p></div></div></section>
<section><h2>How it works</h2><div class="grid"><div class="card"><b>1. Create your store</b><p class="muted">Sign up and set up a store without Shopify.</p></div><div class="card"><b>2. Add your knowledge</b><p class="muted">Add products, policies, FAQs, and demo orders.</p></div><div class="card"><b>3. Help customers</b><p class="muted">Share your store chat widget and manage escalations.</p></div></div></section>
<section><h2>Simple pricing</h2><div class="card"><h3>Free Plan — All features included</h3><p class="muted">No subscriptions, billing, or payment details required.</p></div></section>
<section><h2>Contact and support</h2><p class="muted">For support, contact the team that manages this deployment.</p></section></div>
<div id="auth" class="wrap hide"><div class="card modal"><h2 id="authTitle">Seller login</h2><div id="authFields"></div><button id="authSubmit" onclick="submitAuth()">Continue</button> <button class="secondary" onclick="showLanding()">Back</button><p id="authMsg" class="muted"></p></div></div>
<div id="app" class="wrap"><div class="topline"><div><h2 style="margin:0">Seller workspace</h2><span class="muted" id="sellerLabel"></span></div><button class="secondary" onclick="logout()">Log out</button></div>
<div class="layout"><aside class="side" id="side"></aside><main class="panel"><div id="view"></div></main></div></div>
<script>
let token=localStorage.getItem('eis_token')||'',seller=null,stores=[],storeId=null,section='Overview';
const $=id=>document.getElementById(id);
async function api(path,opts={}){let r=await fetch(path,{...opts,headers:{'Content-Type':'application/json',...(token?{Authorization:'Bearer '+token}:{}),...(opts.headers||{})}});let d=await r.json().catch(()=>({}));if(!r.ok)throw Error(d.detail||'Request failed');return d}
function showLanding(){$('landing').classList.remove('hide');$('auth').classList.add('hide');$('app').style.display='none'}
function showAuth(mode){$('landing').classList.add('hide');$('auth').classList.remove('hide');$('authTitle').textContent=mode==='signup'?'Create seller account':'Seller login';$('auth').dataset.mode=mode;
$('authFields').innerHTML=(mode==='signup'?'<label>Your name</label><input id="name" required><label>Store name</label><input id="store" value="My Store">':'')+'<label>Email</label><input id="email" type="email" required><label>Password (10+ characters)</label><input id="password" type="password" required>';
$('authMsg').textContent='';}
async function submitAuth(){try{let mode=$('auth').dataset.mode,body={email:$('email').value,password:$('password').value};if(mode==='signup'){body.name=$('name').value;body.store_name=$('store').value}
let d=await api('/api/auth/'+mode,{method:'POST',body:JSON.stringify(body)});token=d.token;localStorage.setItem('eis_token',token);await boot()}catch(e){$('authMsg').textContent=e.message}}
function logout(){token='';localStorage.removeItem('eis_token');showLanding()}
async function boot(){try{let d=await api('/api/me');seller=d.seller;stores=d.stores;storeId=stores[0]?.id||null;$('landing').classList.add('hide');$('auth').classList.add('hide');$('app').style.display='block';$('sellerLabel').textContent=seller.name+' · '+seller.email;renderSide();await render()}catch(e){logout()}}
function renderSide(){let names=['Overview','Products','Policies','FAQs','Orders','Chats','Support tickets','Shopify','Analytics','Settings'];$('side').innerHTML=names.map(n=>`<button class="${section===n?'active':''}" onclick="go('${n}')">${n}</button>`).join('')+'<button onclick="newStore()">＋ Add store</button>'}
function go(n){section=n;renderSide();render()}
function storeSelect(){return `<label>Active store</label><select id="storeSelect" onchange="storeId=Number(this.value);render()">${stores.map(s=>`<option value="${s.id}" ${s.id===storeId?'selected':''}>${esc(s.name)}</option>`).join('')}</select>`}
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function form(title,fields,fn){return `<div class="card"><h3>${title}</h3><div class="formgrid">${fields}</div><button onclick="${fn}">Save</button></div>`}
function field(label,id,type='text',placeholder=''){return `<div><label>${label}</label><input id="${id}" type="${type}" placeholder="${placeholder}"></div>`}
async function render(){if(!storeId){$('view').innerHTML='<div class="card">Create a store to begin.</div>';return}
let head=storeSelect(),v='';
try{
if(section==='Overview'){let a=await api(`/api/stores/${storeId}/analytics`);const st=[['Catalog',a.products,'products'],['Orders',a.orders,'orders'],['Policies',a.policies,'policies'],['Index',null,''],['Search',null,''],['AI Answer',null,''],['Support',a.chats,'chats']];const strip=`<div class="card" style="background:#0b1220;border-color:#1e293b"><div class="kicker">Knowledge pipeline status</div><div class="pipe">${st.map((x,i)=>(i?'<div class="link"></div>':'')+`<div class="stage ${x[1]!==null?'live':''}"><div class="n">${String(i+1).padStart(2,'0')}</div><h4>${x[0]}</h4>${x[1]!==null?`<div class="cnt">${x[1]}</div><p>${x[2]}</p>`:'<p>Runs automatically on save and on each question.</p>'}</div>`).join('')}</div></div>`;v=strip+`<div class="grid">${Object.entries(a).map(([k,val])=>`<div class="card"><div class="muted">${k.replaceAll('_',' ')}</div><h2>${val}</h2></div>`).join('')}</div><div class="card"><h3>Store chat widget</h3><p class="muted">Embed this iframe on your store website:</p><code>&lt;iframe src="${location.origin}/api/widget/${stores.find(s=>s.id===storeId)?.embed_key}" width="390" height="480"&gt;&lt;/iframe&gt;</code><p><span class="pill">Demo Mode: Active</span> Shopify is optional. You can use manual products, policies, FAQs, and demo orders.</p></div>`}
if(section==='Products'){let rows=await api(`/api/stores/${storeId}/products`);v=form('Add product',field('Title','pt')+field('Price','pp','number')+field('Currency','pc')+field('Inventory status','pi')+'<div style="grid-column:1/-1"><label>Description</label><textarea id="pd"></textarea></div>','addProduct')+table(rows,['title','price','currency','inventory_status','updated_at'])}
if(section==='Policies'){let rows=await api(`/api/stores/${storeId}/policies`);v=form('Add policy',field('Title','pt')+'<div style="grid-column:1/-1"><label>Policy content</label><textarea id="pc"></textarea></div>','addPolicy')+table(rows,['title','content','updated_at'])}
if(section==='FAQs'){let rows=await api(`/api/stores/${storeId}/faqs`);v=form('Add FAQ',field('Question','fq')+'<div style="grid-column:1/-1"><label>Answer</label><textarea id="fa"></textarea></div>','addFAQ')+table(rows,['question','answer'])}
if(section==='Orders'){let rows=await api(`/api/stores/${storeId}/orders`);v=form('Create demo order',field('Customer name','on')+field('Customer email','oe','email')+field('Order number','oo')+field('Total','ot','number')+field('Currency','oc')+field('Items (JSON array)','oi')+field('Tracking number','otr')+field('Expected delivery (YYYY-MM-DD)','od')+'<div><label>Status</label><select id="os"><option>Pending</option><option>Processing</option><option>Shipped</option><option>Delivered</option><option>Cancelled</option></select></div>','addOrder')+table(rows,['order_number','customer_email','total','status','tracking_number'])}
if(section==='Chats'){let rows=await api(`/api/stores/${storeId}/chats`);v=`<div class="card"><h3>Conversations</h3>${table(rows,['id','session_id','status','escalated','last_message','updated_at'])}</div>`}
if(section==='Support tickets'){let rows=await api(`/api/stores/${storeId}/tickets`);v=`<div class="card"><h3>Human support inbox</h3>${table(rows,['id','subject','message','priority','status','created_at'])}</div>`}
if(section==='Analytics'){let a=await api(`/api/stores/${storeId}/analytics`);v=`<div class="card"><h3>Store analytics</h3>${table([a],Object.keys(a))}</div>`}
if(section==='Shopify'){let s=stores.find(x=>x.id===storeId);v=`<div class="card"><h3>Shopify connection</h3><p>${s.shop_domain?'Shopify: Connected':'Shopify: Not connected'}</p><p class="muted">Demo Mode: Active. You can still use the platform without Shopify.</p>${field('Shopify domain (shop-name.myshopify.com)','shopdomain')}<button onclick="connectShopify()">Connect Shopify Store</button></div>`}
if(section==='Settings'){let s=stores.find(x=>x.id===storeId);v=`<div class="card"><h3>Store settings</h3><p><b>${esc(s.name)}</b></p><p>Public embed key: <code>${esc(s.embed_key)}</code></p><p class="muted">Keep seller credentials private. The embed key is public and scoped to this store.</p></div>`}
$('view').innerHTML=head+v;
}catch(e){$('view').innerHTML=head+`<div class="notice">${esc(e.message)}</div>`}}
function table(rows,cols){if(!rows.length)return '<p class="muted">No records yet.</p>';return `<div style="overflow:auto"><table><thead><tr>${cols.map(c=>`<th>${c}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${cols.map(c=>`<td>${esc(typeof r[c]==='object'?JSON.stringify(r[c]):r[c])}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`}
function toast(msg,type){var t=document.getElementById('toast');if(!t){t=document.createElement('div');t.id='toast';document.body.appendChild(t)}t.textContent=msg;t.className='show '+(type||'ok');clearTimeout(window._tt);window._tt=setTimeout(function(){t.className=''},3000)}
async function addProduct(){try{var title=$('pt').value.trim();if(!title){toast('Title is required','err');return}
await api('/api/stores/'+storeId+'/products',{method:'POST',body:JSON.stringify({title:title,description:$('pd').value,price:Number($('pp').value)||null,currency:($('pc').value||'USD').toUpperCase(),inventory_status:$('pi').value||'Unknown'})});toast('Product saved successfully');render()}catch(e){toast(e.message||'Could not save product','err')}}
async function addPolicy(){try{var title=$('pt').value.trim();if(!title){toast('Title is required','err');return}
await api('/api/stores/'+storeId+'/policies',{method:'POST',body:JSON.stringify({title:title,content:$('pc').value})});toast('Policy saved');render()}catch(e){toast(e.message||'Could not save policy','err')}}
async function addFAQ(){try{var q=$('fq').value.trim();if(!q){toast('Question is required','err');return}
await api('/api/stores/'+storeId+'/faqs',{method:'POST',body:JSON.stringify({question:q,answer:$('fa').value})});toast('FAQ saved');render()}catch(e){toast(e.message||'Could not save FAQ','err')}}
async function addOrder(){try{var items=[];try{items=JSON.parse($('oi').value||'[]')}catch(err){toast('Items must be valid JSON, e.g. [{"name":"T-shirt","quantity":1}]','err');return}
if(!$('oe').value||!$('oo').value){toast('Customer email and order number are required','err');return}
await api('/api/stores/'+storeId+'/orders',{method:'POST',body:JSON.stringify({customer_name:$('on').value,customer_email:$('oe').value,order_number:$('oo').value,total:Number($('ot').value)||0,currency:$('oc').value||'USD',items:items,status:$('os').value,tracking_number:$('otr').value||null,expected_delivery:$('od').value||null})});toast('Order created');render()}catch(e){toast(e.message||'Could not create order','err')}}
async function newStore(){var name=prompt('Store name');if(!name)return;try{await api('/api/stores',{method:'POST',body:JSON.stringify({name:name})});var d=await api('/api/me');stores=d.stores;storeId=stores[stores.length-1].id;renderSide();render();toast('Store created')}catch(e){toast(e.message,'err')}}
async function connectShopify(){try{var domain=$('shopdomain').value.trim();await api('/api/stores/'+storeId+'/shopify-domain',{method:'POST',body:JSON.stringify({domain:domain})}).catch(function(){});var d=await api('/api/shopify/connect/'+storeId);location.href=d.authorization_url}catch(e){toast(e.message,'err')}}
if(token)boot();else showLanding();
</script></body></html>"""
