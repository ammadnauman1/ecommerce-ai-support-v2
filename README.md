# Ecommerce Intelligent Support & Knowledge Pipeline

Multi-tenant AI support for online stores. FastAPI + PostgreSQL (pgvector) + Google Gemini. Plain HTML/CSS/JS frontend. Free for all sellers (no billing code).

## Structure
```
api/index.py     FastAPI backend (auth, CRUD, chat, RAG, Shopify, admin)
schema.sql       Database schema (auto-applied on first request; safe to re-run)
public/          index.html (landing) app.html (seller dashboard) admin.html
                 widget.js (embeddable chat) chat.html (widget preview) style.css
vercel.json  requirements.txt  .env.example  tests/
```

## 1. Database (Neon)
1. Create a free project at neon.tech. pgvector is supported; the app runs `create extension vector` itself.
2. Copy the connection string (use the **pooled** one) into `DATABASE_URL`.

## 2. Gemini
Get an API key at aistudio.google.com. Set `GEMINI_API_KEY` (server only). Defaults: chat `gemini-2.5-flash`, embeddings `gemini-embedding-001` (768 dims, matches the schema). If you change the embedding model keep 768 dimensions.

## 3. Run locally
```
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env      # fill values, then load them (e.g. export $(cat .env | xargs))
uvicorn api.index:app --reload
```
Open http://localhost:8000 . Health check: http://localhost:8000/health

## 4. Deploy on Vercel
1. Push this folder to GitHub.
2. Vercel > Add New Project > import the repo (Framework: Other).
3. Add Environment Variables: `DATABASE_URL, GEMINI_API_KEY, GEMINI_CHAT_MODEL, GEMINI_EMBED_MODEL, ENCRYPTION_KEY, ADMIN_API_KEY, APP_URL` (your https Vercel URL, no trailing slash). Add the `SHOPIFY_*` ones only if you use Shopify.
4. Deploy. Open `https://YOUR-APP/health`: it must show `"database":"connected"`.
`ENCRYPTION_KEY` signs login cookies and encrypts Shopify tokens. Use a long random value and never change it later (it would log everyone out and make saved Shopify tokens unreadable). `maxDuration` is 60s in `vercel.json` (needs a plan that allows it; Hobby may cap lower, so keep Shopify syncs small).

## 5. Demo order (teacher demo, no Shopify)
1. Open `/app.html#signup`, create an account, create a store.
2. **Products**: add "Blue Mug", price 12.00, description "Ceramic mug, 350 ml, dishwasher safe."
3. **Policies**: add "Returns" / "You can return items within 30 days. Refunds take 5 business days."
4. **Demo Orders**: order number `1001`, email `sam@example.com`, items `Blue Mug x2`, total 24, status Processing.
5. Overview > "Open the customer chat". Ask "How much is the Blue Mug?" Then edit the price to 15 and ask again.
6. Ask "Where is my order?" and give `1001, sam@example.com`. Change status to Shipped in Demo Orders, ask again.
7. Type "I want a human agent". The ticket appears in **Support Tickets**; reply from there and the customer sees it in the widget.
Platform owner metrics: `/admin.html` with your `ADMIN_API_KEY`.

## 6. Embed the widget
Settings page shows the snippet: `<script src="https://YOUR-APP/widget.js" data-key="pk_..." defer></script>`

## 7. Shopify setup (optional)
1. Shopify Partners > create an app. Set the redirect URL to `APP_URL/api/shopify/callback`.
2. Put the Client ID in `SHOPIFY_API_KEY` and secret in `SHOPIFY_API_SECRET`. Scopes: `read_products,read_orders,read_content`.
3. Dashboard > Shopify > enter `your-shop.myshopify.com` > Connect Shopify Store.
The app encrypts the token, imports products/policies/orders, and registers webhooks (HMAC-verified on the raw body, duplicate delivery IDs ignored). Notes: reading customer email/name on orders needs Shopify protected-customer-data access for public apps; policies may need the `read_legal_content` scope, and are skipped if Shopify refuses.

## 8. Security and tenant isolation
Every tenant table has `seller_id` and `store_id` with a composite foreign key to `stores(id, seller_id)`. Every query filters by both. The store comes from a verified session, or from the public embed key for widgets. Vector search filters by store. I used application-level isolation, not Postgres RLS. Order details need a matching order number AND email. Passwords use scrypt.

## 9. Tests
`pytest tests` runs unit tests with no database. Full flow: follow the demo steps above.
