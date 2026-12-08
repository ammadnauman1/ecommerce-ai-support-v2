# Ecommerce Intelligent Support & Knowledge Pipeline

FastAPI app deployed on Vercel (zero-config Python runtime).

- Entry point: `index.py` (exports `app`)
- Health check: `/health` (also `/api/health`)
- Env vars: see `.env.example`
- Local run: `pip install -r requirements.txt && uvicorn index:app --reload`
