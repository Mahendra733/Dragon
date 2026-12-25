# Dragon — YouTube video Q&A

A small React app that retrieves relevant sections from a YouTube transcript and answers questions about the video with Gemini.

## Requirements

- Python 3.10+
- Node.js 18+
- A [Supadata API key](https://supadata.ai/)
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)

## Run locally

1. Set `SUPADATA_API_KEY` and `GEMINI_API_KEY` in your environment or in a `.env` file in the project root. Do not commit API keys.
2. In a terminal, install and start the backend:

   ```powershell
   cd backend
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   uvicorn main:app --reload
   ```

3. In a second terminal, install and start the React app:

   ```powershell
   cd frontend
   npm install
   npm run dev
   ```

4. Open the local URL printed by Vite (usually `http://localhost:5173`). The app loads the configured video and its transcript automatically.

## How it works

- The frontend is configured for the single video `https://youtu.be/iqrJVLPD_6o`.
- On the first load, the backend asks Supadata for the video's existing English captions using native mode; it does not request an AI-generated transcript. If the video has no accessible captions, loading fails with an error.
- The transcript is cached in `backend/cache` to avoid repeated provider requests. Render's default filesystem is ephemeral, so a restart or redeploy can clear this cache and require another transcript request.
- Local BM25 text search retrieves up to three relevant caption chunks without calling Gemini's embedding API. This saves embedding tokens but matches words rather than meaning, so paraphrased questions may retrieve less relevant context.
- LangChain sends the retrieved chunks and question to `gemini-2.5-flash`. Gemini still uses input and output tokens for each answer; the UI links to the source timestamps.
- Gemini free-tier rate limits can temporarily prevent answering. The app reports quota errors and, when Gemini provides a retry delay, tells you when to try again. Check usage at [Google AI Studio rate limits](https://aistudio.google.com/rate-limit).

## Deploy

### Render backend

Create a Render web service using `backend` as its root directory. Use:

- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

Add these environment variables in Render's Environment settings:

- `SUPADATA_API_KEY` — your Supadata API key
- `GEMINI_API_KEY` — your Gemini API key
- `FRONTEND_ORIGIN` — your deployed Vercel domain, for example `https://your-app.vercel.app`

Keep the keys private; do not add them to source control.

### Vercel frontend

Import the repository into Vercel and set the project root to `frontend`. The included `frontend/vercel.json` routes `/api/*` requests to `https://dragon-zqbu.onrender.com`. If your Render service has a different URL, update that rewrite destination before deploying.

If the Render service or Vercel site URL changes, update the Vercel rewrite and Render's `FRONTEND_ORIGIN`, then redeploy both services. After pushing code changes to the connected Git branch, Render and Vercel will deploy automatically.
