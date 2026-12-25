# Dragon — YouTube video Q&A

A small React app that retrieves relevant sections from a YouTube transcript and answers questions about the video with Gemini.

## Requirements

- Python 3.10+
- Node.js 18+
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)

## Run locally

1. Create a `.env` file in the project root by copying `.env.example`, then set `GEMINI_API_KEY`.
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

4. Open the local URL printed by Vite (usually `http://localhost:5173`). The app loads the configured video automatically; ask a question after its captions load.

## How it works

- The frontend is configured for the single video `https://youtu.be/iqrJVLPD_6o`. The backend loads its publicly accessible captions with `youtube-transcript-api`, preferring English when available.
- Caption chunks are cached in `backend/cache/` and reused across page loads and backend restarts.
- Local BM25 text search retrieves up to three relevant caption chunks without calling Gemini's embedding API. This saves embedding tokens but matches words rather than meaning, so paraphrased questions may retrieve less relevant context.
- LangChain sends the retrieved chunks and question to `gemini-2.5-flash`. Gemini still uses input and output tokens for each answer; the UI links to the source timestamps.
- Gemini free-tier rate limits can temporarily prevent answering. The app reports quota errors and, when Gemini provides a retry delay, tells you when to try again. Check usage at [Google AI Studio rate limits](https://aistudio.google.com/rate-limit).

To refresh the saved captions, stop the backend, delete the matching video JSON file from `backend/cache/`, then start the backend again.

This app uses the public YouTube transcript interface, not the YouTube Data API captions-download endpoint. That official endpoint requires OAuth authorization and generally only allows a video's authorized owner to download its captions. Transcript availability and access can also vary by video, region, or YouTube policy.
