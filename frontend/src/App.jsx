import { useEffect, useRef, useState } from "react";

const VIDEO_URL = "https://youtu.be/iqrJVLPD_6o";

async function request(path, payload) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || "Something went wrong. Please try again.");
  }
  return data;
}

function Icon({ name, size = 18 }) {
  const shared = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round",
    strokeLinejoin: "round",
    "aria-hidden": true,
  };

  if (name === "arrow") {
    return <svg {...shared}><path d="M5 12h14M13 6l6 6-6 6" /></svg>;
  }
  if (name === "play") {
    return <svg {...shared}><path d="m9 6 10 6-10 6z" fill="currentColor" stroke="none" /></svg>;
  }
  if (name === "spark") {
    return <svg {...shared}><path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3Z" /><path d="m19 16 .8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16Z" /></svg>;
  }
  if (name === "link") {
    return <svg {...shared}><path d="M10 13a5 5 0 0 0 7.1 0l3-3A5 5 0 0 0 13 2.9l-1.7 1.7" /><path d="M14 11a5 5 0 0 0-7.1 0l-3 3A5 5 0 0 0 11 21.1l1.7-1.7" /></svg>;
  }
  return <svg {...shared}><path d="M12 8v4l2.5 1.5" /><circle cx="12" cy="12" r="9" /></svg>;
}

function App() {
  const [question, setQuestion] = useState("");
  const [video, setVideo] = useState(null);
  const [messages, setMessages] = useState([]);
  const [loadingVideo, setLoadingVideo] = useState(true);
  const [loadingAnswer, setLoadingAnswer] = useState(false);
  const [error, setError] = useState("");
  const questionInput = useRef(null);
  const initialLoadStarted = useRef(false);

  async function loadVideo() {
    setError("");
    setLoadingVideo(true);
    try {
      const result = await request("/api/ingest", { url: VIDEO_URL });
      setVideo(result);
      setTimeout(() => questionInput.current?.focus(), 0);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingVideo(false);
    }
  }

  useEffect(() => {
    if (initialLoadStarted.current) return;
    initialLoadStarted.current = true;
    loadVideo();
  }, []);

  async function handleAsk(event) {
    event.preventDefault();
    const trimmedQuestion = question.trim();
    if (!trimmedQuestion || !video) return;
    setError("");
    setLoadingAnswer(true);
    setQuestion("");
    try {
      const result = await request("/api/ask", {
        session_id: video.session_id,
        question: trimmedQuestion,
      });
      setMessages((current) => [
        ...current,
        { question: trimmedQuestion, answer: result.answer, sources: result.sources },
      ]);
    } catch (err) {
      setQuestion(trimmedQuestion);
      setError(err.message);
    } finally {
      setLoadingAnswer(false);
    }
  }

  return (
    <main className="page-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Dragon home">
          <span className="brand-mark"><Icon name="play" size={15} /></span>
          <span>dragon<span className="brand-period">.</span></span>
        </a>
        <div className="topbar-note"><span className="status-dot" /> Most anticipated movie of 2027</div>
      </header>

      <section className="hero">
        <div className="eyebrow"><span className="eyebrow-line" /> MOST ANTICIPATED MOVIE OF 2027</div>
        <h1>Dragon <span>2 Parts</span></h1>
        <p className="hero-copy">
          Explore both parts. Ask anything about the video and get answers grounded in its captions.
        </p>
      </section>

      <section className="workspace" aria-label="YouTube video question and answer">
        <div className="fixed-source">
          <div className="input-label">
            <span className="label-icon"><Icon name="link" size={16} /></span>
            THIS VIDEO
          </div>
          <a href={VIDEO_URL} target="_blank" rel="noreferrer">
            youtube.com/watch?v=iqrJVLPD_6o
            <Icon name="arrow" size={15} />
          </a>
          <div className="form-hint"><Icon name="clock" size={14} /> Captions and search index are cached locally</div>
        </div>

        {error && (
          <div className="error-banner" role="alert">
            {error}
            {!video && <button className="retry-button" type="button" onClick={loadVideo}>Try again</button>}
          </div>
        )}

        {loadingVideo && (
          <div className="loading-card" role="status">
            <span className="spinner spinner-dark" />
            <div><strong>Finding the story in your video</strong><p>Checking captions and preparing them for questions...</p></div>
          </div>
        )}

        {video && !loadingVideo && (
          <div className="video-card">
            <a className="thumbnail" href={video.video_url} target="_blank" rel="noreferrer" aria-label="Open video on YouTube">
              <img src={`https://img.youtube.com/vi/${video.video_id}/mqdefault.jpg`} alt="" />
              <span className="thumbnail-play"><Icon name="play" size={22} /></span>
            </a>
            <div className="video-details">
              <div className="video-kicker"><span className="live-dot" /> VIDEO READY</div>
              <a className="video-url" href={video.video_url} target="_blank" rel="noreferrer">
                youtube.com/watch?v={video.video_id}
              </a>
              <p className="video-meta">
                {video.language} captions{video.is_generated ? " · auto-generated" : " · creator-provided"} · {video.chunk_count} transcript sections
              </p>
            </div>
          </div>
        )}

        {video && (
          <div className="qa-section">
            <div className="section-heading">
              <span className="section-number">01</span>
              <div><h2>What do you want to know?</h2><p>Answers come straight from the video transcript.</p></div>
            </div>

            {messages.length > 0 && (
              <div className="conversation">
                {messages.map((message, index) => (
                  <article className="answer-card" key={`${index}-${message.question}`}>
                    <div className="question-line"><span className="question-marker">Q</span><p>{message.question}</p></div>
                    <div className="answer-line">
                      <span className="answer-marker"><Icon name="spark" size={17} /></span>
                      <div className="answer-content">
                        <p>{message.answer}</p>
                        {message.sources.length > 0 && (
                          <div className="sources">
                            <span className="sources-label">IN THE VIDEO</span>
                            {message.sources.map((source, sourceIndex) => (
                              <a href={source.url} target="_blank" rel="noreferrer" key={`${source.url}-${sourceIndex}`}>
                                <Icon name="play" size={11} /> {source.timestamp}
                              </a>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            )}

            <form className="question-form" onSubmit={handleAsk}>
              <label className="sr-only" htmlFor="question">Ask a question about this video</label>
              <input
                id="question"
                ref={questionInput}
                type="text"
                placeholder="Ask something about this video..."
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                maxLength={2000}
                disabled={loadingAnswer}
                required
              />
              <button className="ask-button" type="submit" aria-label="Ask question" disabled={loadingAnswer || !question.trim()}>
                {loadingAnswer ? <span className="spinner" /> : <Icon name="arrow" size={19} />}
              </button>
            </form>
            <div className="privacy-note"><Icon name="spark" size={13} /> Answers are generated from this video’s captions</div>
          </div>
        )}
      </section>

      <footer className="footer">
        <span>Created by Mahi</span>
        <span>
          Grounded in captions <span className="footer-separator">·</span>{" "}
          <a href="https://x.com/mahi_tarak733" target="_blank" rel="noreferrer">
            X @mahi_tarak733
          </a>
        </span>
      </footer>
    </main>
  );
}

export default App;
