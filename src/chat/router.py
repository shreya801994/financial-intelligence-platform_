"""
router.py
=========
Intent router for the Financial Chat Assistant.

Given a user query and optional ticker, decides which pipeline branches to run
and collects their outputs:

  1. Ticker resolution  – extract ticker symbol or company name from query.
  2. RAG / stored docs  – cosine similarity search over stored document chunks.
  3. Live filing fetch  – when stored context is missing/stale, fetch recent SEC
                          10-Q/10-K/8-K filings, chunk, embed, and index them.
  4. Analytics & news   – 3-month price/return/volatility metrics (PostgreSQL
                          with Yahoo Finance fallback) + recent news headlines.
  5. Internal sentiment – run ``fin_news_model`` on retrieved news headlines and
                          document chunks (never on the user's raw question).
"""

from __future__ import annotations

import datetime as dt
import html
import logging
import os
import re
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

_SEC_HEADERS = {
    "User-Agent": "FinancialIntelligencePlatform/1.0 (research@finintel.local)",
    "Accept-Encoding": "gzip, deflate",
}
_CIK_CACHE: Dict[str, str] = {}

# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------


def route(
    query: str,
    ticker: Optional[str] = None,
    allow_pdf_fetch: bool = True,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Route the query through the pipeline branches and return structured context."""
    resolved_ticker = (ticker.strip().upper() if ticker and ticker.strip() else None) or _extract_ticker(query)

    result: Dict[str, Any] = {
        "query": query,
        "ticker": resolved_ticker,
        "sentiment": None,
        "rag_chunks": [],
        "pdf_chunks": [],
        "analytics": None,
        "news": [],
    }

    # ── Stored Docs / RAG ───────────────────────────────────────────────────
    rag_filters: Dict[str, Any] = {}
    if resolved_ticker:
        rag_filters["ticker"] = resolved_ticker
    result["rag_chunks"] = _run_rag(query, top_k=top_k, filters=rag_filters or None)

    # ── Live Filing / PDF Fetch (when stored chunks are missing or stale) ───
    if allow_pdf_fetch and resolved_ticker and _needs_fresh_docs(result["rag_chunks"]):
        result["pdf_chunks"] = _run_pdf_fetch(query, resolved_ticker, top_k=top_k)

    # ── Analytics & Recent News ─────────────────────────────────────────────
    if resolved_ticker:
        result["analytics"] = _run_analytics(resolved_ticker)
        result["news"] = _fetch_ticker_news(resolved_ticker, limit=6)

    # ── Internal Sentiment (only on retrieved news & document chunks) ───────
    evidence_texts: List[str] = []
    for item in result["news"]:
        text = " ".join(p for p in [item.get("title", ""), item.get("summary", "")] if p).strip()
        if text:
            evidence_texts.append(text)
    for chunk in (result["rag_chunks"] + result["pdf_chunks"])[:5]:
        content = (chunk.get("content") or "").strip()
        if content:
            evidence_texts.append(content[:600])

    if evidence_texts:
        result["sentiment"] = _run_sentiment_on_texts(evidence_texts)

    return result


# ---------------------------------------------------------------------------
# Ticker & Query Helpers
# ---------------------------------------------------------------------------

_TICKER_RE = re.compile(r"\b([A-Z]{1,5})\b")
_KNOWN_TICKERS = {
    "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "META", "NVDA", "TSLA",
    "BRK", "JPM", "JNJ", "UNH", "V", "PG", "XOM", "HD", "MA", "BAC",
    "SPY", "QQQ", "GLD", "SLV", "USO", "TLT", "AMD", "INTC", "NFLX", "AVGO",
}
_COMPANY_TO_TICKER = {
    "apple": "AAPL",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "meta": "META",
    "facebook": "META",
    "nvidia": "NVDA",
    "tesla": "TSLA",
    "berkshire": "BRK",
    "jpmorgan": "JPM",
    "visa": "V",
    "netflix": "NFLX",
    "amd": "AMD",
    "intel": "INTC",
    "broadcom": "AVGO",
    "johnson": "JNJ",
    "exxon": "XOM",
    "walmart": "WMT",
}


def _extract_ticker(query: str) -> Optional[str]:
    """Extract a known ticker symbol or company name from the query."""
    for token in _TICKER_RE.findall(query.upper()):
        if token in _KNOWN_TICKERS:
            return token
    lower_tokens = re.findall(r"[a-z]+", query.lower())
    for word in lower_tokens:
        if word in _COMPANY_TO_TICKER:
            return _COMPANY_TO_TICKER[word]
    return None


def _needs_fresh_docs(chunks: List[Dict[str, Any]], max_age_days: int = 7) -> bool:
    """Return True when stored chunks are sparse (< 2) or older than ``max_age_days``."""
    if len(chunks) < 2:
        return True
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=max_age_days)
    for c in chunks:
        fetched = c.get("fetched_at")
        if fetched is None:
            continue
        if isinstance(fetched, dt.datetime):
            if fetched.tzinfo is None:
                fetched = fetched.replace(tzinfo=dt.timezone.utc)
            if fetched >= cutoff:
                return False
    return True


# ---------------------------------------------------------------------------
# Internal Sentiment (on retrieved evidence only)
# ---------------------------------------------------------------------------


def _is_lightweight_mode() -> bool:
    return os.getenv("LIGHTWEIGHT_PRODUCTION", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _run_sentiment_on_texts(texts: List[str]) -> Optional[Dict[str, Any]]:
    """Run ``fin_news_model`` across retrieved texts and aggregate scores."""
    if not texts:
        return None
    if _is_lightweight_mode():
        res = _keyword_sentiment(" ".join(texts))
        res["source_count"] = len(texts[:8])
        return res
    try:
        from src.ml.fin_news_model import batch_predict

        preds = batch_predict(texts[:8])
        if not preds:
            return None
        agg = {"bearish": 0.0, "neutral": 0.0, "bullish": 0.0}
        for pred in preds:
            scores = pred.get("scores", {})
            for k in agg:
                agg[k] += float(scores.get(k, 0.0))
        n = len(preds)
        avg_scores = {k: round(v / n, 4) for k, v in agg.items()}
        best_label = max(avg_scores, key=avg_scores.__getitem__)
        return {
            "label": best_label,
            "confidence": avg_scores[best_label],
            "scores": avg_scores,
            "source_count": n,
        }
    except Exception as exc:
        log.warning("Sentiment inference on evidence failed: %s", exc)
        return _keyword_sentiment(" ".join(texts))


def _keyword_sentiment(text: str) -> Dict[str, Any]:
    """Keyword-based fallback when the ML model is unavailable."""
    q = text.lower()
    bullish_words = {"rise", "rising", "up", "gain", "rally", "bullish", "buy", "positive", "growth", "beat", "surge"}
    bearish_words = {"fall", "falling", "drop", "down", "loss", "bearish", "sell", "negative", "crash", "decline", "miss", "slump", "curb", "ban", "tariff"}
    bull_hits = sum(1 for w in bullish_words if w in q)
    bear_hits = sum(1 for w in bearish_words if w in q)
    if bull_hits > bear_hits:
        label, conf = "bullish", 0.65
    elif bear_hits > bull_hits:
        label, conf = "bearish", 0.65
    else:
        label, conf = "neutral", 0.5
    scores = {"bearish": 0.15, "neutral": 0.15, "bullish": 0.15}
    scores[label] = conf
    return {"label": label, "confidence": conf, "scores": scores}


# ---------------------------------------------------------------------------
# RAG & SEC Filing Fetch
# ---------------------------------------------------------------------------


def _run_rag(
    query: str,
    top_k: int,
    filters: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Retrieve stored chunks from ``document_chunks``."""
    try:
        from src.rag.retriever import retrieve

        return retrieve(query, top_k=top_k, filters=filters)
    except Exception as exc:
        log.warning("RAG retrieval failed: %s", exc)
        return []


def _resolve_cik(ticker: str) -> Optional[str]:
    """Look up zero-padded 10-digit SEC CIK for ``ticker``."""
    t_upper = ticker.upper()
    if t_upper in _CIK_CACHE:
        return _CIK_CACHE[t_upper]
    try:
        import httpx

        with httpx.Client(timeout=8.0, headers=_SEC_HEADERS) as client:
            resp = client.get("https://www.sec.gov/files/company_tickers.json")
            resp.raise_for_status()
            data = resp.json()
        for entry in data.values():
            sym = str(entry.get("ticker", "")).upper()
            cik = str(entry.get("cik_str", "")).zfill(10)
            if sym:
                _CIK_CACHE[sym] = cik
        return _CIK_CACHE.get(t_upper)
    except Exception as exc:
        log.warning("SEC CIK lookup failed for %s: %s", ticker, exc)
        return None


def _html_to_text(raw_html: str, max_chars: int = 80000) -> str:
    """Strip scripts/styles/iXBRL hidden metadata and HTML tags into readable text."""
    # Inline XBRL filings begin with large <ix:header>/<ix:hidden> tag blocks full of
    # taxonomy URIs and context IDs; strip them before extracting prose.
    cleaned = re.sub(
        r"(?is)<(script|style|ix:header|ix:hidden)\b[^>]*>.*?</\1>",
        " ",
        raw_html,
    )
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # If leading XBRL/header boilerplate remains, jump to the SEC filing body marker.
    body_match = re.search(
        r"(UNITED STATES SECURITIES AND EXCHANGE COMMISSION|PART\s+I[\.\s—-]+FINANCIAL\s+INFORMATION|Item\s+1\.\s+Financial\s+Statements|Item\s+2\.\s+Management)",
        cleaned,
        re.IGNORECASE,
    )
    if body_match and body_match.start() < 15000:
        cleaned = cleaned[body_match.start():]

    return cleaned[:max_chars]


def _run_pdf_fetch(
    query: str,
    ticker: Optional[str],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Fetch the latest SEC 10-Q/10-K/8-K filing for ``ticker``, index it, and return top chunks."""
    if not ticker:
        return []

    cik = _resolve_cik(ticker)
    if not cik:
        return []

    try:
        import httpx

        with httpx.Client(timeout=12.0, headers=_SEC_HEADERS, follow_redirects=True) as client:
            sub_url = f"https://data.sec.gov/submissions/CIK{cik}.json"
            sub_resp = client.get(sub_url)
            sub_resp.raise_for_status()
            recent = sub_resp.json().get("filings", {}).get("recent", {})

            forms = recent.get("form", [])
            acc_nums = recent.get("accessionNumber", [])
            primary_docs = recent.get("primaryDocument", [])
            filing_dates = recent.get("filingDate", [])

            target_idx = None
            for priority_form in ("10-Q", "10-K", "8-K"):
                for i, f in enumerate(forms):
                    if f == priority_form:
                        target_idx = i
                        break
                if target_idx is not None:
                    break

            if target_idx is None:
                return []

            form_type = forms[target_idx]
            acc_no_nodash = acc_nums[target_idx].replace("-", "")
            primary_doc = primary_docs[target_idx]
            filing_date = filing_dates[target_idx] if target_idx < len(filing_dates) else ""
            cik_int = str(int(cik))
            filing_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_no_nodash}/{primary_doc}"

            if primary_doc.lower().endswith(".pdf"):
                from src.rag.web_pdf_fetcher import fetch_pdf

                pdf_data = fetch_pdf(filing_url)
                text = pdf_data.get("content", "")
            else:
                doc_resp = client.get(filing_url)
                doc_resp.raise_for_status()
                text = _html_to_text(doc_resp.text)

            if not text:
                return []

            meta = {
                "ticker": ticker.upper(),
                "doc_type": form_type,
                "filing_date": filing_date,
                "title": f"{ticker.upper()} SEC Form {form_type} ({filing_date})",
            }

            # Try to index into DB and retrieve top matching chunks
            try:
                from src.rag.ingestor import ingest_text
                from src.rag.retriever import retrieve

                ingest_text(text, source_url=filing_url, metadata=meta)
                retrieved = retrieve(query, top_k=top_k, filters={"ticker": ticker.upper()})
                if retrieved:
                    return retrieved
            except Exception as exc:
                log.warning("Could not persist SEC chunks to DB (%s); returning in-memory excerpts.", exc)

            # In-memory semantic ranking fallback when DB is unavailable
            from src.rag.chunker import chunk_text

            chunks = chunk_text(text)[:30]
            if not chunks:
                return []

            ranked_chunks = chunks[:top_k]
            try:
                if _is_lightweight_mode():
                    q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
                    ranked_chunks = sorted(
                        chunks,
                        key=lambda c: len(
                            q_tokens
                            & set(re.findall(r"[a-z0-9]+", c["content"].lower()))
                        ),
                        reverse=True,
                    )[:top_k]
                else:
                    import numpy as np
                    from src.rag.embedder import embed_texts

                    q_vec = embed_texts([query])[0].astype(np.float32)
                    c_vecs = embed_texts([c["content"] for c in chunks]).astype(
                        np.float32
                    )
                    scores = c_vecs @ q_vec
                    top_idx = np.argsort(scores)[::-1][:top_k]
                    ranked_chunks = [chunks[int(i)] for i in top_idx]
            except Exception as exc:
                log.warning("In-memory chunk ranking failed (%s); returning leading chunks.", exc)

            now = dt.datetime.now(dt.timezone.utc)
            return [
                {
                    "content": c["content"],
                    "metadata": meta,
                    "source_url": filing_url,
                    "fetched_at": now,
                }
                for c in ranked_chunks
            ]
    except Exception as exc:
        log.warning("SEC filing fetch failed for %s: %s", ticker, exc)
        return []


# ---------------------------------------------------------------------------
# Analytics & News
# ---------------------------------------------------------------------------


def _summarize_price_df(ticker: str, df: Any, data_source: str) -> Optional[Dict[str, Any]]:
    """Compute 3-month return and 20-day annualised volatility from an OHLCV DataFrame."""
    from src.analytics.returns import compute_daily_returns
    from src.analytics.volatility import compute_volatility

    if df is None or df.empty:
        return None

    df = df.copy()
    # Prefer split/dividend-adjusted close when available
    if "adj_close" in df.columns and df["adj_close"].notna().all() and (df["adj_close"] > 0).all():
        price_col = "adj_close"
    else:
        price_col = "close_price"

    # Limit to last ~3 months (63 trading days) + buffer for 20-day rolling vol
    df = df.tail(85).reset_index(drop=True)
    df = compute_daily_returns(df, price_col=price_col)
    vol_df = compute_volatility(df, windows=(20,))

    recent_3m = df.tail(63)
    last = recent_3m.iloc[-1]
    latest_close = float(last[price_col])
    prev_close = float(recent_3m.iloc[-2][price_col]) if len(recent_3m) >= 2 else None
    daily_change_pct = (
        round(((latest_close - prev_close) / prev_close) * 100, 2)
        if prev_close and prev_close > 0
        else None
    )
    first_close = float(recent_3m.iloc[0][price_col])
    period_return_pct = (
        round(((latest_close - first_close) / first_close) * 100, 2)
        if first_close > 0 and len(recent_3m) >= 2
        else None
    )
    mean_return = float(recent_3m["daily_return"].mean())

    latest_vol_pct = None
    if "vol_20d_pct" in vol_df.columns and not vol_df.empty:
        val = vol_df["vol_20d_pct"].dropna()
        if not val.empty:
            latest_vol_pct = round(float(val.iloc[-1]), 2)

    return {
        "ticker": ticker,
        "latest_close": round(latest_close, 2),
        "prev_close": round(prev_close, 2) if prev_close is not None else None,
        "daily_change_pct": daily_change_pct,
        "period_return_pct": period_return_pct,
        "latest_date": str(last["price_date"])[:10],
        "mean_daily_return_pct": round(mean_return * 100, 4),
        "latest_volatility_pct": latest_vol_pct,
        "data_source": data_source,
    }


def _run_analytics(ticker: str) -> Optional[Dict[str, Any]]:
    """Pull recent price metrics from PostgreSQL, with Yahoo Finance fallback."""
    try:
        from src.analytics.loader import AnalyticsLoader

        with AnalyticsLoader() as loader:
            df = loader.load_prices(ticker)

        summary = _summarize_price_df(ticker, df, "PostgreSQL — stock_prices table")
        if summary is not None:
            return summary
    except Exception as exc:
        log.warning("PostgreSQL analytics fetch failed for %s: %s", ticker, exc)

    try:
        import yfinance as yf

        hist = yf.Ticker(ticker).history(period="6mo", interval="1d")
        if hist.empty:
            return None
        hist = hist.reset_index()
        date_col = "Date" if "Date" in hist.columns else hist.columns[0]
        df = hist.rename(columns={date_col: "price_date", "Close": "close_price"})
        cols = ["price_date", "close_price"]
        return _summarize_price_df(ticker, df[cols], "Yahoo Finance (live)")
    except Exception as exc:
        log.warning("Yahoo Finance fallback failed for %s: %s", ticker, exc)
        return None


def _fetch_ticker_news(ticker: str, limit: int = 6) -> List[Dict[str, str]]:
    """Fetch recent news headlines and summaries for ``ticker`` via yfinance."""
    try:
        import yfinance as yf

        raw_news = yf.Ticker(ticker).news or []
        items: List[Dict[str, str]] = []
        for entry in raw_news[:limit]:
            content = entry.get("content") if isinstance(entry.get("content"), dict) else entry
            title = (content.get("title") or "").strip()
            if not title:
                continue
            summary = (content.get("summary") or content.get("description") or "").strip()
            provider = content.get("provider")
            publisher = (
                provider.get("displayName") if isinstance(provider, dict) else content.get("publisher")
            ) or "Yahoo Finance"
            canon = content.get("canonicalUrl")
            link = (
                canon.get("url") if isinstance(canon, dict) else content.get("link")
            ) or ""
            pub_date = str(content.get("pubDate") or "")[:10]
            items.append({
                "title": title,
                "summary": summary,
                "publisher": publisher,
                "url": link,
                "published_at": pub_date,
            })
        return items
    except Exception as exc:
        log.warning("News fetch failed for %s: %s", ticker, exc)
        return []
