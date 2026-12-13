import time
import requests
import yfinance as yf
from langchain.tools import tool
from MarketInsight.utils.logger import get_logger
from MarketInsight.utils.news_relevance import is_false_positive_company_match

logger = get_logger("Tools")


# --------------------------------------------------------------------------------
# Tool 1: Retrieve Company Stock Price
# --------------------------------------------------------------------------------
@tool('get_stock_price', description="A function that returns the current stock price of a given ticker")
def get_stock_price(ticker: str):
    logger.info(f"Retrieving Stock Price of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return "Error: Invalid ticker provided. Please provide a valid ticker symbol."

    start_time = time.time()

    try:
        stock = yf.Ticker(ticker)
        stock_price = stock.info['regularMarketPrice']
        end_time = time.time()

        if stock_price is None:
            return "No price data available for {ticker}"

        logger.info(f"Retrieved Stock Price of {ticker} in {end_time - start_time:.3f} seconds")
        return stock_price

    except Exception as e:
        logger.error(f"Failed to retrieve stock price of {ticker}: {str(e)}")
        return "Error: Failed to retrieve stock price. Please try again later."


# --------------------------------------------------------------------------------
# Tool 2: Retrieve Company Stock Historical Data
# --------------------------------------------------------------------------------
def get_historical_data(
    ticker: str,
    start_date: str = "",
    end_date: str = "",
    last_n_sessions: int = 5
):
    """
    Fetch the latest completed trading sessions.
    Historical date arguments are retained for compatibility,
    but the latest-session request always takes priority.
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo

    logger.info(f"Retrieving latest historical data for {ticker}")

    if not ticker or not isinstance(ticker, str):
        return {"error": "Invalid ticker provided."}

    try:
        start_time = time.time()

        sessions = max(1, min(int(last_n_sessions), 30))

        stock = yf.Ticker(ticker.strip())

        # Fetch a recent window and select the latest completed sessions.
        historical_data = stock.history(
            period="1mo",
            interval="1d",
            auto_adjust=False,
            actions=False
        )

        if historical_data is None or historical_data.empty:
            return {
                "error": f"No recent historical data available for {ticker}."
            }

        historical_data = historical_data.dropna(
            subset=["Open", "High", "Low", "Close"]
        ).tail(sessions)

        if historical_data.empty:
            return {
                "error": f"No valid trading sessions found for {ticker}."
            }

        records = []

        for session_date, row in historical_data.iterrows():

            volume_value = row.get("Volume")
            volume = (
                int(volume_value)
                if volume_value is not None and volume_value == volume_value
                else None
            )

            records.append({
                "date": session_date.strftime("%Y-%m-%d"),
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "volume": volume
            })

        result = {
            "ticker": ticker.upper(),
            "requested_sessions": sessions,
            "returned_sessions": len(records),
            "data": records,
            "latest_session": records[-1]["date"],
            "source": "Yahoo Finance via yfinance",
            "retrieved_at_ist": datetime.now(
                ZoneInfo("Asia/Kolkata")
            ).isoformat()
        }

        end_time = time.time()

        logger.info(
            f"Retrieved {len(records)} sessions for {ticker} "
            f"in {end_time - start_time:.3f} seconds"
        )

        return result

    except Exception as e:
        logger.exception(
            f"Failed to retrieve historical data for {ticker}: {e}"
        )

        return {
            "error": f"Failed to retrieve historical data: {str(e)}"
        }
# --------------------------------------------------------------------------------
# Tool 3: Retrieve Company Stock News
# --------------------------------------------------------------------------------
@tool('get_stock_news', description="Fetch the latest relevant stock news using the company's resolved name. Returns verified headlines, publishers, publication timestamps and original URLs.")


def get_stock_news(ticker: str):
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    from pathlib import Path
    from dotenv import load_dotenv
    from urllib.request import Request, urlopen
    from urllib.parse import urlencode
    import os
    import json
    import re
    from MarketInsight.utils.sentiment import (
        analyze_headlines,
        aggregate_event_sentiment,
    )

    logger.info(f"Retrieving News of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return {"error": "Invalid ticker provided."}

    try:
        start_time = time.time()

        ticker_upper = ticker.strip().upper()
        ist = ZoneInfo("Asia/Kolkata")
        now = datetime.now(ist)

        # Load the MarketInsight root .env file explicitly.
        project_root = Path(__file__).resolve().parents[2]
        load_dotenv(
            dotenv_path=project_root / ".env",
            override=False
        )

        api_key = os.getenv("NEWSDATA_API_KEY")

        stock = yf.Ticker(ticker.strip())
        info = stock.get_info()

        company_name = (
            info.get("longName")
            or info.get("shortName")
        )

        if not company_name:
            return {
                "error": f"Unable to resolve company name for {ticker}."
            }

        # Remove common legal suffixes.
        search_name = re.sub(
            r"\s+(Limited|Ltd\.?|Incorporated|Inc\.?)$",
            "",
            company_name,
            flags=re.IGNORECASE
        ).strip()

        articles = []
        seen_urls = set()
        seen_titles = set()
        provider_used = None
        newsdata_error = None

        # -----------------------------------------
        # 1. PRIMARY SOURCE: NEWSDATA.IO
        # -----------------------------------------
        if api_key:
            try:
                params = {
                    "q_in_title": f'"{search_name}"',
                    "language": "en",
                    "size": 10,
                    "sort": "pubdatedesc"
                }

                url = (
                    "https://newsdata.io/api/2/news?"
                    + urlencode(params)
                )

                request = Request(
                    url,
                    headers={
                        "X-ACCESS-KEY": api_key,
                        "User-Agent": "MarketInsight/1.0"
                    }
                )

                with urlopen(request, timeout=25) as response:
                    data = json.loads(
                        response.read().decode("utf-8")
                    )

                if data.get("status") != "success":
                    raise RuntimeError(
                        "NewsData.io returned an unsuccessful response."
                    )

                raw_news = data.get("results") or []

                for item in raw_news:
                    title = item.get("title")
                    article_url = item.get("url") or item.get("link")

                    if not title or not article_url:
                        continue

                    # Reject known acronym collisions (for example, RRB NTPC exam news).
                    if is_false_positive_company_match(title, ticker_upper):
                        continue

                    # Additional headline relevance check.
                    if search_name.casefold() not in title.casefold():
                        continue

                    url_key = article_url.strip().lower()
                    title_key = re.sub(
                        r"[^a-z0-9]+",
                        " ",
                        title.casefold()
                    ).strip()

                    if url_key in seen_urls or title_key in seen_titles:
                        continue

                    seen_urls.add(url_key)
                    seen_titles.add(title_key)

                    # Support both publication-date field names.
                    published_raw = (
                        item.get("published_at")
                        or item.get("pubDate")
                    )

                    published_at = None
                    age_days = None

                    if published_raw:
                        try:
                            published_datetime = datetime.fromisoformat(
                                str(published_raw).replace("Z", "+00:00")
                            )

                            if published_datetime.tzinfo is None:
                                published_datetime = published_datetime.replace(
                                    tzinfo=timezone.utc
                                )

                            published_datetime = published_datetime.astimezone(ist)
                            published_at = published_datetime.isoformat()

                            age_days = max(
                                0,
                                (now.date() - published_datetime.date()).days
                            )

                        except (ValueError, TypeError, OverflowError):
                            logger.warning(
                                f"Invalid NewsData publication date: {published_raw}"
                            )

                    if age_days is None:
                        freshness_label = "Date unavailable"
                    elif age_days <= 1:
                        freshness_label = "0–1 days old"
                    elif age_days <= 7:
                        freshness_label = "Within 7 days"
                    else:
                        freshness_label = "Older coverage"

                    publisher_data = item.get("source") or {}

                    if isinstance(publisher_data, dict):
                        publisher = publisher_data.get("name")
                    else:
                        publisher = publisher_data or item.get("source_id")

                    articles.append({
                        "title": title,
                        "publisher": publisher,
                        "published_at_ist": published_at,
                        "age_days": age_days,
                        "freshness_label": freshness_label,
                        "is_within_7_days": (
                            age_days is not None and age_days <= 7
                        ),
                        "url": article_url,
                        "related_tickers": [],
                        "provider": "NewsData.io"
                    })

                if articles:
                    provider_used = "NewsData.io"

            except Exception as news_error:
                newsdata_error = str(news_error)
                logger.warning(
                    f"NewsData.io retrieval failed: {news_error}"
                )

        else:
            newsdata_error = "NEWSDATA_API_KEY is not configured."

        # -----------------------------------------
        # 2. FALLBACK SOURCE: YAHOO FINANCE
        # Run only when NewsData returns no relevant articles.
        # -----------------------------------------
        if not articles:
            try:
                logger.info(
                    f"Using Yahoo Finance fallback for {search_name}"
                )

                search = yf.Search(
                    search_name,
                    news_count=10,
                    max_results=1,
                    include_cb=False
                )

                raw_news = search.news or []

                for item in raw_news:
                    title = item.get("title")
                    article_url = item.get("link")

                    if not title or not article_url:
                        continue

                    if is_false_positive_company_match(title, ticker_upper):
                        continue

                    related = [
                        str(symbol).upper()
                        for symbol in (item.get("relatedTickers") or [])
                    ]

                    if related and ticker_upper not in related:
                        continue

                    url_key = article_url.strip().lower()
                    title_key = re.sub(
                        r"[^a-z0-9]+",
                        " ",
                        title.casefold()
                    ).strip()

                    if url_key in seen_urls or title_key in seen_titles:
                        continue

                    seen_urls.add(url_key)
                    seen_titles.add(title_key)

                    timestamp = item.get("providerPublishTime")
                    published_at = None
                    age_days = None

                    if timestamp:
                        published_datetime = datetime.fromtimestamp(
                            int(timestamp),
                            tz=timezone.utc
                        ).astimezone(ist)

                        published_at = published_datetime.isoformat()

                        age_days = max(
                            0,
                            (now.date() - published_datetime.date()).days
                        )

                    if age_days is None:
                        freshness_label = "Date unavailable"
                    elif age_days <= 1:
                        freshness_label = "0–1 days old"
                    elif age_days <= 7:
                        freshness_label = "Within 7 days"
                    else:
                        freshness_label = "Older coverage"

                    articles.append({
                        "title": title,
                        "publisher": item.get("publisher"),
                        "published_at_ist": published_at,
                        "age_days": age_days,
                        "freshness_label": freshness_label,
                        "is_within_7_days": (
                            age_days is not None and age_days <= 7
                        ),
                        "url": article_url,
                        "related_tickers": related,
                        "provider": "Yahoo Finance"
                    })

                if articles:
                    provider_used = "Yahoo Finance Search via yfinance"

            except Exception as yahoo_error:
                logger.warning(
                    f"Yahoo Finance fallback failed: {yahoo_error}"
                )

        # -----------------------------------------
        # 3. SORT AND FORMAT RESULTS
        # -----------------------------------------
        articles.sort(
            key=lambda article: article["published_at_ist"] or "",
            reverse=True
        )


        articles = articles[:5]

        # -----------------------------------------
        # 4. FINBERT ARTICLE-LEVEL SENTIMENT
        # -----------------------------------------
        try:
            sentiment_predictions = analyze_headlines(
                [article["title"] for article in articles]
            )
        except Exception as sentiment_error:
            logger.exception(
                f"FinBERT sentiment analysis failed for {ticker}: {sentiment_error}"
            )
            sentiment_predictions = [
                {
                    "sentiment": "unavailable",
                    "confidence_pct": None,
                    "probabilities_pct": {
                        "positive": None,
                        "negative": None,
                        "neutral": None,
                    },
                    "model": "ProsusAI/finbert",
                    "method": "unavailable",
                    "error": str(sentiment_error),
                }
                for _ in articles
            ]

        sentiment_summary = {
            "positive": 0,
            "negative": 0,
            "neutral": 0,
            "unavailable": 0,
        }

        for article, prediction in zip(articles, sentiment_predictions):
            label = str(prediction.get("sentiment", "unavailable")).lower()
            if label not in {"positive", "negative", "neutral"}:
                label = "unavailable"

            article["sentiment"] = label.title()
            article["sentiment_confidence_pct"] = prediction.get("confidence_pct")
            article["sentiment_probabilities_pct"] = prediction.get(
                "probabilities_pct"
            )
            article["sentiment_model"] = prediction.get(
                "model", "ProsusAI/finbert"
            )
            article["sentiment_method"] = prediction.get(
                "method", "unavailable"
            )
            sentiment_summary[label] += 1

        overall_sentiment = aggregate_event_sentiment([
            {"probabilities_pct": article.get("sentiment_probabilities_pct")}
            for article in articles
        ])

        # -----------------------------------------
        # 5. GROUP ARTICLES COVERING THE SAME EVENT
        # -----------------------------------------
        event_anchor_terms = {
            "kg", "d6", "basin", "gas", "migration",
            "ongc", "dispute", "settle", "settles",
            "settlement", "claim"
        }

        article_tokens = {
            id(article): set(
                re.findall(
                    r"[a-z0-9]+",
                    (article.get("title") or "").casefold()
                )
            ) & event_anchor_terms
            for article in articles
        }

        event_groups = []

        for article in articles:
            current_tokens = article_tokens[id(article)]

            matching_groups = [
                group for group in event_groups
                if any(
                    len(
                        current_tokens
                        & article_tokens[id(member)]
                    ) >= 2
                    for member in group["articles"]
                )
            ]

            if not matching_groups:
                event_groups.append({
                    "articles": [article]
                })
            else:
                primary_group = matching_groups[0]
                primary_group["articles"].append(article)

                # Merge groups connected by the same event.
                for extra_group in matching_groups[1:]:
                    primary_group["articles"].extend(
                        extra_group["articles"]
                    )
                    event_groups.remove(extra_group)

        formatted_event_groups = []

        for index, group in enumerate(event_groups, 1):
            group_articles = group["articles"]

            combined_tokens = set().union(
                *[
                    article_tokens[id(article)]
                    for article in group_articles
                ]
            )

            if {"kg", "d6", "gas", "dispute"}.issubset(
                combined_tokens
            ):
                event_title = "KG-D6 Gas Dispute Settlement"
            elif {"settle", "dispute"}.issubset(
                combined_tokens
            ):
                event_title = f"{company_name} Dispute Settlement Coverage"
            else:
                event_title = group_articles[0]["title"]

            publishers = list(dict.fromkeys(
                article["publisher"]
                for article in group_articles
                if article.get("publisher")
            ))

            dates = [
                article["published_at_ist"]
                for article in group_articles
                if article.get("published_at_ist")
            ]

            event_sentiment = aggregate_event_sentiment([
                {"probabilities_pct": article.get("sentiment_probabilities_pct")}
                for article in group_articles
            ])

            formatted_event_groups.append({
                "event_id": f"event-{index}",
                "event_title": event_title,
                "articles_count": len(group_articles),
                "publishers": publishers,
                "latest_published_at_ist": max(dates) if dates else None,
                "sentiment": event_sentiment["sentiment"].title(),
                "sentiment_confidence_pct": event_sentiment["confidence_pct"],
                "sentiment_probabilities_pct": event_sentiment["probabilities_pct"],
                "sentiment_articles_analyzed": event_sentiment["articles_analyzed"],
                "sentiment_model": event_sentiment["model"],
                "sentiment_method": event_sentiment["method"],
                "sentiment_disclaimer": event_sentiment["disclaimer"],
                "articles": group_articles
            })

        # -----------------------------------------
        # 5. FRESHNESS COUNTS
        # -----------------------------------------
        fresh_count = sum(
            1 for article in articles
            if article["is_within_7_days"]
        )


        older_count = sum(
            1 for article in articles
            if article["age_days"] is not None
            and article["age_days"] > 7
        )

        result = {
            "ticker": ticker_upper,
            "company_name": company_name,
            "articles_found": len(articles),
            "fresh_articles_found": fresh_count,
            "older_articles_found": older_count,
            "freshness_window_days": 7,
            "coverage_note": "",
            "articles": articles,
            "event_groups": formatted_event_groups,
            "event_groups_found": len(formatted_event_groups),
            "event_grouping_method": "keyword_overlap_heuristic",
            "sentiment_summary": sentiment_summary,
            "overall_headline_sentiment": overall_sentiment["sentiment"].title(),
            "overall_sentiment_confidence_pct": overall_sentiment["confidence_pct"],
            "overall_sentiment_probabilities_pct": overall_sentiment["probabilities_pct"],
            "sentiment_method": "finbert",
            "sentiment_model": "ProsusAI/finbert",
            "sentiment_disclaimer": (
                "FinBERT softmax scores are model confidence estimates, not calibrated "
                "probabilities of market movement or investment outcomes. Event scores "
                "are unweighted averages of article probabilities; repeated coverage "
                "can influence them."
            ),
            "source": provider_used or "No news provider returned results",
            "retrieved_at_ist": now.isoformat()
        }

        if not articles:
            result["message"] = (
                "No relevant news articles were found from either provider."
            )
            result["coverage_note"] = result["message"]

            if newsdata_error:
                result["newsdata_status"] = newsdata_error

        elif fresh_count == 0:
            result["message"] = (
                "No relevant articles from the last 7 days were found. "
                "Available older coverage is displayed with publication dates."
            )
            result["coverage_note"] = result["message"]

        else:
            result["message"] = (
                f"{fresh_count} of {len(articles)} displayed articles "
                "were published within the last 7 days."
            )
            result["coverage_note"] = result["message"]

        logger.info(
            f"Retrieved {len(articles)} articles for {ticker} "
            f"using {provider_used}. "
            f"Fresh articles: {fresh_count}. "
            f"Time: {time.time() - start_time:.3f}s"
        )

        return result

    except Exception as e:
        logger.exception(f"Failed to retrieve news of {ticker}: {e}")

        return {
            "error": f"News retrieval failed: {str(e)}"
        }
# --------------------------------------------------------------------------------
# Tool 4: Retrieve Company's Balance Sheet
# --------------------------------------------------------------------------------
@tool('get_balance_sheet', description="A function that returns the balance sheet of a given ticker")
def get_balance_sheet(ticker: str):
    logger.info(f"Retrieving Balance Sheet of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return "Error: Invalid ticker provided. Please provide a valid ticker symbol."

    try:
        start_time = time.time()
        stock = yf.Ticker(ticker)
        balance_sheet = stock.balance_sheet.to_dict()

        if balance_sheet is None:
            return "No balance sheet available for {ticker}"

        end_time = time.time()
        logger.info(f"Retrieved Balance Sheet of {ticker} in {end_time - start_time:.3f} seconds")
        return balance_sheet

    except Exception as e:
        logger.error(f"Failed to retrieve balance sheet of {ticker}: {str(e)}")
        return "Error: Failed to retrieve balance sheet. Please try again later."


# --------------------------------------------------------------------------------
# Tool 5: Retrieve Company's Income Statement
# --------------------------------------------------------------------------------
@tool('get_income_statement', description="A function that returns the income statement of a given ticker")
def get_income_statement(ticker: str):
    logger.info(f"Retrieving Income Statement of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return "Error: Invalid ticker provided. Please provide a valid ticker symbol."

    try:
        start_time = time.time()
        stock = yf.Ticker(ticker)
        income_statement = stock.financials.to_dict()

        if income_statement is None:
            return "No income statement available for {ticker}"

        end_time = time.time()
        logger.info(f"Retrieved Income Statement of {ticker} in {end_time - start_time:.3f} seconds")
        return income_statement

    except Exception as e:
        logger.error(f"Failed to retrieve income statement of {ticker}: {str(e)}")
        return "Error: Failed to retrieve income statement. Please try again later."


# --------------------------------------------------------------------------------
# Tool 6: Retrieve Company's Cash Flow Statement
# --------------------------------------------------------------------------------
@tool('get_cash_flow', description="A function that returns the cash flow statement of a given ticker")
def get_cash_flow(ticker: str):
    logger.info(f"Retrieving Cash Flow of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return "Error: Invalid ticker provided. Please provide a valid ticker symbol."

    try:
        start_time = time.time()
        stock = yf.Ticker(ticker)
        cash_flow = stock.cashflow.to_dict()

        if cash_flow is None:
            return "No cash flow available for {ticker}"

        end_time = time.time()
        logger.info(f"Retrieved Cash Flow of {ticker} in {end_time - start_time:.3f} seconds")
        return cash_flow

    except Exception as e:
        logger.error(f"Failed to retrieve cash flow of {ticker}: {str(e)}")
        return "Error: Failed to retrieve cash flow. Please try again later."

# --------------------------------------------------------------------------------
# Tool 7: Retrieve Company Info & Ratios
# --------------------------------------------------------------------------------
@tool('get_company_info', description="A function that returns company profile and key financial ratios")
def get_company_info(ticker: str):
    logger.info(f"Retrieving Company Info of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return "Error: Invalid ticker provided. Please provide a valid ticker symbol."

    try:
        start_time = time.time()
        stock = yf.Ticker(ticker)
        info = stock.info

        if info is None:
            return "No company info available for {ticker}"

        end_time = time.time()
        logger.info(f"Retrieved Company Info of {ticker} in {end_time - start_time:.3f} seconds")
        return info

    except Exception as e:
        logger.error(f"Failed to retrieve company info of {ticker}: {str(e)}")
        return "Error: Failed to retrieve company info. Please try again later."

# --------------------------------------------------------------------------------
# Tool 8: Retrieve Dividend History
# --------------------------------------------------------------------------------
@tool('get_dividends', description="A function that returns the dividend payment history of a given ticker")
def get_dividends(ticker: str):
    logger.info(f"Retrieving Dividends of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return "Error: Invalid ticker provided. Please provide a valid ticker symbol."

    try:
        start_time = time.time()
        stock = yf.Ticker(ticker)
        dividends = stock.dividends.to_dict()

        if dividends is None:
            return "No dividends available for {ticker}"

        end_time = time.time()
        logger.info(f"Retrieved Dividends of {ticker} in {end_time - start_time:.3f} seconds")
        return dividends

    except Exception as e:
        logger.error(f"Failed to retrieve dividends of {ticker}: {str(e)}")
        return "Error: Failed to retrieve dividends. Please try again later."

# --------------------------------------------------------------------------------
# Tool 9: Retrieve Stock Split History
# --------------------------------------------------------------------------------
@tool('get_splits', description="A function that returns the stock split history of a given ticker")
def get_splits(ticker: str):
    logger.info(f"Retrieving Stock Splits of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return "Error: Invalid ticker provided. Please provide a valid ticker symbol."

    try:
        start_time = time.time()
        stock = yf.Ticker(ticker)
        splits = stock.splits.to_dict()

        if splits is None:
            return "No stock splits available for {ticker}"

        end_time = time.time()
        logger.info(f"Retrieved Stock Splits of {ticker} in {end_time - start_time:.3f} seconds")
        return splits

    except Exception as e:
        logger.error(f"Failed to retrieve stock splits of {ticker}: {str(e)}")
        return "Error: Failed to retrieve stock splits. Please try again later."


# --------------------------------------------------------------------------------
# Tool 10: Retrieve Institutional Holders
# --------------------------------------------------------------------------------
@tool('get_institutional_holders', description="A function that returns the institutional ownership data of a given ticker")
def get_institutional_holders(ticker: str):
    logger.info(f"Retrieving Institutional Holders of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return "Error: Invalid ticker provided. Please provide a valid ticker symbol."

    try:
        start_time = time.time()
        stock = yf.Ticker(ticker)
        holders = stock.institutional_holders.to_dict()

        if holders is None:
            return "No institutional holders available for {ticker}"

        end_time = time.time()
        logger.info(f"Retrieved Institutional Holders of {ticker} in {end_time - start_time:.3f} seconds")
        return holders

    except Exception as e:
        logger.error(f"Failed to retrieve institutional holders of {ticker}: {str(e)}")
        return "Error: Failed to retrieve institutional holders. Please try again later."

# --------------------------------------------------------------------------------
# Tool 11: Retrieve Major Share Holders
# --------------------------------------------------------------------------------
@tool('get_major_shareholders', description="A function that returns the major share holder data of a given ticker")
def get_major_shareholders(ticker: str):
    logger.info(f"Retrieving Major Share Holders of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return "Error: Invalid ticker provided. Please provide a valid ticker symbol."

    try:
        start_time = time.time()
        stock = yf.Ticker(ticker)
        holders = stock.major_holders.to_dict()

        if holders is None:
            return "No major share holders available for {ticker}"

        end_time = time.time()
        logger.info(f"Retrieved Major Share Holders of {ticker} in {end_time - start_time:.3f} seconds")
        return holders

    except Exception as e:
        logger.error(f"Failed to retrieve major share holders of {ticker}: {str(e)}")
        return "Error: Failed to retrieve major share holders. Please try again later."

# --------------------------------------------------------------------------------
# Tool 12: Retrieve Mutual Fund Holders
# --------------------------------------------------------------------------------
@tool('get_mutual_fund_holders', description="A function that returns the mutual fund ownership data of a given ticker")
def get_mutual_fund_holders(ticker: str):
    logger.info(f"Retrieving Mutual Fund Holders of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return "Error: Invalid ticker provided. Please provide a valid ticker symbol."

    try:
        start_time = time.time()
        stock = yf.Ticker(ticker)
        holders = stock.mutualfund_holders.to_dict()

        if holders is None:
            return "No mutual fund holders available for {ticker}"

        end_time = time.time()
        logger.info(f"Retrieved Mutual Fund Holders of {ticker} in {end_time - start_time:.3f} seconds")
        return holders

    except Exception as e:
        logger.error(f"Failed to retrieve mutual fund holders of {ticker}: {str(e)}")
        return "Error: Failed to retrieve mutual fund holders. Please try again later."

# --------------------------------------------------------------------------------
# Tool 13: Retrieve Insider Transactions
# --------------------------------------------------------------------------------
@tool('get_insider_transactions', description="A function that returns the insider buy/sell transactions of a given ticker")
def get_insider_transactions(ticker: str):
    logger.info(f"Retrieving Insider Transactions of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return "Error: Invalid ticker provided. Please provide a valid ticker symbol."

    try:
        start_time = time.time()
        stock = yf.Ticker(ticker)
        insider_txn = stock.insider_transactions.to_dict()

        if insider_txn is None:
            return "No insider transactions available for {ticker}"

        end_time = time.time()
        logger.info(f"Retrieved Insider Transactions of {ticker} in {end_time - start_time:.3f} seconds")
        return insider_txn

    except Exception as e:
        logger.error(f"Failed to retrieve insider transactions of {ticker}: {str(e)}")
        return "Error: Failed to retrieve insider transactions. Please try again later."

# --------------------------------------------------------------------------------
# Tool 14: Retrieve Analyst Recommendations
# --------------------------------------------------------------------------------
@tool('get_analyst_recommendations', description="A function that returns the analyst recommendations of a given ticker")
def get_analyst_recommendations(ticker: str):
    logger.info(f"Retrieving Analyst Recommendations of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return "Error: Invalid ticker provided. Please provide a valid ticker symbol."

    try:
        start_time = time.time()
        stock = yf.Ticker(ticker)
        recommendations = stock.recommendations.to_dict()

        if recommendations is None:
            return "No analyst recommendations available for {ticker}"

        end_time = time.time()
        logger.info(f"Retrieved Analyst Recommendations of {ticker} in {end_time - start_time:.3f} seconds")
        return recommendations

    except Exception as e:
        logger.error(f"Failed to retrieve analyst recommendations of {ticker}: {str(e)}")
        return "Error: Failed to retrieve analyst recommendations. Please try again later."

# --------------------------------------------------------------------------------
# Tool 15: Retrieve Analyst Recommendations Summary
# --------------------------------------------------------------------------------
@tool('get_analyst_recommendations_summary', description="A function that returns the analyst recommendations summary of a given ticker")
def get_analyst_recommendations_summary(ticker: str):
    logger.info(f"Retrieving Analyst Recommendations Summary of {ticker}")

    if not ticker or not isinstance(ticker, str):
        return "Error: Invalid ticker provided. Please provide a valid ticker symbol."

    try:
        start_time = time.time()
        stock = yf.Ticker(ticker)
        recommendations = stock.recommendations_summary.to_dict()

        if recommendations is None:
            return "No analyst recommendations summary available for {ticker}"

        end_time = time.time()
        logger.info(f"Retrieved Analyst Recommendations Summary of {ticker} in {end_time - start_time:.3f} seconds")
        return recommendations

    except Exception as e:
        logger.error(f"Failed to retrieve analyst recommendations summary of {ticker}: {str(e)}")
        return "Error: Failed to retrieve analyst recommendations summary. Please try again later."

# --------------------------------------------------------------------------------
# Tool 16: Retrieve Company's Ticker/Symbol
# --------------------------------------------------------------------------------
@tool('get_ticker', description="A function that returns the ticker/symbol of a given company")
def get_ticker(company_name: str):
    logger.info("Retrieving Ticker of {company_name}")

    if not company_name or not isinstance(company_name, str):
        return "Error: Invalid company name provided. Please provide a valid company name."

    try:
        start_time = time.time()
        url = f"https://query2.finance.yahoo.com/v1/finance/search?q={company_name}"
        response = requests.get(url)

        if response.status_code == 200:
            data = response.json()
            ticker = data['quotes'][0]['symbol']
            end_time = time.time()
            logger.info(f"Retrieved Ticker of {company_name} in {end_time - start_time:.3f} seconds")
            return ticker
        else:
            return "Error: Failed to retrieve ticker. Please try again later."

    except Exception as e:
        logger.error(f"Failed to retrieve ticker of {company_name}: {str(e)}")
        return "Error: Failed to retrieve ticker. Please try again later."

#-----------------------------------------------------------------

# --------------------------------------------------------------------------------
# Tool: Retrieve NIFTY 50 Market-Wide News
# --------------------------------------------------------------------------------

# The Free plan has a daily credit cap and a 12-hour news delay. A two-hour
# cache avoids wasteful repeated ten-group refreshes while keeping the feed
# reasonably current for a delayed-news plan.
_NIFTY50_NEWS_CACHE_TTL_SECONDS = 2 * 60 * 60
_NIFTY50_NEWS_CACHE = {
    "timestamp": 0.0,
    "max_articles": None,
    "result": None
}


@tool(
    "get_market_news",
    description=(
        "Fetch recent Indian market news across all 50 NIFTY 50 constituent "
        "companies. Returns headlines, publishers, publication dates, "
        "company matches, source links, freshness information, sector summaries "
        "and rule-based headline sentiment estimates."
    )
)
def get_market_news(max_articles: int = 20):
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    from pathlib import Path
    from dotenv import load_dotenv
    from concurrent.futures import ThreadPoolExecutor
    from copy import deepcopy
    import os
    import re
    from MarketInsight.utils.sentiment import (
        analyze_headlines,
        aggregate_event_sentiment,
    )

    start_time = time.time()

    try:
        max_articles = max(1, min(int(max_articles), 50))
    except (ValueError, TypeError):
        max_articles = 20

    # Return cached results to avoid repeated API credit usage.
    if (
        _NIFTY50_NEWS_CACHE["result"] is not None
        and _NIFTY50_NEWS_CACHE["max_articles"] == max_articles
        and time.time() - _NIFTY50_NEWS_CACHE["timestamp"] < _NIFTY50_NEWS_CACHE_TTL_SECONDS
    ):
        cached_result = deepcopy(_NIFTY50_NEWS_CACHE["result"])
        cached_result["cache_hit"] = True
        return cached_result

    try:
        ist = ZoneInfo("Asia/Kolkata")
        now = datetime.now(ist)

        project_root = Path(__file__).resolve().parents[2]

        load_dotenv(
            dotenv_path=project_root / ".env",
            override=False
        )

        api_key = os.getenv("NEWSDATA_API_KEY")

        if not api_key:
            return {
                "error": "NEWSDATA_API_KEY is not configured.",
                "source": "NewsData.io"
            }

        # NIFTY 50 constituent list (October 2026).
        # Format: company name, NSE symbol, search phrase, extra aliases.

        constituents = [
            ("Adani Enterprises", "ADANIENT", "Adani Enterprises", []),
            ("Adani Ports", "ADANIPORTS", "Adani Ports", []),
            ("Apollo Hospitals", "APOLLOHOSP", "Apollo Hospitals", []),
            ("Asian Paints", "ASIANPAINT", "Asian Paints", []),
            ("Axis Bank", "AXISBANK", "Axis Bank", []),

            ("BSE", "BSE", "BSE", []),
            ("Bajaj Auto", "BAJAJ-AUTO", "Bajaj Auto", []),
            ("Bajaj Finance", "BAJFINANCE", "Bajaj Finance", []),
            ("Bajaj Finserv", "BAJAJFINSV", "Bajaj Finserv", []),
            ("Bharat Electronics", "BEL", "Bharat Electronics", ["BEL"]),

            ("Bharti Airtel", "BHARTIARTL", "Bharti Airtel", []),
            ("Cipla", "CIPLA", "Cipla", []),
            ("Coal India", "COALINDIA", "Coal India", []),
            ("Dr Reddy's Laboratories", "DRREDDY", "Dr Reddy", ["Dr Reddys"]),
            ("Eicher Motors", "EICHERMOT", "Eicher Motors", []),

            ("Eternal", "ETERNAL", "Eternal", ["Zomato"]),
            ("Grasim Industries", "GRASIM", "Grasim Industries", []),
            ("HCL Technologies", "HCLTECH", "HCL Technologies", ["HCL Tech"]),
            ("HDFC Bank", "HDFCBANK", "HDFC Bank", []),
            ("HDFC Life", "HDFCLIFE", "HDFC Life", []),

            ("Hindalco", "HINDALCO", "Hindalco", []),
            ("Hindustan Unilever", "HINDUNILVR", "Hindustan Unilever", ["HUL"]),
            ("ICICI Bank", "ICICIBANK", "ICICI Bank", []),
            ("ITC", "ITC", "ITC", []),
            ("Infosys", "INFY", "Infosys", []),

            ("InterGlobe Aviation", "INDIGO", "IndiGo", ["InterGlobe Aviation"]),
            ("JSW Steel", "JSWSTEEL", "JSW Steel", []),
            ("Jio Financial Services", "JIOFIN", "Jio Financial", []),
            ("Kotak Mahindra Bank", "KOTAKBANK", "Kotak Mahindra", []),
            ("Larsen & Toubro", "LT", "L&T", ["Larsen Toubro", "Larsen & Toubro"]),

            ("Mahindra & Mahindra", "M&M", "Mahindra & Mahindra", ["Mahindra Mahindra", "M&M"]),
            ("Maruti Suzuki", "MARUTI", "Maruti Suzuki", []),
            ("Max Healthcare", "MAXHEALTH", "Max Healthcare", []),
            ("NTPC", "NTPC", "NTPC", []),
            ("Nestle India", "NESTLEIND", "Nestle India", []),

            ("ONGC", "ONGC", "ONGC", []),
            ("Power Grid", "POWERGRID", "Power Grid", []),
            ("Reliance Industries", "RELIANCE", "Reliance Industries", ["RIL"]),
            ("SBI Life", "SBILIFE", "SBI Life", []),
            ("Shriram Finance", "SHRIRAMFIN", "Shriram Finance", []),

            ("State Bank of India", "SBIN", "State Bank of India", []),
            ("Sun Pharma", "SUNPHARMA", "Sun Pharma", ["Sun Pharmaceutical"]),
            ("Tata Consultancy Services", "TCS", "TCS", ["Tata Consultancy Services"]),
            ("Tata Consumer Products", "TATACONSUM", "Tata Consumer", []),
            ("Tata Motors Passenger Vehicles", "TMPV", "Tata Motors", []),

            ("Tata Steel", "TATASTEEL", "Tata Steel", []),
            ("Tech Mahindra", "TECHM", "Tech Mahindra", []),
            ("Titan", "TITAN", "Titan", []),
            ("Trent", "TRENT", "Trent", []),
            ("UltraTech Cement", "ULTRACEMCO", "UltraTech Cement", [])
        ]

        if len(constituents) != 50:
            raise ValueError("NIFTY 50 constituent list must contain 50 companies.")

        # Ten groups, five companies per API request.
        query_groups = [
            constituents[i:i + 5]
            for i in range(0, len(constituents), 5)
        ]

        def normalize(value):
            return " ".join(
                re.findall(r"[a-z0-9]+", str(value).casefold())
            )

        # Search one group of five constituents.
        def fetch_news_group(group_info):
            group_index, group = group_info

            query = " OR ".join(
                f'"{company[2]}"'
                for company in group
            )

            if len(query) > 100:
                return group_index, group, [], (
                    f"Query exceeds Free-plan character limit: {len(query)}"
                )

            params = {
                "q_in_title": query,
                "country": "in",
                "language": "en",
                "size": 10,
                "sort": "pubdatedesc",
                "timezone": "Asia/Kolkata"
            }

            try:
                response = requests.get(
                    "https://newsdata.io/api/2/news",
                    params=params,
                    headers={
                        "X-ACCESS-KEY": api_key,
                        "User-Agent": "MarketInsight/1.0"
                    },
                    timeout=25
                )

                response.raise_for_status()
                payload = response.json()

                if payload.get("status") != "success":
                    raise RuntimeError(
                        str(payload.get("results", "API request failed"))
                    )

                return (
                    group_index,
                    group,
                    payload.get("results") or [],
                    None
                )

            except Exception as error:
                return group_index, group, [], str(error)

        # Five concurrent requests maximum.
        with ThreadPoolExecutor(max_workers=5) as executor:
            group_results = list(
                executor.map(
                    fetch_news_group,
                    enumerate(query_groups)
                )
            )

        article_map = {}
        errors = []
        requests_with_results = 0

        for group_index, group, raw_articles, error in group_results:

            if error:
                errors.append({
                    "query_group": group_index + 1,
                    "error": error
                })
                continue

            if raw_articles:
                requests_with_results += 1

            for item in raw_articles:
                title = item.get("title")
                article_url = item.get("url")

                if not title or not article_url:
                    continue

                normalized_title = normalize(title)

                ticker_tags = item.get("ticker") or []

                if isinstance(ticker_tags, str):
                    ticker_tags = [ticker_tags]

                ticker_tags = {
                    str(symbol).upper()
                    for symbol in ticker_tags
                }

                matched_companies = []

                for company_name, symbol, query_term, aliases in group:

                    # NTPC is also used in the unrelated "RRB NTPC" recruitment exam name.
                    if is_false_positive_company_match(title, symbol):
                        continue

                    company_terms = [
                        company_name,
                        query_term,
                        *aliases
                    ]

                    title_match = any(
                        (
                            " " + normalize(term) + " "
                        ) in (
                            " " + normalized_title + " "
                        )
                        for term in company_terms
                        if normalize(term)
                    )

                    ticker_match = symbol.upper() in ticker_tags

                    if title_match or ticker_match:
                        matched_companies.append({
                            "name": company_name,
                            "symbol": symbol
                        })

                # Never assign an unrelated headline to a company.
                if not matched_companies:
                    continue

                published_raw = item.get("published_at")
                published_at = None
                age_days = None
                age_hours = None

                if published_raw:
                    try:
                        published_datetime = datetime.fromisoformat(
                            str(published_raw).replace("Z", "+00:00")
                        )

                        if published_datetime.tzinfo is None:
                            published_datetime = published_datetime.replace(
                                tzinfo=timezone.utc
                            )

                        published_datetime = published_datetime.astimezone(ist)

                        published_at = published_datetime.isoformat()

                        age_seconds = max(
                            0,
                            (now - published_datetime).total_seconds()
                        )

                        age_hours = round(age_seconds / 3600, 2)
                        age_days = int(age_seconds // 86400)

                    except (ValueError, TypeError, OverflowError):
                        logger.warning(
                            f"Invalid market news publication date: {published_raw}"
                        )

                if age_hours is None:
                    freshness_label = "Date unavailable"
                elif age_hours <= 48:
                    freshness_label = "Within 48 hours"
                elif age_hours <= 168:
                    freshness_label = "Within 7 days"
                else:
                    freshness_label = "Older coverage"

                source_data = item.get("source") or {}

                if isinstance(source_data, dict):
                    publisher = source_data.get("name")
                else:
                    publisher = source_data

                if not publisher:
                    publisher = item.get("source_id")

                url_key = article_url.strip().lower()

                if url_key in article_map:
                    existing = article_map[url_key]

                    known_symbols = {
                        company["symbol"]
                        for company in existing["companies"]
                    }

                    for company in matched_companies:
                        if company["symbol"] not in known_symbols:
                            existing["companies"].append(company)
                            existing["symbols"].append(company["symbol"])
                            known_symbols.add(company["symbol"])

                    continue

                article_map[url_key] = {
                    "title": title,
                    "publisher": publisher,
                    "published_at_ist": published_at,
                    "age_days": age_days,
                    "age_hours": age_hours,
                    "freshness_label": freshness_label,
                    "is_within_48_hours": (
                        age_hours is not None and age_hours <= 48
                    ),
                    "url": article_url,
                    "companies": matched_companies,
                    "symbols": [
                        company["symbol"]
                        for company in matched_companies
                    ],
                    "provider": "NewsData.io"
                }


        articles = list(article_map.values())

        articles.sort(
            key=lambda article: article["published_at_ist"] or "",
            reverse=True
        )

        articles = articles[:max_articles]

        # -----------------------------------------
        # SECTOR CLASSIFICATION
        # -----------------------------------------
        sector_by_symbol = {
            "ADANIENT": "Infrastructure & Diversified",
            "ADANIPORTS": "Ports & Logistics",
            "APOLLOHOSP": "Healthcare",
            "ASIANPAINT": "Consumer Goods",
            "AXISBANK": "Banking",
            "BSE": "Financial Services",
            "BAJAJ-AUTO": "Automobiles",
            "BAJFINANCE": "Financial Services",
            "BAJAJFINSV": "Financial Services",
            "BEL": "Defence & Capital Goods",
            "BHARTIARTL": "Telecom",
            "CIPLA": "Pharmaceuticals",
            "COALINDIA": "Metals & Mining",
            "DRREDDY": "Pharmaceuticals",
            "EICHERMOT": "Automobiles",
            "ETERNAL": "Consumer & Retail",
            "GRASIM": "Cement & Materials",
            "HCLTECH": "Information Technology",
            "HDFCBANK": "Banking",
            "HDFCLIFE": "Insurance",
            "HINDALCO": "Metals & Mining",
            "HINDUNILVR": "FMCG",
            "ICICIBANK": "Banking",
            "ITC": "FMCG",
            "INFY": "Information Technology",
            "INDIGO": "Aviation",
            "JSWSTEEL": "Metals & Mining",
            "JIOFIN": "Financial Services",
            "KOTAKBANK": "Banking",
            "LT": "Infrastructure & Engineering",
            "M&M": "Automobiles",
            "MARUTI": "Automobiles",
            "MAXHEALTH": "Healthcare",
            "NTPC": "Power & Utilities",
            "NESTLEIND": "FMCG",
            "ONGC": "Oil & Gas",
            "POWERGRID": "Power & Utilities",
            "RELIANCE": "Energy & Diversified",
            "SBILIFE": "Insurance",
            "SHRIRAMFIN": "Financial Services",
            "SBIN": "Banking",
            "SUNPHARMA": "Pharmaceuticals",
            "TCS": "Information Technology",
            "TATACONSUM": "FMCG",
            "TMPV": "Automobiles",
            "TATASTEEL": "Metals & Mining",
            "TECHM": "Information Technology",
            "TITAN": "Consumer & Retail",
            "TRENT": "Consumer & Retail",
            "ULTRACEMCO": "Cement & Materials"
        }

        # Analyze all retrieved headlines with FinBERT in batches.
        try:
            sentiment_predictions = analyze_headlines(
                [article["title"] for article in articles]
            )
            sentiment_status = "success"
        except Exception as sentiment_error:
            logger.exception(
                f"FinBERT market sentiment analysis failed: {sentiment_error}"
            )
            sentiment_status = "unavailable"
            sentiment_predictions = [
                {
                    "sentiment": "unavailable",
                    "confidence_pct": None,
                    "probabilities_pct": {
                        "positive": None,
                        "negative": None,
                        "neutral": None,
                    },
                    "model": "ProsusAI/finbert",
                    "method": "unavailable",
                    "error": str(sentiment_error),
                }
                for _ in articles
            ]

        sector_stats = {}
        sentiment_summary = {
            "positive": 0,
            "negative": 0,
            "neutral": 0,
            "unavailable": 0,
        }

        # -----------------------------------------
        # ENRICH EACH ARTICLE
        # -----------------------------------------
        for article, prediction in zip(articles, sentiment_predictions):

            article_sectors = set()

            for company in article["companies"]:
                symbol = company["symbol"]

                sector = sector_by_symbol.get(
                    symbol,
                    "Other"
                )

                company["sector"] = sector
                article_sectors.add(sector)

                sector_stats.setdefault(
                    sector,
                    {
                        "sector": sector,
                        "articles_count": 0,
                        "companies": set(),
                        "sentiment_counts": {
                            "positive": 0,
                            "negative": 0,
                            "neutral": 0,
                            "unavailable": 0,
                        },
                        "sentiment_probability_vectors": []
                    }
                )

                sector_stats[sector]["companies"].add(symbol)

            article["sectors"] = sorted(article_sectors)

            # FinBERT article-level sentiment and model probabilities.
            sentiment = str(
                prediction.get("sentiment", "unavailable")
            ).lower()
            if sentiment not in {"positive", "negative", "neutral"}:
                sentiment = "unavailable"

            article["sentiment"] = sentiment.title()
            article["sentiment_confidence_pct"] = prediction.get(
                "confidence_pct"
            )
            article["sentiment_probabilities_pct"] = prediction.get(
                "probabilities_pct"
            )
            article["sentiment_model"] = prediction.get(
                "model", "ProsusAI/finbert"
            )
            article["sentiment_method"] = prediction.get(
                "method", "unavailable"
            )

            sentiment_summary[sentiment] += 1

            probabilities = article.get("sentiment_probabilities_pct")

            # Count each article once per associated sector.
            for sector in article_sectors:
                sector_stats[sector]["articles_count"] += 1
                sector_stats[sector]["sentiment_counts"][sentiment] += 1
                if (
                    isinstance(probabilities, dict)
                    and all(
                        isinstance(probabilities.get(label), (int, float))
                        for label in ("positive", "negative", "neutral")
                    )
                ):
                    sector_stats[sector]["sentiment_probability_vectors"].append(
                        probabilities
                    )

        # -----------------------------------------
        # EVENT-LEVEL CLUSTERING AND SENTIMENT
        # -----------------------------------------
        event_stop_words = {
            "a", "an", "the", "of", "for", "after", "its", "with",
            "by", "to", "on", "and", "from", "in", "as", "at",
            "is", "are", "be", "will", "can", "says", "said",
            "india", "indian", "stock", "stocks", "shares", "market",
            "company", "companies", "share", "nifty"
        }

        event_clusters = []

        for article in articles:
            article_tokens = (
                set(normalize(article["title"]).split()) - event_stop_words
            )
            article_symbols = set(article.get("symbols") or [])
            best_cluster = None
            best_similarity = 0.0

            for cluster in event_clusters:
                shared_symbols = article_symbols & cluster["symbols"]
                union_tokens = article_tokens | cluster["tokens"]
                intersection_tokens = article_tokens & cluster["tokens"]
                similarity = (
                    len(intersection_tokens) / len(union_tokens)
                    if union_tokens else 0.0
                )

                # Require related companies plus meaningful headline overlap.
                # This avoids merging unrelated stories about the same issuer.
                if shared_symbols and similarity >= 0.42 and similarity > best_similarity:
                    best_cluster = cluster
                    best_similarity = similarity

            if best_cluster is None:
                event_clusters.append({
                    "articles": [article],
                    "tokens": set(article_tokens),
                    "symbols": set(article_symbols)
                })
            else:
                best_cluster["articles"].append(article)
                best_cluster["tokens"].update(article_tokens)
                best_cluster["symbols"].update(article_symbols)

        event_groups = []

        for index, cluster in enumerate(event_clusters, 1):
            group_articles = cluster["articles"]
            event_sentiment = aggregate_event_sentiment([
                {"probabilities_pct": item.get("sentiment_probabilities_pct")}
                for item in group_articles
            ])
            event_publishers = list(dict.fromkeys(
                item.get("publisher")
                for item in group_articles
                if item.get("publisher")
            ))
            event_dates = [
                item["published_at_ist"]
                for item in group_articles
                if item.get("published_at_ist")
            ]
            event_companies = list(dict.fromkeys(
                company["name"]
                for item in group_articles
                for company in item.get("companies", [])
            ))

            event_groups.append({
                "event_id": f"market-event-{index}",
                "event_title": group_articles[0]["title"],
                "articles_count": len(group_articles),
                "companies": event_companies,
                "publishers": event_publishers,
                "latest_published_at_ist": max(event_dates) if event_dates else None,
                "sentiment": event_sentiment["sentiment"].title(),
                "sentiment_confidence_pct": event_sentiment["confidence_pct"],
                "sentiment_probabilities_pct": event_sentiment["probabilities_pct"],
                "sentiment_articles_analyzed": event_sentiment["articles_analyzed"],
                "sentiment_model": event_sentiment["model"],
                "sentiment_method": event_sentiment["method"],
                "sentiment_disclaimer": event_sentiment["disclaimer"],
                "articles": group_articles
            })

        # -----------------------------------------
        # SECTOR SUMMARY
        # -----------------------------------------
        sector_summary = []

        for sector, stats in sector_stats.items():
            sector_article_count = stats["articles_count"]
            sector_sentiment_counts = dict(stats["sentiment_counts"])
            sector_sentiment_percentages = {
                sentiment: round(
                    count / sector_article_count * 100, 1
                ) if sector_article_count else 0.0
                for sentiment, count in sector_sentiment_counts.items()
            }

            sector_sentiment = aggregate_event_sentiment([
                {"probabilities_pct": vector}
                for vector in stats["sentiment_probability_vectors"]
            ])

            sector_summary.append({
                "sector": sector,
                "articles_count": sector_article_count,
                "companies_count": len(stats["companies"]),
                "companies": sorted(stats["companies"]),
                "sentiment_counts": sector_sentiment_counts,
                "sentiment_percentages": sector_sentiment_percentages,
                "sentiment": sector_sentiment["sentiment"].title(),
                "sentiment_confidence_pct": sector_sentiment["confidence_pct"],
                "sentiment_probabilities_pct": sector_sentiment["probabilities_pct"],
                "sentiment_articles_analyzed": sector_sentiment["articles_analyzed"]
            })

        sector_summary.sort(
            key=lambda item: item["articles_count"],
            reverse=True
        )

        companies_covered = {
            company["symbol"]
            for article in articles
            for company in article["companies"]
        }

        fresh_count = sum(
            1
            for article in articles
            if article["is_within_48_hours"]
        )

        sentiment_total = sum(
            sentiment_summary[label]
            for label in ("positive", "negative", "neutral")
        )
        sentiment_percentages = {
            label: round(sentiment_summary[label] / sentiment_total * 100, 1)
            if sentiment_total else 0.0
            for label in ("positive", "negative", "neutral")
        }

        overall_headline_sentiment = aggregate_event_sentiment([
            {"probabilities_pct": article.get("sentiment_probabilities_pct")}
            for article in articles
        ])
        dominant_headline_sentiment = overall_headline_sentiment["sentiment"].title()

        result = {
            "status": "success" if articles else (
                "partial" if errors else "success"
            ),
            "index": "NIFTY 50",
            "constituents_reference_date": "2026-10-28",
            "constituents_searched": len(constituents),
            "companies_with_news": len(companies_covered),
            "articles_found": len(articles),
            "fresh_articles_48h": fresh_count,
            "sectors_covered": len(sector_summary),
            "sector_summary": sector_summary,
            "event_groups": event_groups,
            "event_groups_found": len(event_groups),
            "event_grouping_method": "headline_token_jaccard_and_company_overlap",
            "event_grouping_disclaimer": (
                "Event clusters are heuristic headline-similarity groups, not verified events."
            ),
            "available_sectors": [
                item["sector"] for item in sector_summary
            ],
            "sentiment_summary": sentiment_summary,
            "sentiment_percentages": sentiment_percentages,
            "dominant_headline_sentiment": dominant_headline_sentiment,
            "overall_sentiment_confidence_pct": overall_headline_sentiment["confidence_pct"],
            "overall_sentiment_probabilities_pct": overall_headline_sentiment["probabilities_pct"],
            "sentiment_articles_analyzed": overall_headline_sentiment["articles_analyzed"],
            "sentiment_method": "finbert" if sentiment_status == "success" else "unavailable",
            "sentiment_model": "ProsusAI/finbert",
            "sentiment_status": sentiment_status,
            "sentiment_disclaimer": (
                "FinBERT softmax scores are model confidence estimates, not calibrated "
                "probabilities of market movement or investment outcomes. Sector and "
                "overall scores are unweighted means of article probabilities; repeated "
                "coverage can influence them."
            ),
            "sector_classification_method": "project_defined_constituent_mapping",
            "query_groups_total": len(query_groups),
            "api_requests_with_results": requests_with_results,
            "estimated_credits_used": requests_with_results,
            "articles": articles,
            "source": "NewsData.io",
            "data_delay_notice": (
                "Free-plan news may be delayed by up to 12 hours "
                "and is limited to the past 48 hours."
            ),
            "retrieved_at_ist": now.isoformat(),
            "cache_ttl_seconds": _NIFTY50_NEWS_CACHE_TTL_SECONDS,
            "cache_hit": False,
            "errors": errors
        }

        logger.info(
            f"NIFTY 50 news: {len(articles)} articles, "
            f"{len(companies_covered)} companies, "
            f"{requests_with_results} requests with results, "
            f"sentiment={sentiment_status}, "
            f"{time.time() - start_time:.3f}s"
        )

        if articles:
            _NIFTY50_NEWS_CACHE["timestamp"] = time.time()
            _NIFTY50_NEWS_CACHE["max_articles"] = max_articles
            _NIFTY50_NEWS_CACHE["result"] = deepcopy(result)

        return result

    except Exception as error:
        logger.exception(f"NIFTY 50 market news retrieval failed: {error}")

        return {
            "status": "error",
            "error": str(error),
            "source": "NewsData.io"
        }
