import { useMemo, useState } from "react";
import { defineComponent } from "@openuidev/react-lang";
import { z } from "zod/v4";
import "./MarketNewsDashboard.css";

const ProbabilitySchema = z.object({
  positive: z.number().nullable().optional(),
  negative: z.number().nullable().optional(),
  neutral: z.number().nullable().optional(),
}).nullable().optional();

const CompanySchema = z.object({
  name: z.string(),
  symbol: z.string(),
  sector: z.string().optional(),
});

const MarketNewsArticleSchema = z.object({
  title: z.string(),
  publisher: z.string().nullable().optional(),
  published_at_ist: z.string().nullable().optional(),
  freshness_label: z.string().optional(),
  url: z.string(),
  sentiment: z.enum(["Positive", "Negative", "Neutral", "Unavailable"]).optional(),
  sentiment_confidence_pct: z.number().nullable().optional(),
  sentiment_probabilities_pct: ProbabilitySchema,
  sentiment_model: z.string().optional(),
  sentiment_method: z.string().optional(),
  companies: z.array(CompanySchema).optional(),
  sectors: z.array(z.string()).optional(),
});

const SectorSummarySchema = z.object({
  sector: z.string(),
  articles_count: z.number(),
  companies_count: z.number(),
  companies: z.array(z.string()).optional(),
  sentiment_counts: z.object({
    positive: z.number().optional(),
    negative: z.number().optional(),
    neutral: z.number().optional(),
    unavailable: z.number().optional(),
  }).optional(),
  sentiment_percentages: z.object({
    positive: z.number().optional(),
    negative: z.number().optional(),
    neutral: z.number().optional(),
    unavailable: z.number().optional(),
  }).optional(),
  sentiment: z.string().optional(),
  sentiment_confidence_pct: z.number().nullable().optional(),
  sentiment_probabilities_pct: ProbabilitySchema,
});

const EventGroupSchema = z.object({
  event_id: z.string().optional(),
  event_title: z.string(),
  articles_count: z.number().optional(),
  companies: z.array(z.string()).optional(),
  publishers: z.array(z.string()).optional(),
  latest_published_at_ist: z.string().nullable().optional(),
  sentiment: z.string().optional(),
  sentiment_confidence_pct: z.number().nullable().optional(),
  sentiment_probabilities_pct: ProbabilitySchema,
  sentiment_articles_analyzed: z.number().optional(),
  sentiment_model: z.string().optional(),
  articles: z.array(MarketNewsArticleSchema).optional(),
});

const marketNewsDashboardProps = z.object({
  index: z.string().optional(),
  constituents_searched: z.number().optional(),
  companies_with_news: z.number().optional(),
  articles_found: z.number().optional(),
  data_delay_notice: z.string().optional(),
  sentiment_model: z.string().optional(),
  sentiment_method: z.string().optional(),
  sentiment_status: z.string().optional(),
  sentiment_disclaimer: z.string().optional(),
  overall_sentiment_confidence_pct: z.number().nullable().optional(),
  overall_sentiment_probabilities_pct: ProbabilitySchema,
  articles: z.array(MarketNewsArticleSchema),
  sector_summary: z.array(SectorSummarySchema),
  event_groups: z.array(EventGroupSchema).optional(),
});

type MarketNewsDashboardProps = z.infer<typeof marketNewsDashboardProps>;
type MarketNewsArticle = z.infer<typeof MarketNewsArticleSchema>;
type ProbabilityVector = { positive: number; negative: number; neutral: number };

const SENTIMENTS = [
  { key: "positive", label: "Positive", className: "mid-positive" },
  { key: "neutral", label: "Neutral", className: "mid-neutral" },
  { key: "negative", label: "Negative", className: "mid-negative" },
] as const;

function getArticleSectors(article: MarketNewsArticle): string[] {
  if (article.sectors && article.sectors.length > 0) return article.sectors;
  return [...new Set((article.companies ?? []).map((company) => company.sector).filter(Boolean) as string[])];
}

function formatPublishedAt(value?: string | null): string {
  if (!value) return "Publication date unavailable";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat("en-IN", {
    dateStyle: "medium",
    timeStyle: "short",
    timeZone: "Asia/Kolkata",
  }).format(date) + " IST";
}

function readProbabilityVector(value: unknown): ProbabilityVector | null {
  if (!value || typeof value !== "object") return null;
  const raw = value as Record<string, unknown>;
  const positive = raw.positive;
  const negative = raw.negative;
  const neutral = raw.neutral;
  if (![positive, negative, neutral].every((n) => typeof n === "number" && Number.isFinite(n))) return null;
  return { positive: positive as number, negative: negative as number, neutral: neutral as number };
}

function meanProbabilities(items: Array<{ sentiment_probabilities_pct?: unknown }>): ProbabilityVector | null {
  const vectors = items
    .map((item) => readProbabilityVector(item.sentiment_probabilities_pct))
    .filter((item): item is ProbabilityVector => item !== null);
  if (!vectors.length) return null;
  return {
    positive: vectors.reduce((sum, item) => sum + item.positive, 0) / vectors.length,
    negative: vectors.reduce((sum, item) => sum + item.negative, 0) / vectors.length,
    neutral: vectors.reduce((sum, item) => sum + item.neutral, 0) / vectors.length,
  };
}

function dominantSentiment(probabilities: ProbabilityVector | null): string {
  if (!probabilities) return "Unavailable";
  return (Object.entries(probabilities).sort((a, b) => b[1] - a[1])[0]?.[0] ?? "unavailable").replace(/^./, (c) => c.toUpperCase());
}

function probabilityRows(probabilities: ProbabilityVector | null) {
  if (!probabilities) return null;
  return SENTIMENTS.map((item) => ({
    ...item,
    value: probabilities[item.key],
  }));
}

function ProbabilityBreakdown({ probabilities }: { probabilities: ProbabilityVector | null }) {
  const rows = probabilityRows(probabilities);
  if (!rows) return <p className="mid-muted">Probability breakdown unavailable.</p>;
  return (
    <div className="mid-probability-list">
      {rows.map((item) => (
        <div className="mid-probability-row" key={item.key}>
          <div className="mid-probability-label"><span>{item.label}</span><strong>{item.value.toFixed(2)}%</strong></div>
          <div className="mid-progress-track"><div className={`mid-progress-fill ${item.className}`} style={{ width: `${Math.max(0, Math.min(100, item.value))}%` }} /></div>
        </div>
      ))}
    </div>
  );
}

function MarketNewsDashboardView({ props }: { props: MarketNewsDashboardProps }) {
  const [selectedSector, setSelectedSector] = useState("All Sectors");

  const sectorOptions = useMemo(
    () => props.sector_summary.map((item) => item.sector),
    [props.sector_summary],
  );

  const filteredArticles = useMemo(() => {
    if (selectedSector === "All Sectors") return props.articles;
    return props.articles.filter((article) => getArticleSectors(article).includes(selectedSector));
  }, [props.articles, selectedSector]);

  const companiesCovered = useMemo(() => {
    const names = filteredArticles.flatMap((article) =>
      (article.companies ?? [])
        .filter((company) => selectedSector === "All Sectors" || company.sector === selectedSector)
        .map((company) => company.symbol),
    );
    return [...new Set(names)];
  }, [filteredArticles, selectedSector]);

  const sentimentCounts = useMemo(() => {
    const counts = { Positive: 0, Negative: 0, Neutral: 0, Unavailable: 0 };
    for (const article of filteredArticles) {
      const label = article.sentiment ?? "Unavailable";
      if (label in counts) counts[label as keyof typeof counts] += 1;
      else counts.Unavailable += 1;
    }
    return counts;
  }, [filteredArticles]);

  const aggregateProbabilities = useMemo(
    () => meanProbabilities(filteredArticles),
    [filteredArticles],
  );
  const averageConfidence = aggregateProbabilities
    ? Math.max(aggregateProbabilities.positive, aggregateProbabilities.negative, aggregateProbabilities.neutral)
    : null;

  const visibleSectorSummary = useMemo(() => {
    if (selectedSector !== "All Sectors") {
      return props.sector_summary.filter((item) => item.sector === selectedSector);
    }
    return props.sector_summary;
  }, [props.sector_summary, selectedSector]);

  const visibleEvents = useMemo(() => {
    return (props.event_groups ?? []).map((event) => {
      const eventArticles = (event.articles ?? []).filter((article) =>
        selectedSector === "All Sectors" || getArticleSectors(article).includes(selectedSector),
      );
      const probabilities = meanProbabilities(eventArticles);
      return { ...event, filteredArticles: eventArticles, filteredProbabilities: probabilities };
    }).filter((event) => event.filteredArticles.length > 0);
  }, [props.event_groups, selectedSector]);

  const totalClassified = sentimentCounts.Positive + sentimentCounts.Negative + sentimentCounts.Neutral;
  const sentimentItems = [
    { label: "Positive", count: sentimentCounts.Positive, className: "mid-positive" },
    { label: "Neutral", count: sentimentCounts.Neutral, className: "mid-neutral" },
    { label: "Negative", count: sentimentCounts.Negative, className: "mid-negative" },
  ];

  return (
    <section className="mid-dashboard">
      <header className="mid-header">
        <div>
          <div className="mid-eyebrow">{props.index ?? "NIFTY 50"} · MARKET INTELLIGENCE</div>
          <h2>Sector &amp; FinBERT Sentiment Dashboard</h2>
          <p>Recent market headlines and model-based financial sentiment.</p>
        </div>
        <div className="mid-count-pill">{filteredArticles.length} articles</div>
      </header>

      <div className="mid-notice">
        <strong>Data freshness</strong>
        <span>{props.data_delay_notice ?? "News availability and publication times depend on the provider."}</span>
      </div>

      <div className="mid-stats-grid">
        <div className="mid-stat-card"><span>Articles shown</span><strong>{filteredArticles.length}</strong></div>
        <div className="mid-stat-card"><span>Companies covered</span><strong>{companiesCovered.length}</strong></div>
        <div className="mid-stat-card"><span>Sectors covered</span><strong>{visibleSectorSummary.length}</strong></div>
      </div>

      <section className="mid-section">
        <div className="mid-section-heading"><h3>Filter by sector</h3><span>Filters locally · no new API request</span></div>
        <div className="mid-filter-list" role="group" aria-label="Filter news by sector">
          <button type="button" className={`mid-filter-chip ${selectedSector === "All Sectors" ? "is-active" : ""}`} aria-pressed={selectedSector === "All Sectors"} onClick={() => setSelectedSector("All Sectors")}>
            All Sectors <span>{props.articles.length}</span>
          </button>
          {sectorOptions.map((sector) => {
            const summary = props.sector_summary.find((item) => item.sector === sector);
            return (
              <button key={sector} type="button" className={`mid-filter-chip ${selectedSector === sector ? "is-active" : ""}`} aria-pressed={selectedSector === sector} onClick={() => setSelectedSector(sector)}>
                {sector} <span>{summary?.articles_count ?? 0}</span>
              </button>
            );
          })}
        </div>
      </section>

      <section className="mid-section">
        <div className="mid-section-heading"><h3>FinBERT headline sentiment</h3><span>{props.sentiment_model ?? "ProsusAI/finbert"}</span></div>
        <div className="mid-sentiment-grid">
          {sentimentItems.map((item) => {
            const percentage = totalClassified ? Math.round((item.count / totalClassified) * 100) : 0;
            return (
              <div className="mid-sentiment-card" key={item.label}>
                <div className="mid-sentiment-top"><span>{item.label}</span><strong>{percentage}%</strong></div>
                <div className="mid-progress-track"><div className={`mid-progress-fill ${item.className}`} style={{ width: `${percentage}%` }} /></div>
                <small>{item.count} articles</small>
              </div>
            );
          })}
        </div>
        <div className="mid-model-summary">
          <strong>Average probability confidence: {averageConfidence === null ? "Unavailable" : `${averageConfidence.toFixed(2)}%`}</strong>
          <ProbabilityBreakdown probabilities={aggregateProbabilities} />
        </div>
        <p className="mid-disclaimer">{props.sentiment_disclaimer ?? "FinBERT softmax scores are model estimates, not calibrated accuracy or stock-price predictions."}</p>
      </section>

      <section className="mid-section">
        <div className="mid-section-heading"><h3>{selectedSector === "All Sectors" ? "Sector distribution & sentiment" : `${selectedSector} coverage & sentiment`}</h3><span>{visibleSectorSummary.length} sectors</span></div>
        <div className="mid-sector-list">
          {visibleSectorSummary.map((item) => (
            <div className="mid-sector-row" key={item.sector}>
              <div className="mid-sector-label"><span>{item.sector}</span><strong>{item.articles_count} articles</strong></div>
              <div className="mid-progress-track"><div className="mid-progress-fill mid-sector-fill" style={{ width: `${Math.min(100, Math.round((item.articles_count / Math.max(1, filteredArticles.length)) * 100))}%` }} /></div>
              <small>{item.companies_count} companies · {item.sentiment ?? "Sentiment unavailable"}{typeof item.sentiment_confidence_pct === "number" ? ` · ${item.sentiment_confidence_pct.toFixed(2)}% mean probability` : ""}</small>
              {item.sentiment_probabilities_pct && <ProbabilityBreakdown probabilities={readProbabilityVector(item.sentiment_probabilities_pct)} />}
            </div>
          ))}
          {visibleSectorSummary.length === 0 && <p className="mid-empty">No sector summary is available.</p>}
        </div>
      </section>

      {visibleEvents.length > 0 && (
        <section className="mid-section">
          <div className="mid-section-heading"><h3>Event-level sentiment</h3><span>{visibleEvents.length} event groups</span></div>
          <div className="mid-event-list">
            {visibleEvents.map((event, index) => {
              const probs = event.filteredProbabilities ?? readProbabilityVector(event.sentiment_probabilities_pct);
              const label = dominantSentiment(probs);
              const confidence = probs ? Math.max(probs.positive, probs.negative, probs.neutral) : event.sentiment_confidence_pct;
              return (
                <article className="mid-event-card" key={event.event_id ?? `${event.event_title}-${index}`}>
                  <div className="mid-article-meta"><strong>{label}</strong><span>{event.filteredArticles.length} articles · {event.sentiment_model ?? props.sentiment_model ?? "ProsusAI/finbert"}</span></div>
                  <h4>{event.event_title}</h4>
                  <p>{event.publishers?.join(" · ") ?? "Publishers unavailable"}</p>
                  <strong>{typeof confidence === "number" ? `${confidence.toFixed(2)}% mean probability` : "Confidence unavailable"}</strong>
                  <ProbabilityBreakdown probabilities={probs} />
                </article>
              );
            })}
          </div>
        </section>
      )}

      <section className="mid-section">
        <div className="mid-section-heading"><h3>Latest headlines</h3><span>{filteredArticles.length} matching articles</span></div>
        <div className="mid-article-list">
          {filteredArticles.map((article, index) => {
            const companyNames = (article.companies ?? [])
              .filter((company) => selectedSector === "All Sectors" || company.sector === selectedSector)
              .map((company) => `${company.name} (${company.symbol})`);
            const probabilities = readProbabilityVector(article.sentiment_probabilities_pct);
            return (
              <article className="mid-article-card" key={`${article.url}-${index}`}>
                <div className="mid-article-meta">
                  <span>{article.publisher || "Publisher unavailable"}</span>
                  <span className={`mid-sentiment-tag ${(article.sentiment ?? "unavailable").toLowerCase()}`}>{article.sentiment ?? "Unavailable"}</span>
                </div>
                <h4>{article.title}</h4>
                <p className="mid-article-date">{formatPublishedAt(article.published_at_ist)}</p>
                {companyNames.length > 0 && <p className="mid-company-tags">{companyNames.join(" · ")}</p>}
                <p className="mid-article-confidence">{typeof article.sentiment_confidence_pct === "number" ? `FinBERT confidence: ${article.sentiment_confidence_pct.toFixed(2)}%` : "FinBERT confidence unavailable"}</p>
                <ProbabilityBreakdown probabilities={probabilities} />
                <div className="mid-article-footer"><span>{article.freshness_label ?? "Freshness unavailable"}</span><a href={article.url} target="_blank" rel="noopener noreferrer">Read original article ↗</a></div>
              </article>
            );
          })}
          {filteredArticles.length === 0 && <div className="mid-empty">No articles are available for this sector in the current feed.</div>}
        </div>
      </section>
    </section>
  );
}

export const MarketNewsDashboard = defineComponent({
  name: "MarketNewsDashboard",
  description: "NIFTY 50 market news dashboard with local sector filters, real FinBERT probabilities, event-level sentiment, sector confidence, and freshness metadata. Pass actual backend fields; do not infer missing sentiment values.",
  props: marketNewsDashboardProps,
  component: ({ props }) => <MarketNewsDashboardView props={props} />,
});
