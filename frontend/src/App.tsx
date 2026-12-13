import {
  AgentInterface,
  fetchLLM,
  openAIAdapter,
  openAIMessageFormat,
} from "@openuidev/react-ui";
import "@openuidev/react-ui/styles/index.css";
import "./App.css";
import { library } from "./library";

// Local development uses the Vite /api proxy. Production can set
// VITE_API_BASE_URL to the deployed FastAPI origin (without a trailing slash).
const apiBaseUrl = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

const llm = fetchLLM({
  url: `${apiBaseUrl}/api/chat`,
  streamAdapter: openAIAdapter(),
  messageFormat: openAIMessageFormat,
});

const starters = [
  {
    displayText: "Indian Market Signals",
    prompt: "Analyze the Indian stock market with recent key signals and clearly state the data timestamp.",
    icon: "📊",
  },
  {
    displayText: "Large, Mid & Small Cap",
    prompt: "Compare large-cap, mid-cap and small-cap market conditions using available data.",
    icon: "🧭",
  },
  {
    displayText: "Market News & Events",
    prompt: "Track major Indian stock-market news and group related coverage into events.",
    icon: "📰",
  },
  {
    displayText: "Global Market Connections",
    prompt: "Explain how global market developments may connect with Indian market movements.",
    icon: "🌐",
  },
];

function App() {
  return (
    <div className="app-container">
      <AgentInterface
        llm={llm}
        componentLibrary={library}
        agentName="Market Insight"
        theme={{ mode: "dark" }}
      >
        <AgentInterface.Welcome
          title="Welcome to Market Insight"
          description="Your AI-powered stock market research and analysis assistant."
          image={{ url: "/icon.png" }}
          starters={starters}
          starterVariant="card"
        />
      </AgentInterface>
    </div>
  );
}

export default App;
