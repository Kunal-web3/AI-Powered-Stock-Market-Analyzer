import { openuiChatLibrary } from "@openuidev/react-ui/genui-lib";
import { MarketNewsDashboard } from "./components/MarketNewsDashboard";

export const library = openuiChatLibrary.extend({
  components: {
    add: [
      {
        component: MarketNewsDashboard,
        slots: ["Card.children"],
      },
    ],
  },
});
