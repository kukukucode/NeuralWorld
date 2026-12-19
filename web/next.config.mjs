import { fileURLToPath } from "node:url";

export default {
  output: "export",
  agentRules: false,
  experimental: { agentUpgrade: false },
  devIndicators: false,
  turbopack: { root: fileURLToPath(new URL("../", import.meta.url)) },
};
