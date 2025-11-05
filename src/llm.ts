import { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";

const apiKey = process.env.VITE_OPENAI_API_KEY;
const baseURL = process.env.VITE_OPENAI_BASE_URL;
const model = process.env.VITE_OPENAI_MODEL;

export const llm = new ChatOpenAI({
  model,
  configuration: {
    baseURL,
    apiKey,
  },
});

// 输出维度为1024
export const embeddings = new OpenAIEmbeddings({
  model: "text-embedding-v4",
  configuration: {
    baseURL,
    apiKey,
  },
});
