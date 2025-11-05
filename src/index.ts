import "dotenv/config";
import { FaissStore } from "@langchain/community/vectorstores/faiss";
import { embeddings, llm } from "./llm";
import "cheerio";
import { CheerioWebBaseLoader } from "@langchain/community/document_loaders/web/cheerio";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import * as z from "zod";
import { tool } from "@langchain/core/tools";
import { createAgent } from "langchain";

const retrieveSchema = z.object({ query: z.string() });

const retrieve = tool(
  async ({ query }) => {
    const retrievedDocs = await vectorStore.similaritySearch(query, 2);
    const serialized = retrievedDocs
      .map(
        (doc) => `Source: ${doc.metadata.source}\nContent: ${doc.pageContent}`
      )
      .join("\n");
    return [serialized, retrievedDocs];
  },
  {
    name: "retrieve",
    description: "Retrieve information related to a query.",
    schema: retrieveSchema,
    responseFormat: "content_and_artifact",
  }
);

const model = llm;
const vectorStore = new FaissStore(embeddings, {});

const tools = [retrieve];
const systemPrompt =
  "You have access to a tool that retrieves context from a blog post. " +
  "Use the tool to help answer user queries.";

const agent = createAgent({ model, tools, systemPrompt });

const pTagSelector = "p";
const cheerioLoader = new CheerioWebBaseLoader(
  "https://lilianweng.github.io/posts/2023-06-23-agent/",
  {
    selector: pTagSelector,
  }
);

main();
async function main() {
  const docs = await cheerioLoader.load();

  console.assert(docs.length === 1);
  console.log(`Total characters: ${docs[0].pageContent.length}`);
  console.log(docs[0].pageContent.slice(0, 500));

  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });
  const allSplits = await splitter.splitDocuments(docs);
  console.log(`Split blog post into ${allSplits.length} sub-documents.`);

  // 👇 关键修复：分批添加，每批不超过 10 个
  const batchSize = 10;
  for (let i = 0; i < allSplits.length; i += batchSize) {
    const batch = allSplits.slice(i, i + batchSize);
    await vectorStore.addDocuments(batch);
    console.log(`Added batch ${Math.floor(i / batchSize) + 1}`);
  }

  console.log("All documents added to vector store.");

  let inputMessage = `What is the standard method for Task Decomposition?
  Once you get the answer, look up common extensions of that method.`;

  let agentInputs = { messages: [{ role: "user", content: inputMessage }] };

  const stream = await agent.stream(agentInputs, {
    streamMode: "values",
  });
  for await (const step of stream) {
    const lastMessage = step.messages[step.messages.length - 1];
    console.log(`[${lastMessage.type}]: ${lastMessage.content}`);
    console.log("-----\n");
  }
}
