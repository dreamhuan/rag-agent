import "dotenv/config";
import { FaissStore } from "@langchain/community/vectorstores/faiss";
import { embeddings, llm } from "./llm";
import "cheerio";
import { CheerioWebBaseLoader } from "@langchain/community/document_loaders/web/cheerio";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import * as z from "zod";
import { createRetrieverTool } from "@langchain/classic/tools/retriever";
import fs from "fs/promises";
import path from "path";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { HumanMessage, AIMessage, ToolMessage } from "@langchain/core/messages";
import {
  StateGraph,
  START,
  END,
  MessagesAnnotation,
  Command,
} from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";

const STORE_PATH = "faiss_index";
const URLS = [
  "https://lilianweng.github.io/posts/2023-06-23-agent/",
  "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
  "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
];

async function getVectorStore(): Promise<FaissStore> {
  const indexPath = path.join(STORE_PATH, "faiss.index");
  const docstorePath = path.join(STORE_PATH, "docstore.json");

  try {
    await fs.stat(indexPath);
    await fs.stat(docstorePath);
    console.log("✅ FAISS index found. Loading from disk...");
    const vectorStore = await FaissStore.load(STORE_PATH, embeddings);
    console.log("✅ Loading successful");
    return vectorStore;
  } catch {
    console.log("🔄 FAISS index not found. Building from web sources...");
    // 加载网页内容
    const docs = await Promise.all(
      URLS.map((url) => new CheerioWebBaseLoader(url).load())
    );
    const docsList = docs.flat();

    // 分块
    const textSplitter = new RecursiveCharacterTextSplitter({
      chunkSize: 500,
      chunkOverlap: 50,
    });
    const docSplits = await textSplitter.splitDocuments(docsList);
    console.log(`SplitOptions blog posts into ${docSplits.length} chunks.`);

    // 构建 FaissStore 并分批添加
    const vectorStore = new FaissStore(embeddings, {});
    const batchSize = 10;
    for (let i = 0; i < docSplits.length; i += batchSize) {
      const batch = docSplits.slice(i, i + batchSize);
      await vectorStore.addDocuments(batch);
      console.log(`Added batch ${Math.floor(i / batchSize) + 1}`);
    }

    console.log("All documents added. Saving FAISS index...");
    await vectorStore.save(STORE_PATH);
    console.log("💾 FAISS index saved to disk.");
    return vectorStore;
  }
}

async function main() {
  const vectorStore = await getVectorStore();
  const retriever = vectorStore.asRetriever();

  const tool = createRetrieverTool(retriever, {
    name: "retrieve_blog_posts",
    description:
      "Search and return information about Lilian Weng blog posts on LLM agents, prompt engineering, and adversarial attacks on LLMs.",
  });
  const tools = [tool];

  type MessageState = typeof MessagesAnnotation.State;
  async function generateQueryOrRespond(state: MessageState) {
    const { messages } = state;
    const model = llm.bindTools(tools);

    const response = await model.invoke(messages);
    return {
      messages: [response],
    };
  }

  async function gradeDocuments(state: MessageState) {
    const { messages } = state;

    const prompt = ChatPromptTemplate.fromTemplate(
      `You are a grader assessing relevance of retrieved docs to a user question.
Here are the retrieved docs:
\n ------- \n
{context}
\n ------- \n
Here is the user question: {question}
If the content of the docs are relevant to the users question, score them as relevant.
The output must be JSON format, the key is binaryScore, value is 'yes' or 'no'
yes: The docs are relevant to the question.
no: The docs are not relevant to the question.
Just output a json, don't explain.
`
    );

    const gradeDocumentsSchema = z.object({
      binaryScore: z.string().describe("Relevance score 'yes' or 'no'"),
    });

    const model = llm.withStructuredOutput(gradeDocumentsSchema);

    const score = await prompt.pipe(model).invoke({
      question: messages.at(0)?.content,
      context: messages.at(-1)?.content,
    });
    console.log(score);

    if (score.binaryScore === "yes") {
      return new Command({ goto: "generate" });
    }
    return new Command({ goto: "rewrite" });
  }

  async function rewrite(state: MessageState) {
    const { messages } = state;
    const question = messages.at(0)?.content;

    const rewritePrompt = ChatPromptTemplate.fromTemplate(
      `Look at the input and try to reason about the underlying semantic intent / meaning. \n
Here is the initial question:
\n ------- \n
{question}
\n ------- \n
Formulate an improved question:(Just output a new question, don't explain)`
    );
    const response = await rewritePrompt.pipe(llm).invoke({ question });
    return {
      messages: [response],
    };
  }

  async function generate(state: MessageState) {
    const { messages } = state;
    const question = messages.at(0)?.content;
    const context = messages.at(-1)?.content;

    const prompt = ChatPromptTemplate.fromTemplate(
      `You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.
Use three sentences maximum and keep the answer concise.
Question: {question}
Context: {context}`
    );

    const ragChain = prompt.pipe(llm);

    const response = await ragChain.invoke({
      context,
      question,
    });

    return {
      messages: [response],
    };
  }

  // Create a ToolNode for the retriever
  const toolNode = new ToolNode(tools);

  // Helper function to determine if we should retrieve
  function shouldRetrieve(state: MessageState) {
    const { messages } = state;
    const lastMessage = messages.at(-1);

    if (AIMessage.isInstance(lastMessage) && lastMessage?.tool_calls?.length) {
      console.log("shouldRetrieve retrieve");
      return "retrieve";
    }
    return END;
  }

  // Define the graph
  const builder = new StateGraph(MessagesAnnotation)
    .addNode("generateQueryOrRespond", generateQueryOrRespond)
    .addNode("retrieve", toolNode)
    .addNode("gradeDocuments", gradeDocuments)
    .addNode("rewrite", rewrite)
    .addNode("generate", generate)

    .addEdge(START, "generateQueryOrRespond")
    .addConditionalEdges("generateQueryOrRespond", shouldRetrieve)
    .addEdge("retrieve", "gradeDocuments")
    .addEdge("generate", END)
    .addEdge("rewrite", "generateQueryOrRespond");

  // Compile
  const graph = builder.compile();

  const inputs = {
    messages: [
      new HumanMessage(
        "What does Lilian Weng say about types of reward hacking?"
      ),
    ],
  };

  for await (const output of await graph.stream(inputs)) {
    for (const [name, node] of Object.entries(output)) {
      const lastMsg = node?.messages?.at(-1);
      console.log(`Output from node: '${name}'`);
      console.log(
        JSON.stringify(
          {
            type: lastMsg?._getType(),
            content: lastMsg?.content,
            tool_calls: lastMsg?.tool_calls,
          },
          null,
          2
        )
      );
      console.log("---\n");
    }
  }
}

main();
