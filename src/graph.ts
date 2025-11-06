import { llm } from "./llm";
import "cheerio";
import * as z from "zod";
import { createRetrieverTool } from "@langchain/classic/tools/retriever";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { AIMessage, SystemMessage } from "@langchain/core/messages";
import {
  StateGraph,
  START,
  END,
  MessagesAnnotation,
  Command,
} from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { getVectorStore } from "./utils/getVectorStore";

export async function createGraph(fileList: string[]) {
  const vectorStore = await getVectorStore(fileList);
  const retriever = vectorStore.asRetriever();

  const tool = createRetrieverTool(retriever, {
    name: "retriever",
    description: "搜索并返回有关 React 的博文信息",
  });
  const tools = [tool];

  type MessageState = typeof MessagesAnnotation.State;
  async function generateQueryOrRespond(state: MessageState) {
    const { messages } = state;
    const model = llm.bindTools(tools);

    const sys = new SystemMessage(
      "你是一个人工智能助手，具备搜索现有数据能力。根据用户对话上下文判断是否需要搜索，如果需要则调用'retriever'工具，如果不需要则根据上下文输出总结性内容。调用'retriever'时参数使用中文"
    );

    const response = await model.invoke([sys, ...messages]);
    return {
      messages: [response],
    };
  }

  async function gradeDocuments(state: MessageState) {
    const { messages } = state;

    const prompt = ChatPromptTemplate.fromTemplate(
      `您是一名评分员，负责评估检索到的文档与用户问题的相关性。
以下是检索到的文档：
\n ------- \n
{context}
\n ------- \n
以下是用户问题： {question}
如果文档的内容与用户的问题相关，则将其评分为相关。
输出必须是 JSON 格式，键是 "binaryScore"，值是 "yes" 或 "no"
yes: 文档与问题相关。
no: 文档与问题无关。
只需输出 json，无需解释。`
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
      `查看输入内容，并尝试推理其背后的语义意图/含义。
这里是最初的问题：
\n ------- \n
{question}
\n ------- \n
提出一个改进的问题：（只需输出一个新问题，无需解释）`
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
      `你是问题解答任务的助手。
使用以下检索到的上下文回答问题。
如果不知道答案，就说不知道。
最多使用三句话，答案要简明扼要。
问题: {question}
语境: {context}`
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

  // 判断是否需要调用搜索
  function shouldRetrieve(state: MessageState) {
    const { messages } = state;
    const lastMessage = messages.at(-1);

    if (AIMessage.isInstance(lastMessage) && lastMessage?.tool_calls?.length) {
      console.log("shouldRetrieve retrieve");
      return "retrieve";
    }
    console.log("shouldRetrieve generate");
    return "generate";
  }

  const toolNode = new ToolNode(tools);

  const builder = new StateGraph(MessagesAnnotation)
    .addNode("generateQueryOrRespond", generateQueryOrRespond) // 工具调用
    .addNode("retrieve", toolNode) // 搜索工具
    .addNode("gradeDocuments", gradeDocuments, {
      ends: ["generate", "rewrite"],
    }) // 判断结果是否符合query
    .addNode("rewrite", rewrite) // 重写query
    .addNode("generate", generate) // 生成

    .addEdge(START, "generateQueryOrRespond")
    .addConditionalEdges("generateQueryOrRespond", shouldRetrieve)
    .addEdge("retrieve", "gradeDocuments")
    .addEdge("generate", END)
    .addEdge("rewrite", "generateQueryOrRespond");

  const graph = builder.compile();
  return graph;
}
