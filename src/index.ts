import "dotenv/config";
import "cheerio";
import { HumanMessage } from "@langchain/core/messages";
import { createGraph } from "./graph";
import { listAllFiles } from "./utils/listAllFiles";

async function main() {
  const basePath = "./zh-hans.react.dev/src/content/blog";

  const fileList = await listAllFiles(basePath);
  console.log(fileList);

  // const links = [
  //   // "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
  //   "./zh-hans.react.dev/src/content/blog/2025/02/14/sunsetting-create-react-app.md",
  // ];

  const graph = await createGraph(fileList);
  // const query = "What about create-react-app?";
  const query = "详细介绍 react 19 新特性";
  const inputs = {
    messages: [new HumanMessage(query)],
  };

  for await (const output of await graph.stream(inputs)) {
    for (const [name, node] of Object.entries(output)) {
      const lastMsg = node?.messages?.at(-1);
      console.log(`Output from node: '${name}'`);
      console.log(
        JSON.stringify(
          {
            type: lastMsg?.type,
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
