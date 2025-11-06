# LangGraph RAG Agent

拉取 React 中文文档仓库到本地

```sh
git clone git@github.com:reactjs/zh-hans.react.dev.git
```

运行矢量数据库

```sh
docker run -d \
  --name chroma-knowledge-db \
  -p 8000:8000 \
  -v "$(pwd)/chroma_data:/chroma/chroma" \
  ghcr.io/chroma-core/chroma:latest
```

修改 src/index.ts 的 basePath 变量，改为文档路径

运行项目

```sh
yarn
yarn dev
```

注： langchain.ts 和 langgraph.ts 仅作为官方文档的学习项目参考，使用了 FAISS 矢量数据库。正式项目使用的 chroma 矢量数据库
