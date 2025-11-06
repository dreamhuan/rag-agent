import { Chroma } from "@langchain/community/vectorstores/chroma";
import { CheerioWebBaseLoader } from "@langchain/community/document_loaders/web/cheerio";
import { TextLoader } from "@langchain/classic/document_loaders/fs/text";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { Document } from "@langchain/core/documents";
import * as fs from "fs/promises";
import * as path from "path";
import { createHash } from "crypto";
import { embeddings } from "../llm";

const CHROMA_URL = "http://localhost:8000";
const COLLECTION_NAME = "knowledge_base";
const METADATA_FILE = "./chroma_data/metadata.json";

// 生成内容指纹
function fingerprint(content: string): string {
  return createHash("sha256").update(content).digest("hex");
}

// 加载原始内容（不分块）
async function loadContent(source: string): Promise<string> {
  const s = source.trim();
  if (s.startsWith("http")) {
    const loader = new CheerioWebBaseLoader(s);
    const docs = await loader.load();
    return docs.map((d) => d.pageContent).join("\n\n");
  } else {
    const loader = new TextLoader(path.resolve(s));
    const docs = await loader.load();
    return docs.map((d) => d.pageContent).join("\n\n");
  }
}

// 主函数
export async function getVectorStore(links: string[]): Promise<Chroma> {
  const cleanLinks = links.map((l) => l.trim());
  const currentSet = new Set(cleanLinks);

  // 读取历史元数据
  let metadata: Record<string, { fingerprint: string }> = {};
  try {
    await fs.access(METADATA_FILE);
    const raw = await fs.readFile(METADATA_FILE, "utf8");
    metadata = JSON.parse(raw);
  } catch {
    // 首次运行
  }

  const savedSources = new Set(Object.keys(metadata));

  // 初始化 Chroma
  let vectorStore: Chroma;
  try {
    vectorStore = await Chroma.fromExistingCollection(embeddings, {
      url: CHROMA_URL,
      collectionName: COLLECTION_NAME,
    });
  } catch {
    // 首次创建集合
    vectorStore = new Chroma(embeddings, {
      url: CHROMA_URL,
      collectionName: COLLECTION_NAME,
    });
  }

  // 1. 删除已移除的文档
  for (const source of savedSources) {
    if (!currentSet.has(source)) {
      console.log(`🗑️ Deleting removed source: ${source}`);
      await vectorStore.delete({ filter: { source } });
      delete metadata[source];
    }
  }

  // 2. 新增/更新文档
  const newMetadata: typeof metadata = { ...metadata };
  const docsToUpdate: Document[] = [];

  for (const source of cleanLinks) {
    console.log(`📥 Processing: ${source}`);
    const content = await loadContent(source);
    const fp = fingerprint(content);

    if (!metadata[source] || metadata[source].fingerprint !== fp) {
      // 需要更新
      const doc = new Document({
        pageContent: content,
        metadata: { source },
      });
      const splitter = new RecursiveCharacterTextSplitter({
        chunkSize: 500,
        chunkOverlap: 50,
      });
      const splits = await splitter.splitDocuments([doc]);
      docsToUpdate.push(...splits);
      newMetadata[source] = { fingerprint: fp };
      console.log(`🔄 Updated/Added: ${source}`);
    }
  }

  // 3. 批量 upsert（Chroma 自动去重）
  if (docsToUpdate.length > 0) {
    const batchSize = 10;
    for (let i = 0; i < docsToUpdate.length; i += batchSize) {
      const batch = docsToUpdate.slice(i, i + batchSize);
      console.log(
        `📤 Adding batch ${Math.floor(i / batchSize) + 1} (${
          batch.length
        } chunks)`
      );
      await vectorStore.addDocuments(batch);
    }
    console.log(`✅ Upserted ${docsToUpdate.length} chunks.`);
  }

  // 4. 保存元数据
  await fs.mkdir("./chroma_data", { recursive: true });
  await fs.writeFile(METADATA_FILE, JSON.stringify(newMetadata, null, 2));
  console.log("💾 Metadata saved.");

  return vectorStore;
}
