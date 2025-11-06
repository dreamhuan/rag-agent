import * as fs from "fs/promises";
import * as path from "path";

/**
 * 递归遍历目录，返回所有文件的绝对路径列表（不包括目录）
 * @param dirPath 起始目录路径
 * @returns Promise<string[]> 所有文件的绝对路径数组
 */
export async function listAllFiles(dirPath: string): Promise<string[]> {
  const files: string[] = [];
  const entries = await fs.readdir(dirPath, { withFileTypes: true });

  for (const entry of entries) {
    const fullPath = path.resolve(dirPath, entry.name);
    if (entry.isDirectory()) {
      // 递归遍历子目录
      const subFiles = await listAllFiles(fullPath);
      files.push(...subFiles);
    } else {
      // 是文件，加入列表
      files.push(fullPath);
    }
  }

  return files;
}
