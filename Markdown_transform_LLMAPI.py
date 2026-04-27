import os
from tqdm import tqdm
from tkinter import Tk, filedialog  # 檔案總管
from dotenv import load_dotenv      # 用來讀取 .env 檔

from llama_parse import LlamaParse
from llama_index.core import SimpleDirectoryReader



# =========================
# 1. 載入 .env 檔並設定 API Key
# =========================
load_dotenv("APIs.env")                     # 指定讀取 APIs.env
api_key = os.getenv("LLAMA_CLOUD_API_KEY")  # 從環境變數取得金鑰

if not api_key:
    raise ValueError("找不到 LLAMA_CLOUD_API_KEY")

# =========================
# 2. 初始化 LlamaParse
# =========================
parser = LlamaParse(
    result_type="markdown",   # 保留文件層級結構
    num_workers=4,            # 多線程加速
    verbose=True,             # 顯示詳細訊息
    language="ch_tra"         # 繁體中文解析
)

file_extractor = {
    ".pdf": parser,
    ".docx": parser,
    ".pptx": parser
}

# =========================
# 3. 檔案選擇功能
# =========================
def choose_file():
    root = Tk()
    root.withdraw()  # 隱藏主視窗
    file_path = filedialog.askopenfilename(
        title="選擇要解析的檔案",
        filetypes=[("Documents", "*.pdf *.docx *.pptx")]
    )
    return file_path

# =========================
# 4. 解析檔案並顯示進度
# =========================
def parse_file(file_path):
    print("正在解析文件內容...")
    reader = SimpleDirectoryReader(
        input_files=[file_path],
        file_extractor=file_extractor
    )
    documents = []
    for doc in tqdm(reader.load_data(), desc="解析進度"):
        documents.append(doc)
    print(f"解析完成！共處理 {len(documents)} 個文件段落。")
    return documents

# =========================
# 5. 自動輸出檔案（同名 .md）
# =========================
def save_output(documents, input_file):
    # 取得原始檔名（不含副檔名）
    base_name = os.path.splitext(os.path.basename(input_file))[0]
    # 在執行環境資料夾建立同名 .md
    output_file = os.path.join(os.getcwd(), base_name + ".md")

    with open(output_file, "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(doc.text + "\n\n")

    print(f"已將解析結果輸出到 {output_file}")

# =========================
# 主程式流程
# =========================
if __name__ == "__main__":
    file_path = choose_file()
    if file_path:
        docs = parse_file(file_path)
        if docs:
            print("\n------------------- 解析內容預覽 -------------------")
            print(docs[0].text[:500])     # 預覽前 500 字
            print("-----------------------------------------------------\n")
            save_output(docs, file_path)  # 自動存成同名 .md
