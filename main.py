from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from dotenv import load_dotenv

# 🌟 1. 引入全新的 google-genai 套件
from google import genai
from google.genai import types

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173",
                   "https://ai-platform-frontend-xy77.vercel.app/",
                   "ai-platform-frontend-xy77-nruxurkbo-stands-projects.vercel.app/"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 🌟 2. 取得金鑰並初始化新版 Client
# (如果你還沒設定 .env 檔案，可以直接把 os.getenv(...) 替換成 "AIzaSy..." 你的金鑰字串)
GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY") 
client = genai.Client(api_key=GOOGLE_API_KEY)

class AskRequest(BaseModel):
    selected_text: str
    article_context: str

@app.post("/api/ask-ai")
async def ask_ai_tutor(request: AskRequest):
    selected_text = request.selected_text
    article_context = request.article_context

    # 🌟 2. 這是業界標準的結構化提示詞 (Structured Prompt)
    system_prompt = f"""
    你是一個專為台灣高中生設計的 AI 領域專屬助教。
    
    【任務目標】
    請根據下方的「文章內容」，為學生解釋他們反白的「目標詞彙」。
    
    【文章內容】
    {article_context}
    
    【目標詞彙】
    {selected_text}
    
    【嚴格回答規則】
    1. 必須結合「文章內容」來解釋這個詞「在這裡的作用」，千萬不要給出通用的字典定義。
    2. 拒絕無意義詞彙：如果學生圈選了「有時候」、「利用」、「需要」這類普通動詞或連接詞，請委婉回答：「這好像不是關鍵字喔！試著反白文章裡的專有名詞（像是 GAN 或 模式崩潰）讓我來為你解釋吧 ✨」
    3. 拒絕無關領域：如果詞彙跟 AI、資訊科學完全無關，也請引導他們圈選專業術語。
    4. 語氣要像平易近人的學長姐，盡量使用生活化、高中的比喻。
    5. 字數嚴格限制在 80 字以內，越精簡、排版越好閱讀越佳。
    """

    try:
        # 使用最新的 flash-lite 模型
        response = client.models.generate_content(
            model='gemini-2.5-flash-lite', 
            contents=system_prompt,
            config=types.GenerateContentConfig(
                temperature=0.1, # 🧊 把溫度調到極低 (0.1)，確保 AI 嚴格遵守規則不亂發揮
                max_output_tokens=150,
            )
        )
        
        return {"reply": response.text}
        
    except Exception as e:
        print(f"API Error: {e}")
        raise HTTPException(status_code=500, detail="AI 助教目前有點忙碌，請稍後再試！")