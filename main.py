import os
import time
import base64
import sqlite3
import logging
from typing import List, Dict

from dotenv import load_dotenv
from openai import OpenAI

from telegram import Update, ReplyKeyboardMarkup, KeyboardButton
from telegram.constants import ChatAction
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

load_dotenv()

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("nvidia_tg_bot")

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
NVIDIA_API_KEY = os.environ["NVIDIA_API_KEY"]

NVIDIA_TEXT_MODEL = os.getenv("NVIDIA_TEXT_MODEL", "meta/llama3-8b-instruct")
NVIDIA_VISION_MODEL = os.getenv("NVIDIA_VISION_MODEL", "nvidia/nemotron-nano-12b-v2-vl")
SYSTEM_PROMPT = "Ты дружелюбный русскоязычный ассистент. Отвечай кратко и по делу."

client = OpenAI(
    api_key=NVIDIA_API_KEY,
    base_url="https://integrate.api.nvidia.com/v1",
)

# ---------- UI (кнопки) ----------
MAIN_KB = ReplyKeyboardMarkup(
    keyboard=[
        [KeyboardButton("💬 Новый чат"), KeyboardButton("📷 Анализ фото")],
        [KeyboardButton("/start"), KeyboardButton("/reset")],
    ],
    resize_keyboard=True,
    is_persistent=True,
)

# ---------- DB (SQLite) ----------
DB_PATH = os.getenv("BOT_DB_PATH", "bot_memory.sqlite3")


def db_init() -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            ts INTEGER NOT NULL
        )
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_messages_user_id ON messages(user_id)")
    conn.commit()
    conn.close()


def db_add_message(user_id: int, role: str, content: str) -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO messages (user_id, role, content, ts) VALUES (?, ?, ?, ?)",
        (user_id, role, content, int(time.time())),
    )
    conn.commit()
    conn.close()


def db_get_history(user_id: int, limit: int = 20) -> List[Dict]:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "SELECT role, content FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT ?",
        (user_id, limit),
    )
    rows = cur.fetchall()
    conn.close()
    rows.reverse()
    return [{"role": r, "content": c} for (r, c) in rows]


def db_clear_history(user_id: int) -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DELETE FROM messages WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()


# ---------- Helpers ----------
def get_name(update: Update) -> str:
    user = update.effective_user
    if not user:
        return "друг"
    return user.first_name or (user.username or "друг")


def build_text_messages(user_text: str, history: List[Dict]) -> List[Dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    msgs.extend(history)
    msgs.append({"role": "user", "content": user_text})
    return msgs


def build_vision_messages(user_text: str, image_data_url: str, history: List[Dict]) -> List[Dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    msgs.extend(history)
    msgs.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ],
        }
    )
    return msgs


# ---------- NVIDIA calls ----------
async def ask_nvidia_vision(user_text: str, image_data_url: str, history: List[Dict]) -> str:
    resp = client.chat.completions.create(
        model=NVIDIA_VISION_MODEL,
        messages=build_vision_messages(user_text, image_data_url, history),
        temperature=0.2,
        max_tokens=900,
    )
    return resp.choices[0].message.content.strip()


# ---------- Telegram handlers ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    name = get_name(update)
    greeting = f"Привет, {name} 👋 Я ИИ-ассистент. Чем помочь?"
    context.user_data.setdefault("awaiting_photo", False)
    await update.message.reply_text(greeting, reply_markup=MAIN_KB)


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    db_clear_history(user_id)
    context.user_data["awaiting_photo"] = False
    await update.message.reply_text("Ок, новый чат 🙂", reply_markup=MAIN_KB)


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return

    user_id = update.effective_user.id
    text = update.message.text.strip()

    # кнопки приходят как обычный текст
    if text == "💬 Новый чат":
        await reset(update, context)
        return

    if text == "📷 Анализ фото":
        context.user_data["awaiting_photo"] = True
        await update.message.reply_text("Ок! Пришли фото (можно с подписью-вопросом).", reply_markup=MAIN_KB)
        return

    # если ждём фото — подскажем
    if context.user_data.get("awaiting_photo"):
        await update.message.reply_text(
            "Я жду фото 🙂 Отправь картинку, или нажми «💬 Новый чат».",
            reply_markup=MAIN_KB,
        )
        return

    history = db_get_history(user_id, limit=20)

    await update.message.chat.send_action(ChatAction.TYPING)

    msg = await update.message.reply_text("…", reply_markup=MAIN_KB)

    async def safe_edit(message, new_text: str) -> bool:
        try:
            await message.edit_text((new_text or "…")[:4000], reply_markup=MAIN_KB)
            return True
        except Exception:
            return False

    full_text = ""
    last_edit = 0.0
    last_len = 0
    edit_every_sec = 0.8
    min_growth = 35  # редактируем только если прибавилось >= N символов

    try:
        stream = client.chat.completions.create(
            model=NVIDIA_TEXT_MODEL,
            messages=build_text_messages(text, history),
            temperature=0.7,
            max_tokens=700,
            stream=True,
        )

        for event in stream:
            choices = getattr(event, "choices", None)
            if not choices:
                continue

            delta = getattr(choices[0], "delta", None)
            if not delta:
                continue

            chunk = getattr(delta, "content", None)
            if not chunk:
                continue

            full_text += chunk

            now = time.time()
            if (now - last_edit) >= edit_every_sec and (len(full_text) - last_len) >= min_growth:
                ok = await safe_edit(msg, full_text)
                if ok:
                    last_edit = now
                    last_len = len(full_text)

        final_answer = full_text.strip() or "Пустой ответ 🤔"

    except Exception as e:
        logger.exception("Text streaming failed")
        if not await safe_edit(msg, f"Ошибка NVIDIA API (text): {e}"):
            await update.message.reply_text(f"Ошибка NVIDIA API (text): {e}", reply_markup=MAIN_KB)
        return

    if not await safe_edit(msg, final_answer):
        await update.message.reply_text(final_answer[:4000], reply_markup=MAIN_KB)

    db_add_message(user_id, "user", text)
    db_add_message(user_id, "assistant", final_answer)


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.photo:
        return

    user_id = update.effective_user.id
    history = db_get_history(user_id, limit=20)

    caption = (update.message.caption or "").strip()
    if not caption:
        caption = "Опиши, что на фото, и дай полезный ответ на русском."

    await update.message.chat.send_action(ChatAction.UPLOAD_PHOTO)

    try:
        photo = update.message.photo[-1]
        file = await context.bot.get_file(photo.file_id)
        photo_bytes = await file.download_as_bytearray()

        b64 = base64.b64encode(photo_bytes).decode("utf-8")
        data_url = f"data:image/jpeg;base64,{b64}"

        await update.message.chat.send_action(ChatAction.TYPING)
        answer = await ask_nvidia_vision(caption, data_url, history)

    except Exception as e:
        logger.exception("Vision request failed")
        await update.message.reply_text(
            f"Ошибка при обработке фото: {e}\nПроверь NVIDIA_VISION_MODEL (должна быть vision-модель).",
            reply_markup=MAIN_KB,
        )
        return

    context.user_data["awaiting_photo"] = False

    await update.message.reply_text(answer[:4000], reply_markup=MAIN_KB)

    db_add_message(user_id, "user", f"[Фото] {caption}")
    db_add_message(user_id, "assistant", answer)


def main() -> None:
    db_init()

    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("reset", reset))

    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))

    logger.info("Bot started")
    app.run_polling()


if __name__ == "__main__":
    main()