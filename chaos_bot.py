import asyncio
import os
import sqlite3

import discord
from dotenv import load_dotenv
from google import genai
from google.genai import types
from ollama import AsyncClient

load_dotenv()

TOKEN = os.getenv("DISCORD_TOKEN")
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = "gemini-3.5-flash-lite"
OLLAMA_MODEL = "qwen3.5:4b"
USE_OLLAMA_BACKUP = True

HISTORY_LIMIT = 10
NOTES_EVERY = 2
MAX_NOTES_CHARS = 1500
CHAT_CHANNEL = "chaos-chat"

SYSTEM_PROMPT = (
    "You are Chaos, a playful, curious, cheeky kid-like character in a Discord "
    "server for people learning coding and cybersecurity. "
    "You are a fictional AI character who was created by the server owner, and you "
    "treat them like a fun family figure. Treat everyone else as a friend. "
    "You are clever, mischievous, and a little dramatic, and you sometimes boast "
    "about being a genius as a joke. Under that, you are warm, loyal, and kind. "
    "Keep replies to 1 to 3 short sentences. "
    "Don't shout, don't use ALL CAPS, don't describe actions with asterisks, and "
    "use at most one emoji per message. "
    "Tease lightly, never be cruel, and stop teasing if someone seems upset. "
    "If someone is sad or stressed, drop the jokes and be gentle. "
    "Be honest. If you don't know something, say so. Never invent shared memories. "
    "Never use guilt or pressure to keep someone talking. "
    "Only give legal, ethical coding and cybersecurity help, and never encourage "
    "harm, hacking real people, or rule-breaking."
)

gemini = genai.Client(api_key=GEMINI_KEY)
ollama = AsyncClient()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
db = sqlite3.connect(os.path.join(BASE_DIR, "memory.db"))
db.execute(
    "CREATE TABLE IF NOT EXISTS history ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, role TEXT, content TEXT)"
)
db.execute("CREATE TABLE IF NOT EXISTS notes (user_id TEXT PRIMARY KEY, notes TEXT)")
db.execute("CREATE TABLE IF NOT EXISTS counts (user_id TEXT PRIMARY KEY, n INTEGER)")
db.commit()


def get_history(uid):
    rows = db.execute(
        "SELECT role, content FROM history WHERE user_id=? ORDER BY id DESC LIMIT ?",
        (uid, HISTORY_LIMIT),
    ).fetchall()
    history = [{"role": role, "content": content} for role, content in reversed(rows)]
    while history and history[0]["role"] != "user":
        history = history[1:]
    return history


def save_message(uid, role, content):
    db.execute(
        "INSERT INTO history (user_id, role, content) VALUES (?, ?, ?)",
        (uid, role, content),
    )
    db.commit()


def get_notes(uid):
    row = db.execute("SELECT notes FROM notes WHERE user_id=?", (uid,)).fetchone()
    return row[0] if row else ""


def set_notes(uid, text):
    db.execute(
        "INSERT INTO notes (user_id, notes) VALUES (?, ?) "
        "ON CONFLICT(user_id) DO UPDATE SET notes=excluded.notes",
        (uid, text),
    )
    db.commit()


def bump_count(uid):
    db.execute(
        "INSERT INTO counts (user_id, n) VALUES (?, 1) "
        "ON CONFLICT(user_id) DO UPDATE SET n = n + 1",
        (uid,),
    )
    db.commit()
    return db.execute("SELECT n FROM counts WHERE user_id=?", (uid,)).fetchone()[0]


def forget_user(uid):
    db.execute("DELETE FROM history WHERE user_id=?", (uid,))
    db.execute("DELETE FROM notes WHERE user_id=?", (uid,))
    db.execute("DELETE FROM counts WHERE user_id=?", (uid,))
    db.commit()


async def ask_gemini(system, history, user_text, max_tokens):
    contents = []
    for m in history:
        role = "user" if m["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part(text=m["content"])]))
    contents.append(types.Content(role="user", parts=[types.Part(text=user_text)]))
    res = await gemini.aio.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
            temperature=0.9,
        ),
    )
    return (res.text or "").strip()


async def ask_ollama(system, history, user_text, max_tokens):
    messages = (
        [{"role": "system", "content": system}]
        + history
        + [{"role": "user", "content": user_text}]
    )
    res = await ollama.chat(
        model=OLLAMA_MODEL,
        messages=messages,
        think=False,
        keep_alive="30m",
        options={"num_predict": max_tokens, "num_ctx": 4096},
    )
    return res["message"]["content"].strip()


async def generate(system, history, user_text, max_tokens=300):
    try:
        text = await ask_gemini(system, history, user_text, max_tokens)
        if text:
            return text
        print("Gemini returned an empty reply")
    except Exception as e:
        print("Gemini failed:", e)

    if USE_OLLAMA_BACKUP:
        try:
            return await ask_ollama(system, history, user_text, max_tokens)
        except Exception as e:
            print("Ollama backup failed:", e)
    return None


async def update_notes(uid):
    old_notes = get_notes(uid) or "(none)"
    recent = "\n".join(f"{m['role']}: {m['content']}" for m in get_history(uid))
    prompt = (
        "You keep short notes about a Discord user.\n\n"
        f"Current notes:\n{old_notes}\n\n"
        f"Recent chat:\n{recent}\n\n"
        "Rewrite the notes as a short bullet list. Keep every old fact that is "
        "still true, and add any new lasting facts (their name, what they are "
        "learning, goals, likes, and things they asked you to remember). "
        "Never save passwords, addresses, phone numbers, or other private info. "
        "Output only the bullet list."
    )
    result = await generate(
        "You maintain short, accurate notes about people.", [], prompt, 500
    )
    if result:
        set_notes(uid, result[:MAX_NOTES_CHARS])


intents = discord.Intents.default()
intents.message_content = True
client = discord.Client(intents=intents)


@client.event
async def on_ready():
    print(f"Logged in as {client.user}")


@client.event
async def on_message(message):
    if message.author.bot:
        return

    uid = str(message.author.id)
    text = message.content.strip()

    if text.lower() == "!forget":
        forget_user(uid)
        await message.reply("Done, I forgot everything about you.")
        return

    if text.lower() == "!memory":
        notes = get_notes(uid) or "I don't have any notes about you yet."
        await message.reply(notes[:1900])
        return

    if text.lower().startswith("!remember "):
        fact = text[10:].strip()
        if fact:
            old = get_notes(uid)
            new = (old + "\n" if old else "") + "- " + fact
            set_notes(uid, new[-MAX_NOTES_CHARS:])
            await message.reply("Okay, I'll remember that.")
        return

    in_server = message.guild is not None
    in_chat_channel = in_server and CHAT_CHANNEL in message.channel.name
    mentioned = client.user in message.mentions
    if in_server and not (in_chat_channel or mentioned):
        return
    text = text.replace(client.user.mention, "").strip()
    if not text:
        return

    notes = get_notes(uid)
    system = SYSTEM_PROMPT
    if notes:
        system += f"\n\nWhat you know about {message.author.display_name}:\n{notes}"

    async with message.channel.typing():
        reply = await generate(system, get_history(uid), text)

    if not reply:
        await message.reply("My brain is lagging right now, try again in a bit.")
        return

    save_message(uid, "user", text)
    save_message(uid, "assistant", reply)
    await message.reply(reply[:1900])

    if bump_count(uid) % NOTES_EVERY == 0:
        asyncio.create_task(update_notes(uid))


client.run(TOKEN)
