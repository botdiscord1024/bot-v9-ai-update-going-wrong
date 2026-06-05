import discord
from discord.ext import commands
from discord import app_commands
import aiohttp
import io
import time
import asyncio
import PIL.Image
import urllib.parse
from collections import OrderedDict
from utils import load, save, err, ok
from gemini_guard import ask_gemini, get_stats

USER_COOLDOWN_SECONDS = 15
_user_last_call: dict = {}

# ─────────────────────────────────────────────────────────────────────────────
# IMAGE REQUEST DETECTION
# ─────────────────────────────────────────────────────────────────────────────
IMAGE_REQUEST_KEYWORDS = [
    "generate", "draw", "create an image", "make an image", "make a picture",
    "produce", "render", "show me a picture", "show me an image",
    "give me a picture", "give me an image",
    "картинка", "нарисувай", "генерирай", "направи снимка", "покажи ми снимка",
]
IMAGE_NOUNS = [
    "image", "picture", "photo", "pic", "art", "illustration",
    "drawing", "painting", "снимка", "картинка", "рисунка",
]

def _is_image_request(text: str) -> bool:
    low = text.lower()
    for kw in IMAGE_REQUEST_KEYWORDS:
        if low.startswith(kw):
            return True
    # "a/an ... image/picture/..."
    for noun in IMAGE_NOUNS:
        if noun in low:
            return True
    return False

def _extract_image_prompt(text: str) -> str:
    low = text.lower()
    for kw in IMAGE_REQUEST_KEYWORDS:
        if low.startswith(kw):
            return text[len(kw):].strip(" :,-")
    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# BOT MESSAGE CLASSIFICATION  (for smart reply handling)
# ─────────────────────────────────────────────────────────────────────────────
# Signals that a bot message is a level-up → AI should respond WITH context
LEVELUP_SIGNALS = ["level up", "leveled up", "🎉", "level", "xp", "rank"]

# Signals that a bot message is from a game/system → AI should stay SILENT
GAME_BOT_SIGNALS = [
    "trivia", "hangman", "math challenge", "counting", "guessed",
    "correct answer", "game over", "your answer", "⌛", "🎮",
    "started a game", "wins!", "lost!", "the answer was",
    "❌ Wrong", "✅ Correct", "Story Time",
    "FOTD", "QOTD", "ROTD", "SOTD",
    "Fact of the Day", "Quote of the Day", "Recipe of the Day", "Song of the Day",
    "Welcome", "joined the server",
    "muted", "banned", "kicked", "warned", "unmuted",
    "YouTube", "New Video",
    "⌛ Loading", "⏳ Loading",       # loading embeds from the AI itself
]

def _classify_bot_message(message: discord.Message) -> str:
    """Returns 'levelup' | 'game' | 'ai' | 'other'"""
    for embed in message.embeds:
        combined = ((embed.title or "") + " " + (embed.description or "")).lower()
        for sig in LEVELUP_SIGNALS:
            if sig.lower() in combined:
                return "levelup"
        for sig in GAME_BOT_SIGNALS:
            if sig.lower() in combined:
                return "game"

    content = message.content or ""
    for sig in LEVELUP_SIGNALS:
        if sig.lower() in content.lower():
            return "levelup"
    for sig in GAME_BOT_SIGNALS:
        if sig.lower() in content.lower():
            return "game"

    if not message.embeds:
        return "ai"
    return "other"

def _build_replied_context(replied_msg: discord.Message) -> str | None:
    """
    Returns a context string, or None if the AI should stay silent.
    """
    kind = _classify_bot_message(replied_msg)

    if kind == "game":
        return None  # silent

    if kind == "levelup":
        for embed in replied_msg.embeds:
            title = embed.title or ""
            desc  = embed.description or ""
            return (
                f"[Context: The user is replying to a Level-Up notification. "
                f"The message says: \"{title} — {desc}\". "
                f"Congratulate them warmly if relevant.]"
            )
        return "[Context: The user is replying to a Level-Up notification.]"

    if kind == "ai":
        return ""  # history handles it

    # Other bot embed
    for embed in replied_msg.embeds:
        if embed.title:
            return f"[Context: The user is replying to a bot message titled: \"{embed.title}\".]"
    if replied_msg.content:
        return f"[Context: The user is replying to a bot message: \"{replied_msg.content[:200]}\"]"
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# REPLY-CHAIN THREAD HISTORY  (Taurus idea: walk up the reply chain)
# ─────────────────────────────────────────────────────────────────────────────
async def fetch_thread_messages(message: discord.Message) -> tuple[list, bool]:
    """
    Walks up the Discord reply chain and returns:
      (history_list, chain_broken)

    history_list: [{"role": "user"|"model", "parts": ["text"]}, ...]
    chain_broken: True if a message was deleted / inaccessible midway.
    """
    thread_messages = []
    chain_broken = False
    current = message

    try:
        while current.reference:
            try:
                parent = await current.channel.fetch_message(current.reference.message_id)
            except (discord.NotFound, discord.HTTPException):
                chain_broken = True
                break

            role = "model" if parent.author.bot else "user"

            # Bot messages: prefer plain content (AI replies), skip loading embeds
            if role == "model":
                text = parent.content or ""
                # skip our own loading-state embeds
                if not text and parent.embeds:
                    title = (parent.embeds[0].title or "").lower()
                    if "loading" in title:
                        current = parent
                        continue
            else:
                # Strip bot mention from user messages
                text = parent.content or ""
                text = text.replace(f"<@{message.guild.me.id}>", "").strip() if message.guild else text

            if text:
                thread_messages.insert(0, {"role": role, "parts": [{"text": text}]})

            current = parent

    except Exception as e:
        print(f"[AI] fetch_thread_messages error: {e}")
        chain_broken = True

    # Gemini requires history to start with "user" role
    if thread_messages and thread_messages[0]["role"] == "model":
        thread_messages = []
        chain_broken = True

    return thread_messages, chain_broken


# ─────────────────────────────────────────────────────────────────────────────
# COOLDOWN
# ─────────────────────────────────────────────────────────────────────────────
def _check_user_cooldown(uid: str) -> float:
    last = _user_last_call.get(uid, 0)
    elapsed = time.time() - last
    return max(0.0, USER_COOLDOWN_SECONDS - elapsed)


# ─────────────────────────────────────────────────────────────────────────────
# COG
# ─────────────────────────────────────────────────────────────────────────────
class AIAssistant(commands.Cog):
    def __init__(self, bot):
        self.bot = bot
        # Maps user_message_id → [bot_message_id, ...]
        self.response_tracker: OrderedDict = OrderedDict()

    def get_guild_config(self, gid):
        return load("config.json").get(str(gid), {})

    def _track(self, user_msg_id: int, bot_msg_ids: list):
        if len(self.response_tracker) > 1000:
            self.response_tracker.popitem(last=False)
        self.response_tracker[user_msg_id] = bot_msg_ids

    # ── Loading embed helpers (Taurus-style animated loading) ──────────────

    async def _send_loading(self, message: discord.Message) -> discord.Message:
        em = discord.Embed(
            title="⌛ Loading your response…",
            description=(
                "*The AI may display inaccurate info.*\n\n"
                "> *Powered by **Gemini 2.5 Flash** — Google's multimodal AI.*"
            ),
            color=discord.Color.gold(),
        )
        em.set_footer(
            text="This may take a moment",
            icon_url=message.author.display_avatar.url,
        )
        em.set_thumbnail(url=self.bot.user.display_avatar.url)
        return await message.reply(embed=em)

    async def _animate_loading(self, loading_msg: discord.Message, stop_event: asyncio.Event):
        """Alternates ⌛/⏳ in the loading embed title until stop_event is set."""
        icons = ["⌛", "⏳"]
        i = 0
        while not stop_event.is_set():
            await asyncio.sleep(2)
            if stop_event.is_set():
                break
            try:
                em = loading_msg.embeds[0]
                em.title = f"{icons[i % 2]} Loading your response…"
                await loading_msg.edit(embed=em)
                i += 1
            except Exception:
                break

    # ── Image generation ────────────────────────────────────────────────────

    async def handle_generation_flow(self, message: discord.Message, prompt: str,
                                     loading_msg: discord.Message):
        if not prompt:
            em = discord.Embed(
                title="❌ Missing Prompt",
                description="Please provide a description for the image!\n"
                            "> e.g. `@Bot generate a futuristic cyberpunk city`",
                color=discord.Color.red(),
            )
            await loading_msg.edit(embed=em)
            return

        try:
            encoded = urllib.parse.quote(prompt)
            seed    = int(time.time())
            url     = (
                f"https://image.pollinations.ai/p/{encoded}"
                f"?width=1024&height=1024&seed={seed}&nofeed=true&model=nano-banana-2"
            )
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as resp:
                    if resp.status == 200:
                        img_data = await resp.read()
                        file = discord.File(io.BytesIO(img_data), filename="generated.png")
                        em = discord.Embed(
                            title="🎨 AI Image Generation",
                            description=(
                                f"Generated for {message.author.mention} "
                                f"using **Nano Banana 2**"
                            ),
                            color=discord.Color.gold(),
                        )
                        em.add_field(name="💡 Prompt", value=f"*{prompt}*", inline=False)
                        em.set_image(url="attachment://generated.png")
                        await loading_msg.delete()
                        sent = await message.reply(file=file, embed=em)
                        self._track(message.id, [sent.id])
                    else:
                        em = discord.Embed(
                            title="⚠️ Engine Busy",
                            description="The image engine is currently unavailable. Please try again.",
                            color=discord.Color.red(),
                        )
                        await loading_msg.edit(embed=em)

        except Exception as e:
            print(f"[Image Gen Error]: {e}")
            em = discord.Embed(
                title="⚠️ Generation Failed",
                description=f"Failed to render image: `{str(e)[:120]}`",
                color=discord.Color.red(),
            )
            try:
                await loading_msg.edit(embed=em)
            except Exception:
                pass

    # ── Core AI flow ────────────────────────────────────────────────────────

    async def _execute_ai_flow(self, message: discord.Message, is_edit=False,
                                extra_context: str = ""):
        uid = str(message.author.id)

        remaining = _check_user_cooldown(uid)
        if remaining > 0 and not is_edit:
            await message.reply(
                f"⏱️ Please wait **{round(remaining, 1)}s** before asking again!",
                delete_after=5,
            )
            return

        _user_last_call[uid] = time.time()

        # Clean user input
        user_input = (
            message.content
            .replace(f"<@{self.bot.user.id}>", "")
            .replace(f"<@!{self.bot.user.id}>", "")
            .strip()
        )

        # Show animated loading embed
        loading_msg = await self._send_loading(message)
        stop_anim   = asyncio.Event()
        anim_task   = asyncio.create_task(self._animate_loading(loading_msg, stop_anim))

        try:
            # ── Image generation detection ─────────────────────────────
            if _is_image_request(user_input) and not message.attachments:
                stop_anim.set()
                await self.handle_generation_flow(
                    message, _extract_image_prompt(user_input), loading_msg
                )
                return

            # ── Build content parts ────────────────────────────────────
            contents = []
            has_image = False

            if message.attachments:
                for att in message.attachments:
                    if att.content_type and att.content_type.startswith("image/"):
                        try:
                            img_bytes = await att.read()
                            img = PIL.Image.open(io.BytesIO(img_bytes))
                            contents.append(img)
                            has_image = True
                        except Exception as img_err:
                            print(f"[AI] Image load failed: {img_err}")

            full_text = ""
            if extra_context:
                full_text += extra_context + "\n\n"
            if user_input:
                full_text += user_input
            elif has_image:
                full_text += "Describe this image or respond to it."

            if not full_text.strip() and not has_image:
                stop_anim.set()
                em = discord.Embed(
                    description=(
                        "👋 Hello! I'm your AI Assistant.\n"
                        "Ask me anything, send images, or say **generate <prompt>** "
                        "to create an image! 🎨✨"
                    ),
                    color=discord.Color.blurple(),
                )
                await loading_msg.edit(embed=em)
                self._track(message.id, [loading_msg.id])
                return

            if full_text.strip():
                contents.append(full_text)

            # ── Build history from Discord reply chain (Taurus idea) ───
            thread_history, chain_broken = await fetch_thread_messages(message)

            # ── Call Gemini ────────────────────────────────────────────
            system_prompt = (
                "You are a helpful, friendly, and witty AI Assistant for a Discord server. "
                "Use emojis naturally in your responses! 🎨✨ "
                "Keep answers engaging and reasonably concise unless asked for details. "
                "You have access to recent conversation history from the reply chain. "
                "If the user's message contains [Context: ...], use it to understand "
                "what they are replying to. "
                "IMPORTANT: Never mention other users by @mention unless it's the person "
                "who sent the current message. "
                "All interactions must be in English."
            )

            stop_anim.set()

            response_text = await ask_gemini(
                contents=contents,
                system=system_prompt,
                history=thread_history,
            )

            if not response_text:
                em = discord.Embed(
                    title="⚠️ No Response",
                    description="Failed to generate a response from the AI core. Please try again.",
                    color=discord.Color.red(),
                )
                await loading_msg.edit(embed=em)
                self._track(message.id, [loading_msg.id])
                return

            # ── Safety: block stray @mentions (Taurus idea) ────────────
            import re
            mentions = re.findall(r"<@!?(\d+)>", response_text)
            for mention_id in mentions:
                if mention_id != uid:
                    em = discord.Embed(
                        title="⚠️ Response Blocked",
                        description=(
                            "> The generated response contained a mention of another user or role "
                            "and cannot be sent for safety reasons."
                        ),
                        color=discord.Color.red(),
                    )
                    await loading_msg.edit(embed=em)
                    self._track(message.id, [loading_msg.id])
                    return

            # ── Build info footer embeds (Taurus idea) ─────────────────
            info_embeds = []
            if chain_broken:
                broken_em = discord.Embed(color=discord.Color.orange())
                broken_em.set_footer(
                    text="⚠️ A message in the reply chain was deleted or inaccessible. "
                         "The AI may not have full context."
                )
                info_embeds.append(broken_em)

            # ── Send response ──────────────────────────────────────────
            bot_msg_ids = []

            if len(response_text) > 2000:
                # Truncate with note (Taurus style)
                response_text = (
                    response_text[:1936 - len("…\n\n*Response cut short due to Discord's 2000 char limit.*")]
                    + "…\n\n*Response cut short due to Discord's 2000 char limit.*"
                )

            await loading_msg.edit(content=response_text, embed=None, embeds=info_embeds)
            bot_msg_ids.append(loading_msg.id)

            self._track(message.id, bot_msg_ids)

        except Exception as e:
            stop_anim.set()
            print(f"[AI Assistant Error]: {e}")
            # Map error to a friendly embed (Taurus-style error handling)
            em = await self._handle_ai_error(e, loading_msg)
            if em:
                self._track(message.id, [loading_msg.id])
        finally:
            stop_anim.set()
            anim_task.cancel()

    async def _handle_ai_error(self, error: Exception, loading_msg: discord.Message):
        """Taurus-inspired error handler: maps known errors to user-friendly embeds."""
        msg = str(error)

        if "SAFETY" in msg or "blocked due to SAFETY" in msg.upper():
            em = discord.Embed(
                title="⚠️ Response Blocked (Safety)",
                description=(
                    "> The response was blocked due to **SAFETY** filters.\n"
                    "- *This may be based on your input. Safety filters are not 100% accurate.*"
                ),
                color=discord.Color.red(),
            )
        elif "429" in msg or "quota" in msg.lower() or "rate" in msg.lower():
            em = discord.Embed(
                title="⚠️ Rate Limit Reached",
                description=(
                    "There are too many requests right now. Please try again in a few minutes.\n"
                    "> - *The token limit for this minute may have been reached.*"
                ),
                color=discord.Color.red(),
            )
            # Countdown retry (Taurus idea)
            for i in range(5, 0, -1):
                em.set_footer(text=f"⏱️ Retrying in {i}s…")
                try:
                    await loading_msg.edit(embed=em)
                except Exception:
                    pass
                await asyncio.sleep(1)
            return em
        elif "400" in msg:
            em = discord.Embed(
                title="⚠️ Request Error",
                description="> *Your location or request format is not supported by the Gemini API.*",
                color=discord.Color.red(),
            )
        elif "403" in msg or "invalid" in msg.lower() or "api key" in msg.lower():
            em = discord.Embed(
                title="⚠️ Invalid API Key",
                description="> **The Gemini API key is invalid or missing. Contact the bot owner.**",
                color=discord.Color.red(),
            )
        elif "500" in msg:
            em = discord.Embed(
                title="⚠️ Server Error",
                description=(
                    "An error occurred on Google's side.\n"
                    "> Please retry your request in a moment."
                ),
                color=discord.Color.red(),
            )
        elif "Cannot send an empty message" in msg:
            em = discord.Embed(
                title="⚠️ Empty Response",
                description=(
                    "The AI returned an empty response.\n"
                    "> - *Try specifying a shorter or clearer request.*\n"
                    "> - *The token limit may have been reached.*"
                ),
                color=discord.Color.red(),
            )
        else:
            print(f"[AI Unknown Error]: {msg}")
            em = discord.Embed(
                title="⚠️ Unknown Error",
                description=(
                    "An unknown error occurred. Please try again later.\n"
                    "> - *If this persists, contact the bot owner.*"
                ),
                color=discord.Color.red(),
            )

        try:
            await loading_msg.edit(embed=em, content=None)
        except Exception:
            pass
        return em

    # ─────────────────────────────────────────────────────────────────────────
    # LISTENERS
    # ─────────────────────────────────────────────────────────────────────────

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        if message.author.bot or message.author.id == self.bot.user.id or not message.guild:
            return

        gid = str(message.guild.id)
        cfg = self.get_guild_config(gid)
        if not cfg.get("ai_enabled", True):
            return

        is_mentioned    = self.bot.user in message.mentions
        is_reply_to_bot = False
        replied_msg     = None

        if message.reference:
            resolved = message.reference.resolved
            if resolved and hasattr(resolved, "author"):
                if resolved.author.id == self.bot.user.id:
                    is_reply_to_bot = True
                    replied_msg = resolved
            elif message.reference.cached_message:
                cached = message.reference.cached_message
                if cached.author.id == self.bot.user.id:
                    is_reply_to_bot = True
                    replied_msg = cached
            else:
                # Not in cache — fetch it
                try:
                    fetched = await message.channel.fetch_message(message.reference.message_id)
                    if fetched.author.id == self.bot.user.id:
                        is_reply_to_bot = True
                        replied_msg = fetched
                except Exception:
                    pass

        if not (is_mentioned or is_reply_to_bot):
            return

        extra_context = ""
        if is_reply_to_bot and replied_msg is not None:
            ctx = _build_replied_context(replied_msg)
            if ctx is None:
                return  # game/system message — stay silent
            extra_context = ctx

        await self._execute_ai_flow(message, is_edit=False, extra_context=extra_context)

    @commands.Cog.listener()
    async def on_message_delete(self, message: discord.Message):
        if message.id in self.response_tracker:
            bot_msg_ids = self.response_tracker.pop(message.id, [])
            for b_id in bot_msg_ids:
                try:
                    await message.channel.get_partial_message(b_id).delete()
                except Exception:
                    pass

    @commands.Cog.listener()
    async def on_message_edit(self, before: discord.Message, after: discord.Message):
        if before.content == after.content:
            return
        if after.id in self.response_tracker:
            bot_msg_ids = self.response_tracker.pop(after.id, [])
            for b_id in bot_msg_ids:
                try:
                    await after.channel.get_partial_message(b_id).delete()
                except Exception:
                    pass
            await self._execute_ai_flow(after, is_edit=True)

    # ─────────────────────────────────────────────────────────────────────────
    # SLASH COMMANDS
    # ─────────────────────────────────────────────────────────────────────────

    @app_commands.command(name="ai_status",
                          description="Check the AI core load and daily statistics")
    async def ai_status(self, interaction: discord.Interaction):
        try:
            stats       = get_stats()
            calls_today = stats.get("calls_today", 0)
            limit       = stats.get("daily_limit", 200)
            pct         = round((calls_today / limit) * 100) if limit > 0 else 0
            bar_str     = "█" * (pct // 10) + "░" * (10 - pct // 10)

            em = discord.Embed(title="🤖 AI Specifications & Status", color=discord.Color.green())
            em.add_field(name="🚀 Core Model",
                         value="`gemini-2.5-flash (Latest Global Multimodal)`", inline=False)
            em.add_field(name="📊 Requests Today",   value=f"`{calls_today} / {limit}`", inline=True)
            em.add_field(name="📈 Server Load",       value=f"`{bar_str}` {pct}%", inline=False)
            em.add_field(name="🔁 Reply Chain Memory",
                         value="✅ Walks Discord reply threads for context", inline=False)
            await interaction.response.send_message(embed=em)
        except Exception as e:
            await interaction.response.send_message(f"❌ Error fetching stats: {e}", ephemeral=True)

    @app_commands.command(name="ai_emoji",
                          description="Render a custom web dashboard emoji directly into chat")
    @app_commands.describe(name="The unique name of the custom emoji")
    async def ai_emoji(self, interaction: discord.Interaction, name: str):
        gid = str(interaction.guild.id)
        cfg = self.get_guild_config(gid)
        custom_emojis = cfg.get("custom_external_emojis", {})

        if name not in custom_emojis:
            return await interaction.response.send_message(
                embed=err(f"Emoji `:{name}:` was not found on the web dashboard!"),
                ephemeral=True,
            )

        await interaction.response.defer()
        url = custom_emojis[name]
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as resp:
                if resp.status == 200:
                    img_data = await resp.read()
                    await interaction.followup.send(
                        file=discord.File(io.BytesIO(img_data), filename=f"{name}.png")
                    )
                else:
                    await interaction.followup.send(
                        embed=err("Failed to fetch the requested emoji asset."), ephemeral=True
                    )


async def setup(bot):
    await bot.add_cog(AIAssistant(bot))
