import logging
import os
import discord
import requests
from discord.ext import commands
from dotenv import load_dotenv

level = os.getenv("LOG_LEVEL", "INFO")
level_int = getattr(logging, level.upper())

logging.basicConfig(
    level=level_int,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

load_dotenv()
FASTAPI_ENDPOINT = os.getenv("FASTAPI_ENDPOINT")
DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")
if DISCORD_BOT_TOKEN is None:
    raise RuntimeError("env parameters need to be set")
if FASTAPI_ENDPOINT is None:
    raise RuntimeError("env parameters need to be set")

logger.debug("env loaded")

bot = commands.Bot(command_prefix="!", intents=discord.Intents.all())

logger.debug("bot created")


@bot.event
async def on_ready():
    logger.info(f"Bot ready: {bot.user}")


@bot.event
async def on_message(message: discord.Message):

    logger.info(f"on_message, {message.author=}")

    if message.author.bot:
        return

    if bot.user in message.mentions:

        cleaned = (
            message.content.replace(f"<@{bot.user.id}>", "")
            .replace(f"<@!{bot.user.id}>", "")
            .strip()
        )

        username = message.author.display_name

        payload = {
            "user_id": str(message.author.id),
            "username": username,
            "guild_id": str(message.guild.id) if message.guild else None,
            "channel_id": str(message.channel.id),
            "content": cleaned,
        }

        logger.info(f"mentioned in message: {cleaned=}, {payload=}")

        try:
            res = requests.post(FASTAPI_ENDPOINT, json=payload)
            reply = res.json().get("reply")
            if reply is None:
                reply = "can't get reply from response of FastAPI"

            await message.reply(reply)

        except Exception as e:
            logger.error("call FastAPI failed", e)
            await message.reply("FastAPI failed")

    await bot.process_commands(message)


logger.debug("bot set, starting...")

bot.run(DISCORD_BOT_TOKEN)
