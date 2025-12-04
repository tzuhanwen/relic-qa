import logging
import os

from dotenv import load_dotenv

from discord_bot.bot import load_bot
from trinket.logging import YamlConfig

load_dotenv()

YamlConfig("logging_configs.yaml").config_logging()

logger = logging.getLogger(__name__)


DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")
if DISCORD_BOT_TOKEN is None:
    raise

GUILD_ID = os.getenv("GUILD_ID")
logger.info(f"{GUILD_ID=}")

if GUILD_ID:
    load_bot(int(GUILD_ID)).run(DISCORD_BOT_TOKEN)
else:
    logger.info("GUILD_ID unset.")
    load_bot().run(DISCORD_BOT_TOKEN)
