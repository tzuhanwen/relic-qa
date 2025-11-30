import logging
import discord
from discord.ext import commands

logger = logging.getLogger(__name__)


def load_bot(guild_id: int | None = None) -> commands.Bot:

    bot = commands.Bot(
        command_prefix="!",
        intents=discord.Intents.all(),
    )

    @bot.tree.command(name="ping", description="echo pong")
    async def ping(interaction: discord.Interaction):
        await interaction.response.send_message("pong!")

    @bot.event
    async def setup_hook():
        logger.debug(f"start setup_hook")

        command_names = [c.name for c in bot.tree.walk_commands()]
        logger.debug(f"{command_names=}")

        await bot.load_extension("discord_bot.cogs.llm_chat")

        for command in bot.tree.walk_commands():
            logger.debug(f"{command.name=}")

        if guild_id is not None:
            guild = discord.Object(id=guild_id)
            res = await bot.tree.sync(guild=guild)
        else:
            res = await bot.tree.sync()

        logger.debug(res)
        logger.debug(f"end setup_hook")

    @bot.event
    async def on_ready():
        logger.debug(f"{bot.extra_events=}")
        logger.info(f"Bot ready: {bot.user} (ID: {bot.user.id})")

    return bot
